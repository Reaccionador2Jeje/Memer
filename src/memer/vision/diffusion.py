"""Text-conditioned pixel diffusion with explicit NumPy backpropagation.

No pretrained weights or remote inference. This compact MLP is a research
baseline; it does not have the spatial inductive bias of a production U-Net.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np

from memer.trainer.model import backend


@dataclass(frozen=True)
class ImageConfig:
    resolution: int
    vocabulary: int
    width: int = 256
    blocks: int = 2
    time_features: int = 16

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError("invalid diffusion dimensions")
        if not 8 <= self.resolution <= 64 or not 1 <= self.vocabulary <= 4096:
            raise ValueError("invalid resolution or vocabulary")
        if not 32 <= self.width <= 1024 or not 1 <= self.blocks <= 8 or self.time_features != 16:
            raise ValueError("unsupported width, blocks or time features")
        if self.parameter_count > 35_000_000:
            raise ValueError("diffusion model too large")

    @property
    def pixels(self):
        return self.resolution*self.resolution*3

    @property
    def parameter_count(self):
        d, w, c = self.pixels, self.width, self.vocabulary+self.time_features
        return (d+c)*w+w + self.blocks*2*(w*w+w) + w*d+d


def alpha(t, xp=np):
    return xp.clip(xp.cos((t+.008)/1.008*math.pi/2)**2, 1e-5, .9999)


class ImageDiffusion:
    def __init__(self, cfg, seed=17, device="cpu"):
        self.cfg, self.device, self.xp = cfg, device, backend(device)
        self.p = {}
        rng = np.random.default_rng(seed)

        def weights(name, inputs, outputs, gain=1):
            arr = rng.normal(0, gain/math.sqrt(inputs), (inputs,outputs)).astype(np.float32)
            self.p[name+".w"] = self.xp.asarray(arr)
            self.p[name+".b"] = self.xp.zeros(outputs, dtype=self.xp.float32)

        w = cfg.width
        weights("in", cfg.pixels+cfg.vocabulary+cfg.time_features,w)
        for i in range(cfg.blocks):
            weights(f"{i}.a",w,w)
            weights(f"{i}.b",w,w,.25)
        weights("out",w,cfg.pixels,.2)

    def cpu(self, x):
        return x if self.device == "cpu" else self.xp.asnumpy(x)

    def forward(self, noisy, condition, times, retain=False):
        xp, p, cfg = self.xp, self.p, self.cfg
        noisy = xp.asarray(noisy,dtype=xp.float32).reshape(-1,cfg.pixels)
        condition = xp.asarray(condition,dtype=xp.float32)
        times = xp.asarray(times,dtype=xp.float32).reshape(-1,1)
        if condition.shape != (len(noisy),cfg.vocabulary) or len(times)!=len(noisy) or not len(noisy):
            raise ValueError("incorrect image, caption or time batch")
        freqs = xp.asarray(2.0**np.arange(8,dtype=np.float32)*math.pi)
        tf = xp.concatenate([xp.sin(times*freqs),xp.cos(times*freqs)],axis=1)
        inputs = xp.concatenate([noisy,condition*4,tf],axis=1)
        def linear(x,name):
            return x@p[name+".w"]+p[name+".b"]
        def activate(x):
            return xp.maximum(x,0)+.1*xp.minimum(x,0)
        pre = linear(inputs,"in")
        x = activate(pre)
        history = []
        for i in range(cfg.blocks):
            a = linear(x,f"{i}.a")
            hidden = activate(a)
            b = linear(hidden,f"{i}.b")
            if retain:
                history.append((x,a,hidden))
            x = x+b
        output = xp.tanh(linear(x,"out"))
        if retain:
            return output,(inputs,pre,history,x)
        return output

    def denoise_loss(self, clean, cond, times, noise, backward=False):
        xp, cfg = self.xp,self.cfg
        clean = xp.asarray(clean,dtype=xp.float32).reshape(-1,cfg.pixels)
        noise = xp.asarray(noise,dtype=xp.float32).reshape(clean.shape)
        times = xp.asarray(times,dtype=xp.float32).reshape(-1,1)
        a = alpha(times,xp)
        noisy = xp.sqrt(a)*clean+xp.sqrt(1-a)*noise
        if backward:
            pred,state = self.forward(noisy,cond,times,True)
        else:
            pred = self.forward(noisy,cond,times)
        error = pred-clean
        loss = float((error**2).mean())
        if not backward:
            return loss
        grads = {}
        inputs,pre,history,last = state
        def linear_back(dy,x,name):
            grads[name+".w"] = x.T@dy
            grads[name+".b"] = dy.sum(axis=0)
            return dy@self.p[name+".w"].T
        dy = (2*error/error.size)*(1-pred**2)
        dx = linear_back(dy,last,"out")
        for i in reversed(range(cfg.blocks)):
            old,a,hidden = history[i]
            da = linear_back(dx,hidden,f"{i}.b")*xp.where(a>0,xp.float32(1),xp.float32(.1))
            dx = dx+linear_back(da,old,f"{i}.a")
        linear_back(dx*xp.where(pre>0,xp.float32(1),xp.float32(.1)),inputs,"in")
        return loss,grads

    def sample(self, condition, *, steps=32, guidance=1.5, seed=17):
        if not 2 <= steps <= 200 or not math.isfinite(guidance) or not 0 <= guidance <= 8:
            raise ValueError("invalid sampling controls")
        xp, cfg = self.xp, self.cfg
        c = xp.asarray(condition,dtype=xp.float32)
        if c.ndim != 2 or c.shape[1] != cfg.vocabulary or not 1 <= len(c) <= 16:
            raise ValueError("invalid caption batch")
        rng = np.random.default_rng(seed)
        x = xp.asarray(rng.standard_normal((len(c),cfg.pixels),dtype=np.float32))
        null = xp.zeros_like(c)
        timeline = np.linspace(1,0,steps+1,dtype=np.float32)
        for t,prev in zip(timeline[:-1],timeline[1:]):
            tvec = xp.full((2*len(c),),t,dtype=xp.float32)
            estimate = self.forward(xp.concatenate([x,x]),xp.concatenate([null,c]),tvec)
            uncond,cond = xp.split(estimate,2)
            x0 = xp.clip(uncond+guidance*(cond-uncond),-1,1)
            a = alpha(float(t))
            ap = alpha(float(prev))
            eps = (x-math.sqrt(float(a))*x0)/math.sqrt(1-float(a))
            x = math.sqrt(float(ap))*x0+math.sqrt(1-float(ap))*eps
        return self.cpu(xp.clip(x,-1,1).reshape(-1,cfg.resolution,cfg.resolution,3))
