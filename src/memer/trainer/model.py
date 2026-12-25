"""Vectorized decoder-only Transformer with explicit full backpropagation.

The model owns every parameter; NumPy provides optimized tensor operations.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
from .tokenizer import BOS, EOS, PAD


@dataclass(frozen=True)
class Config:
    vocab_size: int
    dim: int = 64
    heads: int = 4
    layers: int = 2
    context: int = 64
    ff_dim: int = 256

    def __post_init__(self):
        vals = asdict(self)
        if any(type(v) is not int or v <= 0 for v in vals.values()):
            raise ValueError('all model dimensions must be positive integers')
        if not 259 <= self.vocab_size <= 32768 or self.dim % self.heads:
            raise ValueError('invalid vocabulary or head dimension')
        if self.context > 2048 or self.layers > 24 or self.dim > 1024 or self.ff_dim > 4096:
            raise ValueError('model exceeds supported dimensions')
        if self.parameter_count > 60_000_000:
            raise ValueError('model exceeds 60 million parameters')

    @property
    def parameter_count(self):
        d, f = self.dim, self.ff_dim
        return ((self.vocab_size + self.context) * d + 2*d +
                self.layers * (4*d*d + 2*d*f + 9*d + f))


def backend(device):
    if device == 'cpu':
        return np
    if device != 'cuda':
        raise ValueError('unknown device')
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('no CUDA devices found')
        return cp
    except (ImportError, RuntimeError) as exc:
        raise ValueError('CUDA requires CuPy and a supported NVIDIA driver') from exc


class Transformer:
    def __init__(self, cfg, seed=17, device='cpu'):
        self.cfg, self.device = cfg, device
        self.xp = backend(device)
        self.p = {}
        rng = np.random.default_rng(seed)
        d, f = cfg.dim, cfg.ff_dim

        def weight(name, shape, kind='weight'):
            if kind == 'scale':
                arr = np.ones(shape, dtype=np.float32)
            elif kind == 'bias':
                arr = np.zeros(shape, dtype=np.float32)
            else:
                arr = rng.normal(0, 0.02, shape).astype(np.float32)
            self.p[name] = self.xp.asarray(arr)

        weight('embed', (cfg.vocab_size, d))
        weight('pos', (cfg.context, d))
        weight('final.g', (d,), 'scale')
        weight('final.b', (d,), 'bias')
        for i in range(cfg.layers):
            prefix = f'{i}.'
            for norm in ('n1', 'n2'):
                weight(prefix + norm + '.g', (d,), 'scale')
                weight(prefix + norm + '.b', (d,), 'bias')
            for name, shape in [('qkv', (d, 3*d)), ('out', (d, d)),
                                ('up', (d, f)), ('down', (f, d))]:
                weight(prefix + name + '.w', shape)
                weight(prefix + name + '.b', (shape[1],), 'bias')

    def cpu(self, arr):
        return arr if self.device == 'cpu' else self.xp.asnumpy(arr)

    def forward(self, tokens, retain=False):
        xp, p, c = self.xp, self.p, self.cfg
        tokens = xp.asarray(tokens, dtype=xp.int32)
        if tokens.ndim != 2 or not 0 < tokens.shape[1] <= c.context:
            raise ValueError('expected [batch, sequence] within context')
        if bool((tokens < 0).any()) or bool((tokens >= c.vocab_size).any()):
            raise ValueError('token outside vocabulary')
        b, t = tokens.shape
        d, h, k = c.dim, c.heads, c.dim // c.heads
        cache = []
        mask = xp.triu(xp.ones((t, t), dtype=bool), 1)

        def norm(x, name):
            centered = x - x.mean(axis=-1, keepdims=True)
            inv = 1 / xp.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
            z = centered * inv
            return z * p[name+'.g'] + p[name+'.b'], (z, inv)

        def linear(x, name):
            return x @ p[name+'.w'] + p[name+'.b']

        x = p['embed'][tokens] + p['pos'][:t]
        for i in range(c.layers):
            pre = f'{i}.'
            a, n1 = norm(x, pre+'n1')
            q, key, v = linear(a, pre+'qkv').reshape(b, t, 3, h, k).transpose(2, 0, 3, 1, 4)
            scores = q @ key.swapaxes(-1, -2) / math.sqrt(k)
            scores = xp.where(mask, -xp.inf, scores)
            prob = xp.exp(scores - scores.max(axis=-1, keepdims=True))
            prob /= prob.sum(axis=-1, keepdims=True)
            attended = (prob @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
            x = x + linear(attended, pre+'out')
            f, n2 = norm(x, pre+'n2')
            u = linear(f, pre+'up')
            tanh = xp.tanh(0.7978845608 * (u + 0.044715*u**3))
            gelu = .5*u*(1+tanh)
            x = x + linear(gelu, pre+'down')
            if retain:
                cache.append((a, n1, q, key, v, prob, attended, f, n2, u, tanh, gelu))
        z, final = norm(x, 'final')
        logits = z @ p['embed'].T
        return (logits, (tokens, cache, z, final)) if retain else logits

    def loss(self, inputs, targets, backward=False):
        xp, p, c = self.xp, self.p, self.cfg
        if backward:
            logits, state = self.forward(inputs, retain=True)
        else:
            logits = self.forward(inputs)
        target = xp.asarray(targets, dtype=xp.int32).reshape(-1)
        flat = logits.reshape(-1, c.vocab_size)
        if target.shape[0] != flat.shape[0] or bool((target < 0).any()) or bool((target >= c.vocab_size).any()):
            raise ValueError('invalid targets')
        rows = xp.arange(len(target))
        shifted = flat - flat.max(axis=-1, keepdims=True)
        exp = xp.exp(shifted)
        sums = exp.sum(axis=-1, keepdims=True)
        loss = float((xp.log(sums[:, 0]) - shifted[rows, target]).mean())
        if not backward:
            return loss
        g = exp / sums
        g[rows, target] -= 1
        g /= len(target)
        tokens, cache, z, final = state
        grads = {'embed': g.T @ z.reshape(-1, c.dim)}

        def linear_back(dy, x, name):
            grads[name+'.w'] = x.reshape(-1, x.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])
            grads[name+'.b'] = dy.sum(axis=(0, 1))
            return dy @ p[name+'.w'].T

        def norm_back(dy, saved, name):
            z_norm, inv = saved
            grads[name+'.g'] = (dy*z_norm).sum(axis=(0, 1))
            grads[name+'.b'] = dy.sum(axis=(0, 1))
            dz = dy*p[name+'.g']
            return inv * (dz - dz.mean(axis=-1, keepdims=True) -
                          z_norm*(dz*z_norm).mean(axis=-1, keepdims=True))

        b, t = tokens.shape
        d, h, k = c.dim, c.heads, c.dim // c.heads
        dx = norm_back((g @ p['embed']).reshape(b, t, d), final, 'final')
        for i in reversed(range(c.layers)):
            pre = f'{i}.'
            a, n1, q, key, v, prob, attended, f, n2, u, tanh, gelu = cache[i]
            dgelu = linear_back(dx, gelu, pre+'down')
            du = dgelu * (.5*(1+tanh) + .5*u*(1-tanh**2) *
                          .7978845608*(1 + 3*.044715*u**2))
            dx = dx + norm_back(linear_back(du, f, pre+'up'), n2, pre+'n2')
            da = linear_back(dx, attended, pre+'out').reshape(b, t, h, k).transpose(0, 2, 1, 3)
            dv = prob.swapaxes(-1, -2) @ da
            dp = da @ v.swapaxes(-1, -2)
            ds = prob * (dp - (dp*prob).sum(axis=-1, keepdims=True)) / math.sqrt(k)
            dq = ds @ key
            dk = ds.swapaxes(-1, -2) @ q
            dqkv = xp.stack((dq, dk, dv), axis=0).transpose(1, 3, 0, 2, 4).reshape(b, t, 3*d)
            dx = dx + norm_back(linear_back(dqkv, a, pre+'qkv'), n1, pre+'n1')
        xp.add.at(grads['embed'], tokens, dx)
        grads['pos'] = xp.zeros_like(p['pos'])
        grads['pos'][:t] = dx.sum(axis=0)
        return loss, grads

    def generate(self, prompt, tokenizer, max_new_tokens=80, temperature=.8, top_k=32, seed=17):
        if not 0 <= max_new_tokens <= 4096 or not math.isfinite(temperature) or temperature <= 0 or top_k < 1:
            raise ValueError('invalid generation options')
        rng = np.random.default_rng(seed)
        context = [BOS] + tokenizer.encode(prompt)
        output = []
        for _ in range(max_new_tokens):
            logits = self.cpu(self.forward([context[-self.cfg.context:]])[0, -1]).astype(np.float64)
            logits[[BOS, PAD]] = -np.inf
            indices = np.argsort(logits)[-min(top_k, len(logits)-2):]
            scores = logits[indices] / temperature
            probs = np.exp(scores-scores.max())
            chosen = int(rng.choice(indices, p=probs/probs.sum()))
            if chosen == EOS:
                break
            context.append(chosen)
            output.append(chosen)
        return tokenizer.decode(output)
