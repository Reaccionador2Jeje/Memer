"""Training and generating images with AtDev's own neural network."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from memer.trainer.checkpoint import AdamW
from .checkpoint import save,load
from .data import CaptionEncoder,synthetic,synthetic_icons,load_pairs
from .diffusion import ImageConfig,ImageDiffusion

PRESETS={"tiny":(16,192,2),"base":(32,384,2),"icons":(32,256,2),"large":(64,768,4)}


def dataset(args,resolution):
    if args.manifest:
        imgs,captions,hashes=load_pairs(args.manifest,resolution,args.examples)
        order=np.random.default_rng(args.seed).permutation(len(imgs))
        n=max(1,len(order)//10)
        v,t=order[:n],order[n:]
        fingerprint=hashlib.sha256(json.dumps(list(zip(hashes,captions)),ensure_ascii=False).encode()).hexdigest()
        return imgs[t],[captions[i] for i in t],imgs[v],[captions[i] for i in v],{
            "source":"local_manifest","sha256":fingerprint,"train":len(t),"validation":len(v)}
    renderer=synthetic_icons if args.benchmark=="icons" else synthetic
    x,c=renderer(args.examples,resolution,args.seed+100)
    v,vc=renderer(args.validation_examples,resolution,args.seed+200)
    source="original_synthetic_icons_v1" if args.benchmark=="icons" else "original_synthetic_geometry_v1"
    return x,c,v,vc,{"source":source,"seed":args.seed,
                      "train":len(x),"validation":len(v)}


def validation(model,images,cond,seed,batch):
    rng=np.random.default_rng(seed)
    total=0
    hard=0
    count=0
    for offset in range(0,len(images),batch):
        x=images[offset:offset+batch]
        c=cond[offset:offset+batch]
        noise=rng.standard_normal(x.shape,dtype=np.float32)
        t=rng.uniform(.02,.99,len(x)).astype(np.float32)
        total+=model.denoise_loss(x,c,t,noise)*len(x)
        hard+=model.denoise_loss(x,c,np.full(len(x),.98,np.float32),noise)*len(x)
        count+=len(x)
    return total/count,hard/count


def train(args):
    if min(args.steps,args.batch_size,args.examples,args.validation_examples,args.eval_every,args.save_every)<1:
        raise ValueError("training options must be positive")
    r,w,b=PRESETS[args.preset]
    if args.resume:
        model,encoder,opt,meta=load(args.resume,args.device,resume=True)
        r=model.cfg.resolution
    x,c,v,vc,provenance=dataset(args,r)
    settings={"seed":args.seed,"batch_size":args.batch_size,"lr":args.lr}
    rng=np.random.default_rng(args.seed)
    if args.resume:
        old=meta["run"]
        if old["corpus"]!=provenance or old["settings"]!=settings:
            raise ValueError("resume requires identical corpus and training settings")
        rng.bit_generator.state=old["rng"]
        history=old["history"]
    else:
        encoder=CaptionEncoder.fit(c)
        model=ImageDiffusion(ImageConfig(r,len(encoder.vocab),w,b),args.seed,args.device)
        opt=AdamW(model,lr=args.lr,decay=.001)
        history=[]
    if args.steps<=opt.step:
        raise ValueError("--steps is a total target; must exceed current step")
    cond=encoder.encode(c)
    vcond=encoder.encode(vc)
    print(json.dumps({"parameters":model.cfg.parameter_count,"config":asdict(model.cfg),
                      "corpus":provenance,"device":args.device,"start_step":opt.step}),flush=True)
    def state():
        return {"corpus":provenance,"settings":settings,"rng":rng.bit_generator.state,"history":history}
    def measure(step,loss=None):
        val,hard=validation(model,v,vcond,args.seed+300,args.batch_size)
        row={"step":step,"validation_mse":val,"validation_high_noise_mse":hard}
        if loss is not None:
            row["train_mse"]=loss
        history.append(row)
        print(json.dumps(row),flush=True)
    if not history:
        measure(0)
    started=time.monotonic()
    for step in range(opt.step+1,args.steps+1):
        idx=rng.integers(0,len(x),args.batch_size)
        clean=x[idx]
        condition=cond[idx].copy()
        condition[rng.random(args.batch_size)<.10]=0
        # Sample noise levels broadly, including nearly pure noise.
        times=rng.uniform(.02,.999,args.batch_size).astype(np.float32)
        noise=rng.standard_normal(clean.shape,dtype=np.float32)
        loss,grad=model.denoise_loss(clean,condition,times,noise,True)
        if not np.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        opt.update(model,grad)
        if step%args.eval_every==0 or step==args.steps:
            measure(step,loss)
        if step%args.save_every==0 or step==args.steps:
            save(args.output,model,encoder,optimizer=opt,run=state())
    if args.export:
        save(args.export,model,encoder,run=state())
    print(json.dumps({"checkpoint":str(args.output),"seconds":time.monotonic()-started}),flush=True)
    return 0


def image_from_array(arr):
    return Image.fromarray(np.uint8(np.clip((arr+1)*127.5,0,255)),mode="RGB")


def main(argv=None):
    p=argparse.ArgumentParser(prog="memer image",description="AtDev text-to-image model trainer")
    sub=p.add_subparsers(dest="action",required=True)
    t=sub.add_parser("train")
    t.add_argument("--preset",choices=PRESETS,default="tiny")
    t.add_argument("--benchmark",choices=["geometry","icons"],default="geometry")
    t.add_argument("--manifest",type=Path,help="licensed JSONL image-caption pairs; defaults to synthetic benchmark")
    t.add_argument("--examples",type=int,default=3000)
    t.add_argument("--validation-examples",type=int,default=128)
    t.add_argument("--steps",type=int,default=800)
    t.add_argument("--batch-size",type=int,default=32)
    t.add_argument("--eval-every",type=int,default=100)
    t.add_argument("--save-every",type=int,default=200)
    t.add_argument("--lr",type=float,default=.001)
    t.add_argument("--seed",type=int,default=17)
    t.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    t.add_argument("--output",type=Path,default=Path("checkpoints/memer-vision-train.npz"))
    t.add_argument("--export",type=Path)
    t.add_argument("--resume",type=Path)
    i=sub.add_parser("inspect")
    i.add_argument("checkpoint",type=Path)
    g=sub.add_parser("generate")
    g.add_argument("checkpoint",type=Path)
    g.add_argument("--prompt",required=True)
    g.add_argument("--output",type=Path,default=Path("memer-image.png"))
    g.add_argument("--steps",type=int,default=32)
    g.add_argument("--guidance",type=float,default=1.5)
    g.add_argument("--seed",type=int,default=17)
    g.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    g.add_argument("--upscale",type=int,default=1,help="display-only nearest-neighbor enlargement")
    a=p.parse_args(argv)
    try:
        if a.action=="train":
            if a.export and a.output.resolve()==a.export.resolve():
                raise ValueError("export must differ from training checkpoint")
            return train(a)
        model,encoder,_,meta=load(a.checkpoint,getattr(a,"device","cpu"))
        if a.action=="inspect":
            print(json.dumps({**meta,"parameters":model.cfg.parameter_count},indent=2))
        else:
            if not 1 <= a.upscale <= 16:
                raise ValueError("upscale must be 1–16")
            unknown=encoder.unknown(a.prompt)
            if unknown:
                print("Unknown caption tokens: "+", ".join(unknown))
            condition=encoder.encode([a.prompt])
            if not condition.any():
                raise ValueError("prompt has no trained vocabulary tokens")
            result=model.sample(condition,steps=a.steps,guidance=a.guidance,seed=a.seed)[0]
            image=image_from_array(result)
            if a.upscale>1:
                image=image.resize((image.width*a.upscale,image.height*a.upscale),Image.Resampling.NEAREST)
            a.output.parent.mkdir(parents=True,exist_ok=True)
            image.save(a.output,format="PNG")
            print(f"Image: {a.output} (native {model.cfg.resolution}×{model.cfg.resolution})")
        return 0
    except (ValueError,OSError,FloatingPointError,KeyError) as error:
        p.error(str(error))


if __name__=="__main__":
    raise SystemExit(main())
