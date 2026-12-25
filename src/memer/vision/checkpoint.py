"""Safe portable vision weights and optional resumable optimizer state."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from memer.trainer.checkpoint import AdamW
from .data import CaptionEncoder
from .diffusion import ImageConfig, ImageDiffusion


def save(path, model, encoder, *, optimizer=None, run=None):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("vision checkpoints must be .npz")
    path.parent.mkdir(parents=True,exist_ok=True)
    meta = {"format":"MEMER-VISION-DIFFUSION","version":1,
            "config":asdict(model.cfg),"vocabulary":encoder.vocab,"run":run or {}}
    arrays = {"p."+k:model.cpu(v) for k,v in model.p.items()}
    if optimizer:
        meta["optimizer"] = {k:getattr(optimizer,k) for k in ("lr","decay","clip","step")}
        for prefix,state in [("m.",optimizer.m),("v.",optimizer.v)]:
            arrays.update({prefix+k:model.cpu(v) for k,v in state.items()})
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("nonfinite weights")
    arrays["metadata"] = np.frombuffer(json.dumps(meta,allow_nan=False).encode(),np.uint8)
    fd,tmp = tempfile.mkstemp(prefix=path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            np.savez_compressed(stream,**arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load(path,device="cpu",resume=False):
    try:
        with zipfile.ZipFile(path) as archive:
            entries=archive.infolist()
            if len(entries)>128 or sum(x.file_size for x in entries)>460_000_000:
                raise ValueError("checkpoint exceeds safe size")
            if len({x.filename for x in entries})!=len(entries):
                raise ValueError("duplicate checkpoint entries")
            if archive.getinfo("metadata.npy").file_size>1_000_000:
                raise ValueError("oversized metadata")
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(data["metadata"].tobytes().decode())
            if meta.get("format")!="MEMER-VISION-DIFFUSION" or meta.get("version")!=1:
                raise ValueError("unsupported vision checkpoint")
            cfg=ImageConfig(**meta["config"])
            encoder=CaptionEncoder(meta["vocabulary"])
            if len(encoder.vocab)!=cfg.vocabulary:
                raise ValueError("vocabulary mismatch")
            model=ImageDiffusion(cfg,device=device)
            def read(key,template):
                value=data[key]
                if value.dtype!=np.float32 or value.shape!=template.shape or not np.isfinite(value).all():
                    raise ValueError(f"invalid tensor {key}")
                return model.xp.asarray(value)
            for k,template in model.p.items():
                model.p[k]=read("p."+k,template)
            opt=None
            if resume:
                settings=meta.get("optimizer")
                if not settings:
                    raise ValueError("weights-only checkpoint cannot resume")
                opt=AdamW(model,settings["lr"],settings["decay"],settings["clip"])
                opt.step=settings["step"]
                if type(opt.step) is not int or opt.step<0:
                    raise ValueError("invalid optimizer counter")
                for k,template in model.p.items():
                    opt.m[k]=read("m."+k,template)
                    opt.v[k]=read("v."+k,template)
                    if bool((opt.v[k]<0).any()):
                        raise ValueError("invalid Adam variance")
        return model,encoder,opt,meta
    except (zipfile.BadZipFile,TypeError,AttributeError,KeyError,UnicodeError) as exc:
        raise ValueError(f"invalid vision checkpoint: {exc}") from exc
