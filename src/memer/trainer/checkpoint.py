"""Atomic, pickle-free .npz weights and resumable AdamW state."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from .model import Config, Transformer
from .tokenizer import BPETokenizer


class AdamW:
    def __init__(self, model, lr=0.001, decay=0.01, clip=1.0):
        if not all(math.isfinite(v) for v in (lr, decay, clip)) or lr <= 0 or decay < 0 or clip <= 0:
            raise ValueError('invalid AdamW options')
        self.lr, self.decay, self.clip, self.step = lr, decay, clip, 0
        self.m = {k: model.xp.zeros_like(v) for k, v in model.p.items()}
        self.v = {k: model.xp.zeros_like(v) for k, v in model.p.items()}

    def update(self, model, grads, lr=None):
        xp = model.xp
        if set(grads) != set(model.p):
            raise ValueError('gradient keys differ from model')
        norm = math.sqrt(sum(float(xp.sum(g**2, dtype=xp.float64)) for g in grads.values()))
        if not math.isfinite(norm):
            raise FloatingPointError('nonfinite gradient norm; checkpoint not overwritten')
        self.step += 1
        scale = min(1, self.clip / max(norm, 1e-12))
        rate = self.lr if lr is None else lr
        for k, p in model.p.items():
            g = grads[k] * scale
            self.m[k] *= .9
            self.m[k] += .1*g
            self.v[k] *= .999
            self.v[k] += .001*g*g
            if p.ndim == 2:
                p *= 1-rate*self.decay
            p -= rate * (self.m[k] / (1-.9**self.step)) / (xp.sqrt(self.v[k] / (1-.999**self.step)) + 1e-8)
        return norm


def save(path, model, tokenizer, *, optimizer=None, run=None):
    path = Path(path)
    if path.suffix != '.npz':
        raise ValueError('new checkpoints must use .npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {'format': 'MEMER-NUMPY', 'version': 1, 'config': asdict(model.cfg),
                'tokenizer': tokenizer.to_dict(), 'run': run or {}}
    arrays = {'p.'+k: model.cpu(v) for k, v in model.p.items()}
    if optimizer is not None:
        metadata['optimizer'] = {k: getattr(optimizer, k) for k in ('lr', 'decay', 'clip', 'step')}
        for prefix, state in [('m.', optimizer.m), ('v.', optimizer.v)]:
            arrays.update({prefix+k: model.cpu(v) for k, v in state.items()})
    arrays['metadata'] = np.frombuffer(json.dumps(metadata, allow_nan=False).encode(), dtype=np.uint8)
    if any(not np.isfinite(v).all() for k, v in arrays.items() if k != 'metadata'):
        raise FloatingPointError('nonfinite checkpoint weights')
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load(path, device='cpu', resume=False):
    try:
        return _load(path, device, resume)
    except (zipfile.BadZipFile, TypeError, AttributeError, UnicodeError, KeyError) as exc:
        raise ValueError(f'invalid Memer checkpoint: {exc}') from exc


def _load(path, device, resume):
    # Reject oversized ZIP payloads before NumPy allocates arrays.
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) > 1024 or sum(i.file_size for i in infos) > 800_000_000:
            raise ValueError('checkpoint exceeds safe unpacking limits')
        if len({i.filename for i in infos}) != len(infos):
            raise ValueError('duplicate checkpoint entries')
        if archive.getinfo('metadata.npy').file_size > 4_000_000:
            raise ValueError('checkpoint metadata too large')
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data['metadata'].tobytes().decode())
        if meta.get('format') != 'MEMER-NUMPY' or meta.get('version') != 1:
            raise ValueError('unsupported checkpoint format')
        cfg = Config(**meta['config'])
        tokenizer = BPETokenizer.from_dict(meta['tokenizer'])
        if tokenizer.vocab_size != cfg.vocab_size:
            raise ValueError('checkpoint vocabulary mismatch')
        model = Transformer(cfg, device=device)

        def read(key, template):
            val = data[key]
            if val.shape != template.shape or val.dtype != np.float32 or not np.isfinite(val).all():
                raise ValueError(f'invalid array: {key}')
            return model.xp.asarray(val)

        for k, template in model.p.items():
            model.p[k] = read('p.'+k, template)
        opt = None
        if resume:
            settings = meta.get('optimizer')
            if not settings:
                raise ValueError('weights-only checkpoint cannot resume optimizer')
            opt = AdamW(model, settings['lr'], settings['decay'], settings['clip'])
            opt.step = settings['step']
            if type(opt.step) is not int or opt.step < 0:
                raise ValueError('invalid optimizer step')
            for k in model.p:
                opt.m[k] = read('m.'+k, model.p[k])
                opt.v[k] = read('v.'+k, model.p[k])
                if bool((opt.v[k] < 0).any()):
                    raise ValueError('negative Adam variance')
    return model, tokenizer, opt, meta
