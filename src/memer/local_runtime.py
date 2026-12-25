"""Memer native inference for published INT8 exports, on CPython or Pyodide."""
import hashlib
import io
import json
import base64
import math
import zipfile

import numpy as np
from memer.trainer.model import Config, Transformer
from memer.trainer.tokenizer import BPETokenizer
from memer.vision.diffusion import ImageConfig, ImageDiffusion
from memer.vision.data import CaptionEncoder

MODELS = {"a3-tiny", "a3-base", "vision-tiny", "vision-base", "vision-icons"}
_active_id = None
_active = None

def load_int8(data, model_id, sha256):
    if model_id not in MODELS or len(data) > 20_000_000:
        raise ValueError("Unknown model or oversized checkpoint")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 1024 or sum(x.file_size for x in entries) > 90_000_000:
            raise ValueError("Checkpoint exceeds expanded size limit")
        if len({x.filename for x in entries}) != len(entries):
            raise ValueError("Duplicate checkpoint entries")
    with np.load(io.BytesIO(data), allow_pickle=False) as bundle:
        specs = json.loads(bundle["__manifest__"].item())
        if not isinstance(specs, dict) or "metadata" not in specs:
            raise ValueError("Missing tensor manifest")
        if any(k != "metadata" and not k.startswith("p.") for k in specs):
            raise ValueError("Only inference weights are allowed")
        slots = [x["slot"] for x in specs.values()]
        if len(set(slots)) != len(slots) or set(bundle.files) != set(slots) | {"__manifest__"}:
            raise ValueError("Invalid tensor mapping")
        m = specs["metadata"]
        raw = bundle[m["slot"]]
        if raw.dtype != np.uint8 or raw.size > 1_000_000 or "scale" in m:
            raise ValueError("Invalid metadata")
        meta = json.loads(raw.tobytes().decode("utf-8"))
        if meta.get("optimizer") is not None or meta.get("version") != 1:
            raise ValueError("Not an inference checkpoint")
        if model_id.startswith("a3-"):
            if meta.get("format") != "MEMER-NUMPY":
                raise ValueError("Not an A3 checkpoint")
            cfg = Config(**meta["config"])
            encoder = BPETokenizer.from_dict(meta["tokenizer"])
            if encoder.vocab_size != cfg.vocab_size:
                raise ValueError("Vocabulary mismatch")
            model = Transformer(cfg)
        else:
            if meta.get("format") != "MEMER-VISION-DIFFUSION":
                raise ValueError("Not a Vision checkpoint")
            cfg = ImageConfig(**meta["config"])
            encoder = CaptionEncoder(meta["vocabulary"])
            if len(encoder.vocab) != cfg.vocabulary:
                raise ValueError("Vocabulary mismatch")
            model = ImageDiffusion(cfg)
        if set(specs) != {"metadata"} | {"p."+k for k in model.p}:
            raise ValueError("Unexpected tensor names")
        for key, template in model.p.items():
            spec = specs["p."+key]
            a = bundle[spec["slot"]]
            if a.shape != template.shape or spec["dtype"] != "float32":
                raise ValueError("Incorrect tensor layout: "+key)
            if "scale" in spec:
                scale = float(spec["scale"])
                if a.dtype != np.int8 or not math.isfinite(scale) or scale <= 0 or np.any(a == -128):
                    raise ValueError("Invalid quantization")
                a = (a.astype(np.float64) * scale).astype(np.float32)
            elif a.dtype != np.float32:
                raise ValueError("Invalid unquantized tensor")
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite weights")
            model.p[key] = a
    return model, encoder

def activate(path, model_id, sha256):
    global _active_id, _active
    _active = None
    _active_id = None
    with open(path, "rb") as f:
        data = f.read(20_000_001)
    _active = load_int8(data, model_id, sha256)
    _active_id = model_id
    return json.dumps({"model":model_id,"parameters":_active[0].cfg.parameter_count})

def infer(request_json):
    from PIL import Image
    req = json.loads(request_json)
    if _active is None or req["model"] != _active_id:
        raise ValueError("Load the selected model first")
    prompt = req["prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
        raise ValueError("Prompt must contain 1–8000 characters")
    seed = int(req.get("seed", 17))
    if not 0 <= seed <= 4294967295:
        raise ValueError("Invalid seed")
    model, encoder = _active
    if _active_id.startswith("a3-"):
        tokens = int(req.get("tokens", 32))
        if not 1 <= tokens <= 128:
            raise ValueError("Token budget must be 1–128")
        text = model.generate(prompt, encoder, max_new_tokens=tokens, temperature=.8, top_k=32, seed=seed)
        result = {"kind":"text","text":text,"context":model.cfg.context}
    else:
        steps = int(req.get("steps", 32))
        if not 2 <= steps <= 64:
            raise ValueError("Diffusion steps must be 2–64")
        condition = encoder.encode([prompt])
        if not condition.any():
            raise ValueError("Prompt contains no recognized caption words")
        image = model.sample(condition, steps=steps, guidance=1.5, seed=seed)[0]
        buf = io.BytesIO()
        Image.fromarray(np.uint8(np.clip((image+1)*127.5,0,255))).save(buf, format="PNG")
        result = {"kind":"image","png":base64.b64encode(buf.getvalue()).decode("ascii"),
                  "width":model.cfg.resolution,"height":model.cfg.resolution,"unknown":encoder.unknown(prompt)}
    result["model"] = _active_id
    return json.dumps(result, ensure_ascii=False)
