import hashlib, io, json, tempfile, unittest
from pathlib import Path
from dataclasses import asdict
import numpy as np
from memer import local_runtime as rt
from memer.trainer.model import Config, Transformer
from memer.trainer.tokenizer import BPETokenizer
from memer.vision.diffusion import ImageConfig, ImageDiffusion
from memer.vision.data import CaptionEncoder

def fixture(model, meta):
    arrays = {"p."+k:v for k,v in model.p.items()}
    arrays["metadata"]=np.frombuffer(json.dumps(meta).encode(),np.uint8)
    out,specs={},{}
    for i,(k,a) in enumerate(arrays.items()):
        slot="t"+str(i); spec={"slot":slot,"dtype":str(a.dtype)}
        if a.dtype.kind=="f" and a.ndim>=2:
            scale=float(np.max(np.abs(a)))/127 or 1.
            out[slot]=np.clip(np.rint(a.astype(np.float64)/scale),-127,127).astype(np.int8)
            spec["scale"]=scale
        else: out[slot]=a
        specs[k]=spec
    out["__manifest__"]=np.array(json.dumps(specs))
    b=io.BytesIO(); np.savez_compressed(b,**out); return b.getvalue()

class RuntimeTests(unittest.TestCase):
    def exercise(self, model, meta, name, request):
        b=fixture(model,meta); sha=hashlib.sha256(b).hexdigest()
        with self.assertRaises(ValueError): rt.load_int8(b,name,"0"*64)
        restored,_=rt.load_int8(b,name,sha)
        for key,a in model.p.items():
            np.testing.assert_allclose(restored.p[key],a,rtol=0,atol=max(float(np.max(np.abs(a)))/254,1e-8)+1e-7)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"weights.npz"; p.write_bytes(b)
            rt.activate(str(p),name,sha)
            result=json.loads(rt.infer(json.dumps({"model":name,**request})))
            self.assertEqual(result["model"],name)
            return result
    def test_text(self):
        t=BPETokenizer.train(["hola mundo","hello world"],270)
        m=Transformer(Config(t.vocab_size,dim=16,heads=2,layers=1,context=16,ff_dim=32))
        result=self.exercise(m,{"format":"MEMER-NUMPY","version":1,"config":asdict(m.cfg),"tokenizer":t.to_dict()},"a3-tiny",{"prompt":"hola","tokens":3})
        self.assertEqual(result["kind"],"text")
    def test_vision(self):
        t=CaptionEncoder.fit(["red circle"])
        m=ImageDiffusion(ImageConfig(8,len(t.vocab),width=32,blocks=1))
        result=self.exercise(m,{"format":"MEMER-VISION-DIFFUSION","version":1,"config":asdict(m.cfg),"vocabulary":t.vocab},"vision-tiny",{"prompt":"red circle","steps":2})
        self.assertEqual(result["width"],8)
        self.assertTrue(result["png"].startswith("iVBOR"))

if __name__=="__main__": unittest.main()
