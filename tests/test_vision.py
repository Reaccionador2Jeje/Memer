"""Train-from-scratch image diffusion: numerical and integration checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from memer.trainer.checkpoint import AdamW
from memer.vision.checkpoint import save,load
from memer.vision.data import CaptionEncoder,synthetic,synthetic_icons
from memer.vision.diffusion import ImageConfig,ImageDiffusion


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.images,self.captions=synthetic(12,8,17)
        self.encoder=CaptionEncoder.fit(self.captions)
        self.cond=self.encoder.encode(self.captions)
        self.model=ImageDiffusion(ImageConfig(8,len(self.encoder.vocab),32,1),seed=17)
        self.times=np.linspace(.1,.99,12,dtype=np.float32)
        self.noise=np.random.default_rng(1).standard_normal(self.images.shape,dtype=np.float32)

    def test_text_condition_translation(self):
        a=self.encoder.encode(["red circle on white background"])
        b=self.encoder.encode(["círculo rojo sobre fondo blanco"])
        np.testing.assert_array_equal(a,b)

    def test_icon_dataset(self):
        a,caption=synthetic_icons(16,16,123)
        b,caption2=synthetic_icons(16,16,123)
        self.assertEqual(a.shape,(16,16,16,3))
        self.assertEqual(caption,caption2)
        np.testing.assert_array_equal(a,b)
        self.assertGreater(len(set(caption)),1)

    def test_http_generation(self):
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from memer.security import RuntimeSecurity
        from memer import api
        import base64,io
        from PIL import Image
        with patch.object(api,"vision_runtime",(self.model,self.encoder)), patch.object(api,"runtime_config_error",None), patch.object(api,"security",RuntimeSecurity(("a"*32,),require_api_key=True)):
            with TestClient(api.app) as client:
                payload={"prompt":self.captions[0],"steps":4}
                self.assertEqual(client.post("/v1/images/generations",json=payload).status_code,401)
                r=client.post("/v1/images/generations",json=payload,headers={"Authorization":"Bearer "+"a"*32})
                self.assertEqual(r.status_code,200)
                self.assertEqual(Image.open(io.BytesIO(base64.b64decode(r.json()["data"][0]["b64_json"]))).size,(8,8))

    def test_parameter_count(self):
        self.assertEqual(self.model.cfg.parameter_count,sum(x.size for x in self.model.p.values()))

    def test_numerical_gradients(self):
        loss,grad=self.model.denoise_loss(self.images,self.cond,self.times,self.noise,True)
        self.assertEqual(set(grad),set(self.model.p))
        for k,w in self.model.p.items():
            idx=np.unravel_index(np.argmax(abs(grad[k])),w.shape)
            old=w[idx].copy()
            w[idx]=old+.0005
            hi=self.model.denoise_loss(self.images,self.cond,self.times,self.noise)
            w[idx]=old-.0005
            lo=self.model.denoise_loss(self.images,self.cond,self.times,self.noise)
            w[idx]=old
            self.assertAlmostEqual(float(grad[k][idx]),(hi-lo)/.001,delta=.004,msg=k)

    def test_learning_and_resume(self):
        opt=AdamW(self.model,lr=.004)
        initial=self.model.denoise_loss(self.images,self.cond,self.times,self.noise)
        for _ in range(30):
            loss,g=self.model.denoise_loss(self.images,self.cond,self.times,self.noise,True)
            opt.update(self.model,g)
        self.assertLess(self.model.denoise_loss(self.images,self.cond,self.times,self.noise),initial*.7)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"train.npz"
            save(path,self.model,self.encoder,optimizer=opt)
            loaded,encoder,restored,_=load(path,resume=True)
            self.assertEqual(opt.step,restored.step)
            self.assertEqual(self.encoder.vocab,encoder.vocab)
            for m,o in [(self.model,opt),(loaded,restored)]:
                _,g=m.denoise_loss(self.images,self.cond,self.times,self.noise,True)
                o.update(m,g)
            for k in self.model.p:
                np.testing.assert_array_equal(self.model.p[k],loaded.p[k])

    def test_sampling_is_seeded_and_conditioned(self):
        a=self.model.sample(self.cond[:1],steps=6,seed=123)
        b=self.model.sample(self.cond[:1],steps=6,seed=123)
        c=self.model.sample(self.cond[:1],steps=6,seed=456)
        d=self.model.sample(np.zeros_like(self.cond[:1]),steps=6,seed=123)
        self.assertEqual(a.shape,(1,8,8,3))
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,c))
        self.assertFalse(np.array_equal(a,d))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreaterEqual(a.min(),-1)
        self.assertLessEqual(a.max(),1)


if __name__=="__main__":
    unittest.main()
