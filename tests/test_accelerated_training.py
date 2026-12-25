"""Numerical correctness, deterministic training and safe checkpoint resume."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from memer.trainer.model import Config, Transformer
from memer.trainer.tokenizer import BPETokenizer
from memer.trainer.checkpoint import AdamW, load, save
from memer.trainer.corpus import read_documents, split_corpus
from memer.trainer.cli import PRESETS


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tok = BPETokenizer.train(['Hola hola español ☀️', 'Hola mundo', 'hola hola'], 300)
        self.model = Transformer(Config(self.tok.vocab_size, 8, 2, 2, 8, 16))
        self.x = np.array([[1, 2, 2, 3], [2, 3, 4, 1]])
        self.y = np.array([[2, 2, 3, 4], [3, 4, 1, 2]])

    def test_utf8_bpe_roundtrip(self):
        sentence = 'Hola ñ 世界 ☀️\n    def test():'
        self.assertEqual(self.tok.decode(self.tok.encode(sentence, True)), sentence)
        self.assertEqual(self.tok.encode(sentence), BPETokenizer(self.tok.merges).encode(sentence))

    def test_causality(self):
        a = self.model.forward([[1, 2, 3, 4]])
        b = self.model.forward([[1, 2, 9, 8]])
        np.testing.assert_allclose(a[:, :2], b[:, :2], atol=1e-6)

    def test_parameter_count(self):
        self.assertEqual(self.model.cfg.parameter_count, sum(p.size for p in self.model.p.values()))
        self.assertGreater(Config(4096, **PRESETS['base']).parameter_count, 10_000_000)

    def test_gradients(self):
        _, grads = self.model.loss(self.x, self.y, True)
        self.assertEqual(set(grads), set(self.model.p))
        # Check the strongest component per tensor against central finite differences.
        for name, param in self.model.p.items():
            idx = np.unravel_index(np.argmax(np.abs(grads[name])), param.shape)
            original = param[idx].copy()
            eps = 0.001
            param[idx] = original+eps
            upper = self.model.loss(self.x, self.y)
            param[idx] = original-eps
            lower = self.model.loss(self.x, self.y)
            param[idx] = original
            self.assertAlmostEqual(float(grads[name][idx]), (upper-lower)/(2*eps),
                                   delta=.005, msg=name)

    def test_loss_decreases_and_resume_is_exact(self):
        opt = AdamW(self.model, lr=.01)
        initial = self.model.loss(self.x, self.y)
        for _ in range(20):
            _, grads = self.model.loss(self.x, self.y, True)
            opt.update(self.model, grads)
        self.assertLess(self.model.loss(self.x, self.y), initial - .5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'resume.npz'
            save(path, self.model, self.tok, optimizer=opt, run={'test': True})
            restored, tokenizer, opt2, metadata = load(path, resume=True)
            self.assertEqual(opt.step, opt2.step)
            self.assertEqual(tokenizer.merges, self.tok.merges)
            self.assertTrue(metadata['run']['test'])
            for model, optimizer in [(self.model, opt), (restored, opt2)]:
                _, grads = model.loss(self.x, self.y, True)
                optimizer.update(model, grads)
            for k in self.model.p:
                np.testing.assert_array_equal(self.model.p[k], restored.p[k])
            self.assertEqual(self.model.generate('hello', self.tok, 0), '')

    def test_corpus_formats_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'data.txt'
            path.write_text('Usuario: Hola\nMemer: Hola.\nUsuario: Adiós\nMemer: Chao.\n\nabc\ndef\n', encoding='utf8')
            docs = read_documents([path])
            self.assertEqual(len(docs), 4)
            train, val = split_corpus([path], [], 17)
            self.assertFalse(set(train) & set(val))
            with self.assertRaises(ValueError):
                split_corpus([path], [path], 17)

    def test_weights_only_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'weights.npz'
            save(path, self.model, self.tok)
            with self.assertRaises(ValueError):
                load(path, resume=True)


if __name__ == '__main__':
    unittest.main()
