"""Exercise the cache lifecycle without a GPU, model weights, or audio."""

import importlib.util
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as Obj


class FakeLM:
    forward_step = object()

    def __init__(self):
        self.kv_cache = Obj(max_length=8192)

    def setup_cache(self, batch, length, device, dtype):
        self.kv_cache = Obj(max_length=length)

    def parameters(self):
        yield Obj(is_cuda=True)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class EngineTests(unittest.TestCase):
    def setUp(self):
        import torch

        from voxcpm2_cuda.engine import Engine

        self.torch = torch
        self.calls = []
        self.refs = []
        self.m = Obj(
            base_lm=FakeLM(),
            residual_lm=FakeLM(),
            feat_decoder=FakeLM(),
            audio_vae=FakeLM(),
            feat_encoder=Obj(forward=object()),
            sample_rate=48000,
            device="cuda",
            _dtype=lambda: None,
            text_tokenizer=list,
            generate_with_prompt_cache=self.generate,
            build_prompt_cache=self.reference,
        )
        self.m.feat_decoder.solve_euler = object()
        self.engine = Engine(Obj(tts_model=self.m))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "input"
        self.path.touch()

    def reference(self, reference_wav_path):
        self.refs.append(reference_wav_path)
        return {"ref_audio_feat": Obj(shape=(22, 4, 64))}

    def generate(self, **kw):
        self.calls.append((self.m.base_lm.kv_cache, kw["seed"]))
        return self.torch.ones(1, 3), None, None

    def test_cache_identity_across_fallback_and_reference_change(self):
        e = self.engine
        for steps in (12, 10, 12):
            e.generate("test", self.path, seed=99, steps=steps)
        self.assertEqual(
            self.calls, [(e.short[0], 99), (e.full[0], 99), (e.short[0], 99)]
        )
        self.assertIs(self.calls[0][0], self.calls[2][0])
        self.assertEqual(len(self.refs), 1)
        self.path.write_bytes(b"changed")
        e.generate("x" * 990, self.path, seed=8)
        self.assertEqual(len(self.refs), 2)
        self.assertEqual(e.last_route, "eager-long")
        self.assertIs(self.calls[-1][0], e.full[0])

    def test_runtime_failure_restores_eager_without_retry(self):
        def fail(**kw):
            self.calls.append(kw["seed"])
            raise RuntimeError("test")

        self.m.generate_with_prompt_cache = fail
        with self.assertRaises(RuntimeError):
            self.engine.generate("test", self.path, seed=7)
        self.assertEqual(self.calls, [7])
        self.assertTrue(self.engine.disabled)
        self.assertIs(self.m.base_lm.kv_cache, self.engine.full[0])
        self.assertIs(self.m.feat_decoder.solve_euler, self.engine.solver.fn)
        self.m.generate_with_prompt_cache = self.generate
        self.engine.generate("test", self.path, seed=9)
        self.assertEqual(self.engine.last_route, "eager")

    def test_owner_thread_only(self):
        with (
            ThreadPoolExecutor(1) as pool,
            self.assertRaisesRegex(RuntimeError, "owns"),
        ):
            pool.submit(self.engine.generate, "hello", self.path, seed=0).result()
        self.assertFalse(self.calls)

    def test_single_patch_preserves_dense_transpose(self):
        x = self.torch.arange(256, dtype=self.torch.bfloat16)
        x = x.reshape(1, 64, 4).transpose(1, 2).unsqueeze(1)
        encoder = self.engine.encoder
        self.assertFalse(x.is_contiguous())
        buf = encoder._buffer(x)
        self.assertEqual(x.stride(), buf.stride())
        self.assertTrue(self.torch.equal(x, buf))
        self.assertNotEqual(buf.data_ptr(), x.data_ptr())
        self.assertNotEqual(encoder.signature(x), encoder.signature(x.contiguous()))
        encoder.entries[((), (encoder.signature(x),))] = "occupied"
        encoder.fn = lambda v: v
        dense = x.contiguous()
        self.assertIs(encoder(dense), dense)

    def test_batch_guards_and_order(self):
        job = {"text": "Hello", "reference": self.path, "seed": 3}
        e = self.engine
        e.batches[2] = Obj(run=lambda rows: [r.seed for r in rows])
        self.assertEqual(e.generate_batch([job, dict(job, seed=0)]), [3, 0])
        for bad in (
            [job],
            [job, dict(job, steps=7)],
            [job, dict(job, text="a" * 999)],
            [job, dict(job, seed=-1)],
        ):
            with self.assertRaises(ValueError):
                e.generate_batch(bad)
        with (
            ThreadPoolExecutor(1) as pool,
            self.assertRaisesRegex(RuntimeError, "owns"),
        ):
            pool.submit(e.generate_batch, [job, job]).result()
        self.assertFalse(e.disabled)
        self.assertIs(self.m.base_lm.kv_cache, e.full[0])
