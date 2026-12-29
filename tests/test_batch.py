import importlib.util
import io
import unittest
import zipfile
from types import SimpleNamespace as Obj
from unittest.mock import patch

from voxcpm2_cuda.serve import Voice, parse_batch, synthesize


class ServiceBatchTests(unittest.TestCase):
    def test_order_and_mixed_guidance(self):
        voices = {"a": Voice("a.wav", "a", 1.84), "b": Voice("b.wav", "b")}
        a, b = [{"speaker": k, "text": "Hi", "seed": 9} for k in voices]
        rows = parse_batch([a, b], voices)
        self.assertEqual([v["cfg"] for v in rows], [1.84, 2.05])
        for jobs in (
            [a],
            [a, b, a],
            [a, b, a, b, a],
            [a, dict(b, steps=7)],
            [a, dict(b, cfg=2)],
        ):
            with self.assertRaises(ValueError):
                parse_batch(jobs, voices)
        engine = Obj(generate_batch=lambda jobs: [k["reference"] for k in jobs])
        with patch("voxcpm2_cuda.serve.wav_bytes", lambda name: name.encode()):
            data = synthesize(engine, rows)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(z.namelist(), ["000.wav", "001.wav"])
            self.assertEqual([z.read(n) for n in z.namelist()], [b"a.wav", b"b.wav"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class BatchTests(unittest.TestCase):
    def test_independent_stops_and_caps(self):
        from voxcpm2_cuda.batch import finish_lengths

        done = [0] * 4
        for step in range(8):
            finish_lengths(done, [1, step == 5, 0, 1], [7, 8, 8, 2], step)
        self.assertEqual(done, [4, 6, 8, 2])

    def test_cache_isolation_and_capacity(self):
        import torch

        from voxcpm2_cuda.batch import cache_view, write_prefix

        full = Obj(kv_cache=torch.zeros(2, 2, 1, 2, 64, 4))
        view = cache_view(full, 4, 16)
        self.assertEqual(view.data_ptr(), full.kv_cache.data_ptr())
        k = torch.ones(1, 2, 7, 4)
        write_prefix(view, 2, [(k, 2 * k), (3 * k, 4 * k)])
        self.assertEqual(view[:, :, 0:2].count_nonzero(), 0)
        self.assertEqual(view[:, :, 3].count_nonzero(), 0)
        self.assertTrue(torch.equal(view[1, 1, 2, :, :7], 4 * k[0]))
        self.assertEqual(view[:, :, 2, :, 7:].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            cache_view(full, 4, 17)

    def test_guidance_matches_python_scalar(self):
        import torch

        from voxcpm2_cuda.batch import Guidance

        x = torch.linspace(-2, 2, 512).reshape(2, 64, 4).bfloat16()
        scales = torch.tensor([1.84, 2.05]).view(2, 1, 1)
        self.assertTrue(
            torch.equal(Guidance(scales) * x, torch.stack([x[0] * 1.84, x[1] * 2.05]))
        )

    def test_packing_borrows_storage_and_restores_methods(self):
        import torch

        from voxcpm2_cuda.packing import PackedDiT

        layers = [torch.nn.Linear(8, i, bias=False) for i in (8, 4, 4, 12, 12)]
        a = Obj(q_proj=layers[0], k_proj=layers[1], v_proj=layers[2])
        f = Obj(gate_proj=layers[3], up_proj=layers[4])
        decoder = Obj(layers=[Obj(self_attn=a, mlp=f)])
        model = Obj(feat_decoder=Obj(estimator=Obj(decoder=decoder)))
        x = torch.randn(3, 8)
        expected = [p(x) for p in layers]
        packed = PackedDiT(model)
        for group in packed.groups:
            for layer in group.layers:
                self.assertEqual(
                    layer.weight.untyped_storage().data_ptr(), group.weight.data_ptr()
                )
        with self.assertRaisesRegex(RuntimeError, "test"), packed.capture():
            for y, p in zip(expected, layers):
                torch.testing.assert_close(p(x), y)
            raise RuntimeError("test")
        for y, p in zip(expected, layers):
            self.assertNotIn("forward", vars(p))
            torch.testing.assert_close(p(x), y)


class BatchHTTPTests(unittest.TestCase):
    def test_route_validation_and_response(self):
        import http.client
        import json
        import threading

        from voxcpm2_cuda.serve import Service

        with Service(0, {"a": Voice("a.wav", "a")}) as server:
            server.info["status"] = "ready"
            thread = threading.Thread(
                target=server.serve_forever, args=(0.02,), daemon=True
            )
            thread.start()
            try:
                row = {"text": "Hello", "speaker": "a", "seed": 99}
                for width in (1, 2, 3, 4):
                    with self.subTest(width=width):
                        conn = http.client.HTTPConnection(
                            *server.server_address, timeout=3
                        )
                        conn.request(
                            "POST",
                            "/speak-batch",
                            json.dumps([row] * width),
                            {"Content-Type": "application/json"},
                        )
                        if width in (2, 4):
                            jobs, future = server.pending.get(timeout=2)
                            self.assertEqual([j["seed"] for j in jobs], [99] * width)
                            future.set_result((200, b"zip", f"batch-{width}"))
                            server.pending.task_done()
                        resp = conn.getresponse()
                        self.assertEqual(resp.status, 200 if width in (2, 4) else 400)
                        if resp.status == 200:
                            self.assertEqual(
                                resp.getheader("Content-Type"), "application/zip"
                            )
                            self.assertEqual(
                                resp.getheader("X-Inference-Route"), f"batch-{width}"
                            )
                            self.assertEqual(resp.read(), b"zip")
                        conn.close()
            finally:
                server.shutdown()
                thread.join(2)
