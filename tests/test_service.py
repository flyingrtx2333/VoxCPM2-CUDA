import http.client
import json
import threading
import unittest
from pathlib import Path

from voxcpm2_cuda.policy import Policy
from voxcpm2_cuda.serve import Service, Voice, parse

VOICES = {"test": Voice(Path("reference.wav"), "Reader", 1.84)}


class RoutingTests(unittest.TestCase):
    def route(self, tokens=50, frames=30, limit=145, steps=12, cfg=2.05):
        return Policy().route(
            tokens=tokens,
            frames=frames,
            limit=limit,
            steps=steps,
            cfg=cfg,
            full_length=8192,
        )

    def test_budget_counts_reference_and_markers(self):
        self.assertEqual(self.route(tokens=846), "graph")
        self.assertEqual(self.route(tokens=847), "eager-long")
        with self.assertRaises(ValueError):
            self.route(frames=8000)

    def test_bounded_profiles(self):
        for steps in (7, 12, 14):
            for cfg in (1.84, 2.05):
                self.assertEqual(self.route(steps=steps, cfg=cfg), "graph")
        self.assertEqual(self.route(steps=9), "eager-custom")
        self.assertEqual(self.route(cfg=2.051), "eager-custom")
        with self.assertRaises(ValueError):
            Policy(steps=tuple(range(12)))

    def test_legacy_parameters(self):
        job = parse(
            {"speaker": "test", "style": "  calm ", "text": " Hello ", "seed": 0},
            VOICES,
        )
        self.assertEqual(
            job,
            {
                "text": "(calm)Hello",
                "seed": 0,
                "steps": 12,
                "cfg": 1.84,
                "limit": 145,
                "reference": Path("reference.wav"),
            },
        )

    def test_untrusted_inputs(self):
        for changes in (
            {"seed": -1},
            {"cfg": float("nan")},
            {"steps": 25},
            {"text": " "},
            {"text": "a" * 181},
            {"reference": "/tmp/x"},
        ):
            with self.assertRaises(ValueError):
                parse(dict({"speaker": "test", "text": "hello"}, **changes), VOICES)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.s = Service(0, VOICES)
        self.t = threading.Thread(
            target=self.s.serve_forever, args=(0.02,), daemon=True
        )
        self.t.start()

    def tearDown(self):
        self.s.shutdown()
        self.s.server_close()
        self.t.join(1)

    def call(self, method, path, body=None):
        with self.subTest(path=path):
            c = http.client.HTTPConnection(*self.s.server_address, timeout=3)
            try:
                c.request(
                    method,
                    path,
                    body=json.dumps(body) if body else None,
                    headers={"Content-Type": "application/json"},
                )
                r = c.getresponse()
                return r.status, r.read(), r.getheader("X-Inference-Route")
            finally:
                c.close()

    def test_health_and_rejection(self):
        self.assertEqual(self.s.server_address[0], "127.0.0.1")
        self.assertEqual(self.call("GET", "/health")[0], 503)
        self.s.info["status"] = "ready"
        self.assertEqual(self.call("GET", "/health")[0], 200)
        self.assertEqual(self.call("GET", "/unknown")[0], 404)
        self.assertEqual(self.call("POST", "/speak", {"text": "no speaker"})[0], 400)
        for _ in range(5):
            self.s.admission.acquire()
        self.assertEqual(self.call("POST", "/speak", {"text": "full"})[0], 429)

    def test_returns_workers_own_audio(self):
        self.s.info["status"] = "ready"

        def respond():
            job, future = self.s.pending.get(timeout=2)
            future.set_result((200, job["text"].encode(), "graph"))

        worker = threading.Thread(target=respond)
        worker.start()
        result = self.call("POST", "/speak", {"text": "check", "speaker": "test"})
        self.assertEqual(result, (200, b"check", "graph"))
        worker.join(1)


if __name__ == "__main__":
    unittest.main()
