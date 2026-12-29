"""Local-only HTTP adapter. The main thread owns all CUDA operations."""

import argparse
import io
import json
import os
import queue
import secrets
import threading
import time
import zipfile
from concurrent.futures import Future
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__


@dataclass(frozen=True)
class Voice:
    path: Path
    name: str
    cfg: float = 2.05


def parse(job, voices):
    fields = {"speaker", "style", "text", "seed", "cfg", "steps", "limit"}
    if not isinstance(job, dict) or set(job) - fields:
        raise ValueError("Invalid fields")
    voice = voices[job["speaker"]]
    text = job["text"].strip()
    style = job.get("style", "").strip()
    cfg = float(job.get("cfg", voice.cfg))
    steps = int(job.get("steps", 12))
    limit = int(job.get("limit", 145))
    seed = int(job.get("seed", secrets.randbits(32)))
    if not (
        0 < len(text) <= 180
        and len(style) <= 128
        and 1 <= cfg <= 4
        and 4 <= steps <= 24
        and 25 <= limit <= 300
        and 0 <= seed < 2**63
    ):
        raise ValueError("Invalid speech parameters")
    return {
        "text": f"({style}){text}" if style else text,
        "reference": voice.path,
        "cfg": cfg,
        "steps": steps,
        "limit": limit,
        "seed": seed,
    }


def wav_bytes(samples):
    import numpy as np
    import soundfile as sf

    peak = np.max(abs(samples))
    if not np.isfinite(peak) or peak < 0.001:
        raise ValueError("Empty or invalid audio")
    buf = io.BytesIO()
    sf.write(buf, samples * 0.88 / peak, 48000, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def parse_batch(jobs, voices):
    if not isinstance(jobs, list) or len(jobs) not in (2, 4):
        raise ValueError("Expected two or four items")
    parsed = [parse(job, voices) for job in jobs]
    if any(j["steps"] != 12 or j["cfg"] not in (1.84, 2.05) for j in parsed):
        raise ValueError("Unsupported batch profile")
    return parsed


def synthesize(engine, job):
    if not isinstance(job, list):
        return wav_bytes(engine.generate(**job))
    waves = engine.generate_batch(job)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as archive:
        for i, samples in enumerate(waves):
            archive.writestr(f"{i:03d}.wav", wav_bytes(samples))
    return buf.getvalue()


class Service(ThreadingHTTPServer):
    def __init__(self, port, voices, version=__version__):
        super().__init__(("127.0.0.1", port), Handler)
        self.voices = voices
        self.pending = queue.Queue()
        self.admission = threading.BoundedSemaphore(5)
        self.active = threading.Event()
        self.info = {
            "model": "VoxCPM2",
            "status": "loading",
            "pid": os.getpid(),
            "version": version,
            "jobs": 0,
            "failures": 0,
        }

    def status(self):
        return dict(
            self.info,
            busy=self.active.is_set() or not self.pending.empty(),
            queued=self.pending.qsize(),
        )

    def run(self, engine, device):
        self.info.update(
            sample_rate=48000,
            device=device,
            voices={k: v.name for k, v in self.voices.items()},
            **engine.stats(),
            status="ready",
        )
        print("Ready", time.ctime(), self.info["version"], flush=True)
        while True:
            job, future = self.pending.get()
            self.active.set()
            try:
                data = synthesize(engine, job)
                self.info["jobs"] += 1
                result = 200, data, engine.last_route
            except ValueError:
                self.info["failures"] += 1
                result = 400, {"error": "invalid input or audio"}, None
            except Exception as exc:  # noqa: BLE001 - resolve the pending HTTP request
                self.info["failures"] += 1
                print("Synthesis failed", type(exc).__name__, flush=True)
                result = 500, {"error": "inference failed"}, None
            finally:
                self.info.update(engine.stats())
                self.active.clear()
                self.pending.task_done()
            future.set_result(result)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, payload, route=None):
        audio = isinstance(payload, bytes)
        body = payload if audio else json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        mime = "application/zip" if self.path == "/speak-batch" else "audio/wav"
        self.send_header(
            "Content-Type", mime if audio else "application/json; charset=utf-8"
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if route:
            self.send_header("X-Inference-Route", route)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self.send(404, {})
        status = self.server.status()
        self.send(200 if status["status"] == "ready" else 503, status)

    def do_POST(self):
        if self.path not in ("/speak", "/speak-batch"):
            return self.send(404, {})
        if self.headers.get_content_type() != "application/json":
            return self.send(415, {})
        server = self.server
        if server.info["status"] != "ready":
            return self.send(503, server.status())
        if not server.admission.acquire(False):
            return self.send(429, {"error": "queue full"})
        try:
            try:
                size = int(self.headers.get("Content-Length", 0))
                batch = self.path == "/speak-batch"
                if not 1 <= size <= (32768 if batch else 8192):
                    raise ValueError
                self.connection.settimeout(10)
                parser = parse_batch if batch else parse
                job = parser(json.loads(self.rfile.read(size)), server.voices)
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                OverflowError,
                RecursionError,
                TimeoutError,
            ):
                return self.send(400, {"error": "invalid speech parameters"})
            future = Future()
            server.pending.put((job, future))
            self.send(*future.result())
        finally:
            server.admission.release()


def serve(
    model_dir, voices, *, port=9882, fraction=None, version=__version__, pack_dit=False
):
    if not voices or not all(v.path.is_file() for v in voices.values()):
        raise ValueError("Supply at least one readable voice reference")
    with Service(port, voices, version) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        import torch

        from .engine import Engine, load_model

        torch.set_num_threads(min(7, os.cpu_count() or 1))
        torch.set_num_interop_threads(1)
        engine = Engine(load_model(model_dir, fraction), pack_dit=pack_dit)
        server.run(engine, torch.cuda.get_device_name(0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--voices", type=Path, required=True)
    cli.add_argument("--port", type=int, default=9882)
    cli.add_argument("--fraction", type=float)
    cli.add_argument("--pack-dit", action="store_true")
    args = cli.parse_args()
    config = json.loads(args.voices.read_text(encoding="utf-8"))
    voices = {
        key: Voice(
            args.voices.parent / v["path"],
            v.get("name", key),
            float(v.get("cfg", 2.05)),
        )
        for key, v in config.items()
    }
    serve(
        args.model,
        voices,
        port=args.port,
        fraction=args.fraction,
        pack_dit=args.pack_dit,
    )


if __name__ == "__main__":
    main()
