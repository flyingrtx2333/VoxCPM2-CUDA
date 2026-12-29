"""Static CUDA subgraphs with dynamic prefill, sampling and termination."""

import re
import threading
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

from .policy import Policy


class Replay:
    """Keep every captured pointer alive and limit specializations per function."""

    def __init__(
        self, fn, capacity, *, preserve_layout=False, capture_context=nullcontext
    ):
        self.capture_context = capture_context
        self.preserve_layout = preserve_layout
        self.fn = fn
        self.capacity = capacity
        self.entries = {}

    def signature(self, value):
        if torch.is_tensor(value):
            stride = value.stride() if self.preserve_layout else None
            return value.shape, value.dtype, value.device, stride
        return type(value), value

    def _buffer(self, value):
        if not torch.is_tensor(value):
            return value
        if self.preserve_layout:
            # The single-patch input is a dense transpose. Repacking it changes
            # downstream BF16 waveforms on the tested GPU.
            return value.clone(memory_format=torch.preserve_format)
        return value.contiguous().clone()

    def capture(self, args, kwargs):
        # Only deterministic parts of decoding are captured. Noise is sampled
        # upstream before solve_euler, and KV positions are explicit tensor inputs.
        values = (*args, *kwargs.values())
        buffers = tuple(self._buffer(v) for v in values)
        positional = buffers[: len(args)]
        named = dict(zip(kwargs, buffers[len(args) :]))
        current = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(3):
                self.fn(*positional, **named)
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            output = self.fn(*positional, **named)
        return buffers, graph, output, side

    def __call__(self, *args, **kwargs):
        values = (*args, *kwargs.values())
        key = (tuple(kwargs), tuple(map(self.signature, values)))
        if key not in self.entries:
            if len(self.entries) >= self.capacity:
                return self.fn(*args, **kwargs)
            with self.capture_context():
                self.entries[key] = self.capture(args, kwargs)
        buffers, graph, output, _stream = self.entries[key]
        for dst, src in zip(buffers, values):
            if torch.is_tensor(src):
                dst.copy_(src)
        graph.replay()
        # Upstream retains previous features across decode iterations.
        if isinstance(output, tuple):
            return tuple(t.clone() for t in output)
        return output.clone()


class Engine:
    """Own one *uncompiled* VoxCPM2 instance on one thread and one GPU."""

    def __init__(self, model, policy=None, *, pack_dit=False):
        policy = policy or Policy()
        self.owner = threading.get_ident()
        self.model = model
        self.m = m = model.tts_model
        self.policy = policy
        if m.sample_rate != 48000 or not all(
            next(part.parameters()).is_cuda
            for part in (m.base_lm, m.residual_lm, m.feat_decoder, m.audio_vae)
        ):
            raise ValueError("Expected VoxCPM2 on CUDA with 48 kHz output")
        self.lms = (m.base_lm, m.residual_lm)
        self.full = tuple(lm.kv_cache for lm in self.lms)
        self.full_length = min(cache.max_length for cache in self.full)
        if policy.short_length > self.full_length:
            raise ValueError("Short cache exceeds the loaded model's context")
        # Keep both KV allocations alive. Never replay a graph against a
        # replaced cache. Only the short allocation is used for capture.
        try:
            for lm in self.lms:
                lm.setup_cache(1, policy.short_length, m.device, m._dtype())
            self.short = tuple(lm.kv_cache for lm in self.lms)
        finally:
            self._select(self.full)
        self.capture_context = nullcontext
        if pack_dit:
            from .packing import PackedDiT

            self.capture_context = PackedDiT(m).capture
        self.solver = Replay(
            m.feat_decoder.solve_euler,
            len(policy.steps) * len(policy.guidance),
            capture_context=self.capture_context,
        )
        self.encoder = Replay(m.feat_encoder.forward, 1, preserve_layout=True)
        self.hooks = [
            (m.feat_decoder, "solve_euler", self.solver),
            (m.feat_encoder, "forward", self.encoder),
            *[(lm, "forward_step", Replay(lm.forward_step, 1)) for lm in self.lms],
        ]
        self.reference = lru_cache(maxsize=32)(self._reference)
        self.last_route = "idle"
        self.disabled = False
        self.batches = {}

    def _select(self, caches):
        for lm, cache in zip(self.lms, caches):
            lm.kv_cache = cache

    def _reference(self, path, mtime_ns, size):
        return self.m.build_prompt_cache(reference_wav_path=path)

    def _encode(self, features):
        if features.shape[1] == 1:
            return self.encoder(features)
        return self.encoder.fn(features)

    def stats(self):
        return {
            "captures": sum(len(r.entries) for _, _, r in self.hooks),
            "batch_captures": sum(len(b.replay.entries) for b in self.batches.values()),
            "references": self.reference.cache_info().currsize,
            "disabled": self.disabled,
            "route": self.last_route,
            "short_length": self.policy.short_length,
            "allocated_mib": torch.cuda.memory_allocated() // 2**20,
            "reserved_mib": torch.cuda.memory_reserved() // 2**20,
        }

    def _prepare(self, text, reference, cfg, steps, limit):
        if threading.get_ident() != self.owner:
            raise RuntimeError("Call generate on the thread that owns the model")
        if not text.strip():
            raise ValueError("Empty text")
        text = re.sub(r"\s+", " ", text)
        path = Path(reference).resolve(strict=True)
        stat = path.stat()
        prompt = self.reference(str(path), stat.st_mtime_ns, stat.st_size)
        tokens = self.m.text_tokenizer(text)
        route = self.policy.route(
            tokens=len(tokens),
            frames=prompt["ref_audio_feat"].shape[0],
            limit=limit,
            steps=steps,
            cfg=cfg,
            full_length=self.full_length,
        )
        return text, tokens, prompt, route

    @torch.inference_mode()
    def generate_batch(self, jobs):
        """Return complete waveforms in input order for two or four short jobs."""
        from .batch import Decoder, Row

        if threading.get_ident() != self.owner:
            raise RuntimeError("Call generate_batch on the thread that owns the model")
        if self.disabled:
            raise RuntimeError("Acceleration disabled")
        if len(jobs) not in (2, 4):
            raise ValueError("Use exactly two or four jobs")
        rows = []
        for job in jobs:
            cfg, steps = job.get("cfg", 2.05), job.get("steps", 12)
            seed, limit = job["seed"], job.get("limit", 145)
            if steps != 12 or not isinstance(seed, int) or not 0 <= seed < 2**63:
                raise ValueError("Batch jobs require 12 steps and a valid seed")
            if not isinstance(limit, int) or set(job) - {
                "text",
                "reference",
                "cfg",
                "steps",
                "seed",
                "limit",
            }:
                raise ValueError("Invalid batch parameters")
            _, tokens, prompt, route = self._prepare(
                job["text"], job["reference"], cfg, steps, limit
            )
            if route != "graph":
                raise ValueError("Batch requires short inputs and supported guidance")
            rows.append(Row(tokens, prompt["ref_audio_feat"], seed, cfg, limit))

        width = len(rows)
        try:
            if width not in self.batches:
                self.batches[width] = Decoder(self, width)
            self.last_route = f"batch-{width}"
            return self.batches[width].run(rows)
        except RuntimeError:
            self.disabled = True
            raise

    @torch.inference_mode()
    def generate(
        self, text, reference, *, seed, cfg=2.05, steps=12, limit=145, eager=False
    ):
        text, _, prompt, route = self._prepare(text, reference, cfg, steps, limit)
        self.last_route = "eager" if eager or self.disabled else route
        accelerated = self.last_route == "graph"
        try:
            if accelerated:
                self._select(self.short)
                for obj, attr, runner in self.hooks:
                    setattr(
                        obj, attr, self._encode if runner is self.encoder else runner
                    )
            wav, _, _ = self.m.generate_with_prompt_cache(
                target_text=text,
                prompt_cache=prompt,
                seed=seed,
                cfg_value=cfg,
                inference_timesteps=steps,
                max_len=limit,
                retry_badcase=False,
            )
            return wav.squeeze(0).cpu().numpy()
        except RuntimeError:
            if accelerated:
                self.disabled = True
            raise
        finally:
            if accelerated:
                for obj, attr, runner in self.hooks:
                    setattr(obj, attr, runner.fn)
                self._select(self.full)


def load_model(directory, fraction=None):
    from voxcpm import VoxCPM

    if fraction is not None:
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return VoxCPM.from_pretrained(
        str(directory),
        local_files_only=True,
        load_denoiser=False,
        optimize=False,
        device="cuda",
    )
