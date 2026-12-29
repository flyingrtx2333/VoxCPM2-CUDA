"""Static CUDA subgraphs with dynamic prefill, sampling and termination."""

import re
import threading
from functools import lru_cache
from pathlib import Path

import torch

from .policy import Policy


class Replay:
    """Keep every captured pointer alive and limit specializations per function."""

    def __init__(self, fn, capacity, *, preserve_layout=False):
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
            self.entries[key] = self.capture(args, kwargs)
        buffers, graph, output, _stream = self.entries[key]
        for dst, src in zip(buffers, values):
            if torch.is_tensor(src):
                dst.copy_(src)
        graph.replay()
        # Upstream retains previous features across decode iterations.
        return output.clone()


class Engine:
    """Own one *uncompiled* VoxCPM2 instance on one thread and one GPU."""

    def __init__(self, model, policy=None):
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
        self.solver = Replay(
            m.feat_decoder.solve_euler, len(policy.steps) * len(policy.guidance)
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
            "references": self.reference.cache_info().currsize,
            "disabled": self.disabled,
            "route": self.last_route,
            "short_length": self.policy.short_length,
            "allocated_mib": torch.cuda.memory_allocated() // 2**20,
            "reserved_mib": torch.cuda.memory_reserved() // 2**20,
        }

    @torch.inference_mode()
    def generate(
        self, text, reference, *, seed, cfg=2.05, steps=12, limit=145, eager=False
    ):
        if threading.get_ident() != self.owner:
            raise RuntimeError("Call generate on the thread that owns the model")
        if not text.strip():
            raise ValueError("Empty text")
        text = re.sub(r"\s+", " ", text)
        path = Path(reference).resolve(strict=True)
        stat = path.stat()
        prompt = self.reference(str(path), stat.st_mtime_ns, stat.st_size)
        route = self.policy.route(
            tokens=len(self.m.text_tokenizer(text)),
            frames=prompt["ref_audio_feat"].shape[0],
            limit=limit,
            steps=steps,
            cfg=cfg,
            full_length=self.full_length,
        )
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
