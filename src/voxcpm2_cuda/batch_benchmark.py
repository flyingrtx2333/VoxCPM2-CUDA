"""Time a fixed set of four isolated-reference utterances at widths 1, 2 and 4."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .serve import Voice, parse_batch, wav_bytes


def measure(engine, jobs, width):
    import torch

    if len(jobs) != 4 or width not in (1, 2, 4):
        raise ValueError("Require four jobs and width 1, 2 or 4")
    first = None
    waves, encoded = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for offset in range(0, 4, width):
        group = jobs[offset : offset + width]
        if width == 1:
            chunk = [engine.generate(**group[0])]
            if engine.last_route != "graph":
                raise ValueError("Single job did not use graph replay")
        else:
            chunk = engine.generate_batch(group)
        waves.extend(chunk)
        encoded.extend(wav_bytes(w) for w in chunk)
        torch.cuda.synchronize()
        if first is None:
            first = time.perf_counter() - start
    elapsed = time.perf_counter() - start
    duration = sum(len(w) for w in waves) / 48000
    return {
        "width": width,
        "seconds": elapsed,
        "first_group_seconds": first,
        "audio_seconds": duration,
        "rtf": elapsed / duration,
        "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
        "hashes": [hashlib.sha256(b).digest() for b in encoded],
    }


def main():
    from .engine import Engine, load_model

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--voices", type=Path, required=True)
    cli.add_argument("--jobs", type=Path, required=True)
    cli.add_argument("--rounds", type=int, default=4)
    cli.add_argument("--pack-dit", action="store_true")
    args = cli.parse_args()
    config = json.loads(args.voices.read_text(encoding="utf-8"))
    voices = {
        k: Voice(
            args.voices.parent / v["path"], v.get("name", k), float(v.get("cfg", 2.05))
        )
        for k, v in config.items()
    }
    jobs = parse_batch(json.loads(args.jobs.read_text(encoding="utf-8")), voices)
    if args.rounds < 1 or len(jobs) != 4:
        cli.error("Use four jobs and a positive number of rounds")
    engine = Engine(load_model(args.model), pack_dit=args.pack_dit)
    for width in (1, 2, 4):
        measure(engine, jobs, width)
    totals = {width: [0.0, 0.0] for width in (1, 2, 4)}
    for trial in range(args.rounds):
        order = (1, 2, 4) if trial % 2 == 0 else (4, 2, 1)
        results = {w: measure(engine, jobs, w) for w in order}
        reference = results[1]["hashes"]
        for w, r in results.items():
            hashes = r.pop("hashes")
            r.update(
                trial=trial,
                packed=args.pack_dit,
                identical_wav=sum(a == b for a, b in zip(reference, hashes)),
            )
            print(json.dumps(r), flush=True)
            totals[w][0] += r["seconds"]
            totals[w][1] += r["audio_seconds"]
    for width, (seconds, duration) in totals.items():
        print(
            json.dumps(
                {
                    "width": width,
                    "rtf": seconds / duration,
                    "wall_speedup": totals[1][0] / seconds,
                }
            )
        )


if __name__ == "__main__":
    main()
