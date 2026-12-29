"""Run paired trials in a single process. No audio or input text is logged here."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    import torch

    from .engine import Engine, load_model
    from .policy import Policy
    from .serve import wav_bytes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--cfg", type=float, default=2.05)
    parser.add_argument("--kv", type=int, default=1024)
    args = parser.parse_args()
    if args.rounds < 1 or not 4 <= args.steps <= 24 or not 1 <= args.cfg <= 4:
        parser.error("Require positive rounds, 4–24 steps and CFG from 1 to 4")
    engine = Engine(load_model(args.model), Policy(args.kv, (args.steps,), (args.cfg,)))
    totals = {True: [0.0, 0.0], False: [0.0, 0.0]}
    for trial in range(args.rounds + 1):
        for eager in (True, False) if trial % 2 == 0 else (False, True):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            wave = engine.generate(
                args.text,
                args.reference,
                seed=args.seed,
                cfg=args.cfg,
                steps=args.steps,
                eager=eager,
            )
            audio = wav_bytes(wave)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not eager and engine.last_route != "graph":
                raise RuntimeError("Input exceeds graph budget, increase --kv")
            duration = len(wave) / 48000
            if trial:
                totals[eager][0] += elapsed
                totals[eager][1] += duration
            print(
                json.dumps(
                    dict(
                        trial=trial,
                        warmup=not trial,
                        seconds=elapsed,
                        audio_seconds=duration,
                        rtf=elapsed / duration,
                        wav_sha256=hashlib.sha256(audio).hexdigest(),
                        peak_mib=torch.cuda.max_memory_allocated() // 2**20,
                        **engine.stats(),
                    )
                ),
                flush=True,
            )
    rtf = {k: t / d for k, (t, d) in totals.items()}
    print(
        json.dumps(
            {
                "eager_rtf": rtf[True],
                "graph_rtf": rtf[False],
                "speedup": rtf[True] / rtf[False],
            }
        )
    )


if __name__ == "__main__":
    main()
