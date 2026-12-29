# Explicit batches on one RTX 4080 Laptop

Version 0.2 adds an opt-in batch API. It is intended for offline dubbing where several complete lines are ready at once. The existing single-line API remains available. A batch returns only when all of its waveforms are ready.

## Run locally

Use the [installation and voice map](../README.md#install) from the main README. Prepare four requests in **local/jobs.json**, using voice IDs from your own map. Each entry has the same structure as a single request.

~~~json
[
  {"speaker":"reader","text":"Ready to go?","seed":1,"cfg":1.84},
  {"speaker":"reader","text":"The rain has stopped.","seed":2},
  {"speaker":"reader","text":"The train leaves in twenty minutes.","seed":3},
  {"speaker":"reader","text":"I'll get the tickets and meet you at the station.","seed":4}
]
~~~

Start the local service and wait for readiness. To request a batch use a JSON array of exactly two or four entries.

~~~sh
curl -fsS http://127.0.0.1:9882/speak-batch -H 'Content-Type: application/json' \
  --data-binary @local/jobs.json -o speech.zip
~~~

The uncompressed ZIP contains 48 kHz mono PCM16 WAVs named 000.wav, 001.wav and so on in input order. One array counts as one queue item. The service does not regroup individual HTTP requests. The route is reported as **batch-2** or **batch-4**. Unsupported batch shapes and profiles return HTTP 400. Use the single endpoint for other profiles.

~~~python
from voxcpm2_cuda.engine import Engine, load_model

engine = Engine(load_model("models/VoxCPM2"))
waves = engine.generate_batch([
    dict(text="Ready to go?", reference="local/reader.wav", seed=1, cfg=1.84),
    dict(text="The rain has stopped.", reference="local/reader.wav", seed=2),
])
~~~

- Every row uses isolated reference conditioning, 12 diffusion steps and a configured CFG (1.84 or 2.05 by default). Specify one integer seed per row in Python. The HTTP adapter generates any omitted seed.
- Each row must fit the short context. The complete cache must have space for width × short length. Default lengths are 8192 and 1024. The engine borrows a contiguous view of the full KV storage exclusively during the batch. Standard eager prefill clears and refills it on the next use.
- Prefill runs per row. One graph per width replays diffusion, feature encoding, stop prediction and both language models with individual positions and attention masks. Each row has an independent noise generator. Finished rows are trimmed at their own first stop or generation cap. All slots execute up to the longest row. Group similar lengths for efficiency.
- Optional **--pack-dit** or **Engine(model, pack_dit=True)** combines the LocDiT Q/K/V and gate/up projections during graph capture. The original projections use views of the same storage. Only enable on a fresh, uncompiled model with fixed, bias-free projections. Do not train, change weights or reuse previously captured graphs after packing.
- After a graph runtime error the failing request is surfaced, single calls fall back to eager and batch calls require an engine restart. Use the regular single path to prioritize time to first result or compare against upstream waveforms.

## Measurements

Windows, RTX 4080 Laptop 12 GB, PyTorch BF16, 48 kHz, isolated references, cached prompts, 12 steps, generation limit 145. One process, single GPU and owner thread. The reference is the updated **single-line graph engine**, with the encoder stride fix and packing off. Historical data for the previous service is [separate](benchmarks.md).

| Mixed set, 16 renders per variant | Wall s | Audio s | RTF | Wall speedup | Mean first group s |
|---|---:|---:|---:|---:|---:|
| Serial | 19.912 | 58.24 | 0.3419 | 1.00× | 1.248 |
| Two per batch | 12.889 | 58.88 | 0.2189 | 1.54× | 1.626 |
| Four per batch | 10.181 | 58.24 | 0.1748 | 1.96× | 2.545 |
| Serial, packed | 19.223 | 57.60 | 0.3337 | 1.04× | 1.202 |
| Two, packed | 12.350 | 58.24 | 0.2120 | 1.61× | 1.526 |
| Four, packed | 10.043 | 58.24 | 0.1724 | 1.98× | 2.511 |

The mixed set used four Mandarin lines of roughly 2–5 seconds, repeated for four rounds. A second set of four short lines (three Mandarin, one English) ran for two rounds, with two inputs shared across sets. The short set took 6.930 s serial, 3.496 s at width four, and 3.357 s at width four with packing. All three produced 18.88 s of speech. These are small-sample observations.

[Anonymous per-round results](batch.csv) include summed in-process generation time through peak normalization, PCM16 serialization and GPU synchronization. They exclude graph capture, model loading, queue, network, ZIP and file I/O. The first group is the first completed call in each round, which returns one, two or four complete files. Trials reversed variant order on alternate rounds and changed row order. The first measured four-row capture itself took 5.12 s including synthesis. Batch memory counters include other resident graphs and two engine wrappers sharing the model, so they cannot isolate standalone VRAM. The two wrappers each added 36 MiB at initialization, measured using current PyTorch allocation rounded down to MiB.

The updated, warmed single path matched the raw waveform from five previously recorded upstream cases. Widths two and four changed the raw waveforms for all 16 mixed-set renders. Ordinary width four matched all four serial durations. Changing row order and testing duplicate and replacement neighbours reproduced the corresponding outputs at a fixed width in the tested cases. A local Whisper large-v3 check of 21 distinct PCM outputs found no clear missing sentences. It did show variation in a Mandarin suffix. This does not establish naturalness, speaker similarity or bitwise equivalence across widths, GPUs or seeds. Audition representative samples before use.

## Reproduce with your own inputs

Run on an idle GPU with the local service stopped. Run packed and unpacked separately to isolate their memory costs. The CLI warms each width, alternates order and keeps four fixed jobs. The research run interleaved both configurations in memory and rotated input order. Absolute timings can differ.

~~~sh
voxcpm2-batch-bench --model models/VoxCPM2 --voices local/voices.json --jobs local/jobs.json --rounds 4
voxcpm2-batch-bench --model models/VoxCPM2 --voices local/voices.json --jobs local/jobs.json --rounds 4 --pack-dit
~~~

The CLI reports aggregate timings and within-round WAV matches without writing text or recordings. No private voice map, test audio or model weights are distributed.

## Related work

The encoder buffer experiment was informed by [faster-voxcpm](https://github.com/gashel01/faster-voxcpm/blob/1ead82aeb9b036a06cac41513fa4a4440c1a5c7c/faster_voxcpm/steps.py). [Nano-vLLM VoxCPM](https://github.com/a710128/nanovllm-voxcpm/blob/b839543f66a2d3f46550d551da266d9efbe612ac/nanovllm_voxcpm/models/voxcpm2/model.py) illustrates merged projections. See also [vLLM-Omni](https://vllm.ai/blog/2026-06-23-vllm-omni-tts) for diffusion batching and [SGLang-Omni](https://github.com/sgl-project/sglang-omni/pull/4954) for throughput and latency measurement.

## Isolated CUDA experiment

[swiglu_bench.py](../experiments/swiglu_bench.py) measures BF16 SiLU followed by multiplication on synthetic packed gate/up tensors. It requires native BF16 support, a PyTorch build exposing the private CUDA runtime compilation API, NVRTC and a working CUDA toolkit environment. Run it separately with **python experiments/swiglu_bench.py**. At width four the median per operation over 16 alternating CUDA Graph timings fell from 5.72 to 2.51 microseconds. All 360,448 sampled output elements agreed for that input. The benchmark uses a fixed width of 4096 and 22 rows per utterance. The inference engine does not use this prototype. Its speedup is excluded from every synthesis result above.
