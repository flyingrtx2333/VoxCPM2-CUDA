# RTX 4080 Laptop results

These observations describe one Windows machine and one small Mandarin workload. They are useful for comparing changes on this machine. They do not predict speed on a desktop RTX 4080 or establish quality parity.

## Paired prototype

Three short texts, three reference voices, two trials per pair, 12 diffusion steps, BF16, 48 kHz mono. The same text, style, reference, seed and guidance were used for each matched case. Each route generated 18.88 seconds. Output duration was matched across all three routes. The clips and reference recordings are private. The CSV contains only anonymous timings, lengths and memory counters.

| Route | Seconds | RTF | Audio seconds / second | Relative throughput | Peak allocated MiB | Peak reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| Eager, 8192 | 82.48 | 4.368 | 0.23 | 1.00× | 5745 | 6550 |
| Graph, 8192 | 7.82 | 0.414 | 2.41 | 10.54× | 5616 | 5962 |
| Graph, 1024 | 6.31 | 0.334 | 2.99 | 13.06× | 5363 | 5700 |

[Per-request prototype measurements](prototype.csv)

- RTX 4080 Laptop GPU, 12,282 MiB, WDDM, driver 617.42, Python 3.12.9, PyTorch 2.14.1+cu130, Transformers 4.57.6. The upstream VoxCPM2 code was from [300e4260](https://github.com/OpenBMB/VoxCPM/tree/300e4260b509066151d623dc9c0aa922cf82232b). No Triton. Allocator fraction 0.73.
- Single process, one generation at a time. Eager trials bracketed the 8192 graph trials. The short-cache trials ran last. Warmup and capture calls are omitted. Timing runs from seed setup through serialized PCM16 WAV output. RTF is summed wall time divided by summed audio duration. Peak values are maxima of PyTorch per-request peak counters. Other processes, power state and ordering can affect results.
- The prototype's eager baseline re-encoded references. Graph trials reused them. Median warmed reference processing time was about 63 ms in the eager trials. With a cached reference and only the diffusion solver captured, one 2.4-second utterance took 2.70 seconds. The full graph path took about 1.05 seconds at 8192 positions and 0.85 seconds at 1024.
- The two graph cache sizes produced identical PCM for these pairs. Graph and eager waveforms differed for all three. The test is too small to infer naturalness, pronunciation or speaker similarity across voices. Preserve existing approved audio and evaluate new renders separately.

## Deployed HTTP implementation

The service keeps both KV allocations resident, runs the model on one thread, and captures only the short route. A separate run of the same six test inputs through loopback HTTP took **6.53 seconds** for **18.88 seconds** of audio, or **RTF 0.346**. The first request after the model became ready took 14.05 seconds. The second guidance profile took 2.16 seconds on its first request. Both are excluded from the warmed timing.

[Per-request HTTP measurements](service.csv)

These measurements include localhost HTTP but exclude SSH and external queueing. Do not treat the cross-process comparison to the prototype as a controlled speedup. The CLI benchmark uses cached references on both paths and alternates trial order. Neither the CLI nor the service attempts to reproduce the private inputs.

The service also returned valid WAV files for 11 references. Two English samples used 14 steps. A non-default profile ran eagerly, then three simultaneous requests completed serially with the same PCM as their warmed sequential counterparts. This is a smoke test, not a sustained load test. GPU memory use can grow with longer outputs, more profiles or other applications.
