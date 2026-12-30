# VoxCPM2-CUDA

[简体中文](README.zh-CN.md)

Run [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) with bounded CUDA Graph replay on a single NVIDIA GPU. This research project targets short, reference-conditioned utterances at 48 kHz on Windows. It includes a Python engine, a loopback HTTP service and a paired benchmark. It uses PyTorch's native CUDA Graph API without Triton, torch.compile or quantization.

**Version 0.2 · [Batch inference and measurements](docs/batching.md)** — Submit two or four short lines together through **Engine.generate_batch** or **POST /speak-batch**. On a 12 GB RTX 4080 Laptop, the same 16 warmed renders took 19.91 s serially, 10.18 s in groups of four and 10.04 s in groups of four with **--pack-dit**. Batching changes the waveforms and increases time to first result. Single requests now preserve encoder input strides.

**Earlier prototype on an RTX 4080 Laptop GPU (12 GB)** · In a prototype, six warmed generations totaling 18.88 seconds of speech took 82.48 seconds in eager mode and 6.31 seconds with graph replay and a 1024-position cache. The inputs covered three short Mandarin utterances. Results depend on hardware, requests and runtime. See [measurements and limitations](docs/benchmarks.md).

## Install

Use a dedicated Python 3.12 environment with a CUDA-enabled PyTorch build and a working VoxCPM2 installation. The tested upstream revision is [300e4260](https://github.com/OpenBMB/VoxCPM/tree/300e4260b509066151d623dc9c0aa922cf82232b). This project calls its internal decoding methods. Other revisions may require changes.

~~~sh
git clone https://github.com/flyingrtx2333/VoxCPM2-CUDA.git
cd VoxCPM2-CUDA
python -m pip install -e .
python -c "import torch, voxcpm; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
~~~

To install the pinned upstream source as well, use **python -m pip install -e ".[upstream]"** in place of the installation command. Keep CUDA-enabled PyTorch and its audio dependencies compatible. Download [VoxCPM2 weights](https://huggingface.co/openbmb/VoxCPM2) separately into a local directory. Use reference audio that you have permission to use. No weights, voices or speech recordings are bundled.

## Python

~~~python
import soundfile as sf
from voxcpm2_cuda.engine import Engine, load_model

engine = Engine(load_model("models/VoxCPM2"))
audio = engine.generate(
    "The next train leaves in ten minutes.",
    "local/reader.wav", seed=42, steps=12, cfg=2.05,
)
sf.write("sample.wav", audio, 48000)
print(engine.stats())
~~~

Use the loader and engine on the same thread. Give the engine exclusive ownership of an uncompiled, single-device model with fixed weights. For a paired comparison pass **eager=True** with the same parameters. The API supports isolated reference mode with complete utterances, individually or in fixed groups of two or four. It does not implement streaming, continuation cloning or dynamic LoRA switching.

## Local HTTP server

Save a voice map as **local/voices.json**. Each file path is relative to the map.

~~~json
{
  "reader": {"name": "Reader", "path": "reader.wav", "cfg": 2.05}
}
~~~

~~~sh
voxcpm2-cuda --model models/VoxCPM2 --voices local/voices.json --port 9882
~~~

In a second terminal, wait for **ready**, then request an utterance.

~~~sh
curl -fsS http://127.0.0.1:9882/health
curl -fsS http://127.0.0.1:9882/speak -H 'Content-Type: application/json' \
  -d '{"speaker":"reader","text":"Good morning.","seed":42}' -o sample.wav
~~~

- **POST /speak** returns a peak-normalized mono PCM16 WAV. Text is limited to 180 characters. Optional fields include style (up to 128 characters), seed (0 to 2^63−1), steps (4–24, default 12), cfg (1–4, default per voice) and limit (25–300 generated patches, default 145).
- **POST /speak-batch** accepts a JSON array of two or four short 12-step requests. The response is a ZIP of WAVs in input order. See the [batch guide](docs/batching.md) for examples and limits.
- **GET /health** reports the device, voice names, queue length, allocated and reserved MiB, graph count, cached references, last route, successes and failures. The first request for a profile captures graphs and can be substantially slower. Read **X-Inference-Route** on each audio response.
- The service binds only to IPv4 loopback. It has no authentication. Keep it on a trusted machine. Five requests may be in flight, including the active job. Additional requests receive HTTP 429. The HTTP threads enqueue work for one inference thread.
- **--fraction** optionally caps PyTorch's allocator as a fraction of device capacity. Other programs, CUDA contexts and desktops also need memory. Monitor the full device.

## Windows desktop panel

On 64-bit Windows, use the [desktop and tray panel](windows/README.md) to control an existing local VoxCPM2 scheduled task. It shows service state, request counts and GPU memory. Closing the window hides it in the notification area. Stopping the service requires confirmation and an idle queue.

~~~powershell
.\windows\install.ps1 -TaskName 'VoxCPM2' -Port 9882
~~~

Replace the example task name with your own. The installer builds the Chinese-language WPF app locally and creates a desktop shortcut. It leaves the task and its boot settings intact.

## How it works

| Input | Execution |
|---|---|
| Text tokens + reference frames + 3 special tokens + generation limit ≤ 1024, steps 7/12/14 and CFG 1.84/2.05 | CUDA Graph replay |
| Larger context within the original model budget | Original full-cache eager path |
| Other valid steps or CFG values | Original full-cache eager path |

For single requests, the controller leaves text prefill, random sampling, the stop decision and VAE decoding outside captured graphs. It replays the diffusion solver, single-patch encoder and both language-model steps. Each replay updates static input buffers, including the live KV positions. Outputs are cloned before the next replay. The full and short KV buffers stay allocated at stable addresses. The default configuration allows six solver graphs plus three single-step graphs, and one extra graph for each requested batch width. Reference features use an LRU of 32 entries keyed by file path, size and modification time.

A runtime error on the graph path fails that request and disables acceleration for following calls. Inspect **disabled** and **failures**. Restart after resolving the underlying issue. A damaged CUDA context can require a process restart even for eager inference.

## Reproduce and test

Run the benchmark on an otherwise idle GPU with the HTTP service stopped. Running another process loads a second model.

~~~sh
voxcpm2-bench --model models/VoxCPM2 --reference local/reader.wav \
  --text "The next train leaves in ten minutes." --rounds 3 --seed 42 --steps 12 --kv 1024
python -m unittest discover -s tests -q
~~~

The benchmark emits JSON lines with durations, real-time factor (RTF), WAV hashes, GPU allocation and route. Both paths share the reference cache. Trial zero warms both paths. Subsequent trials alternate order. Compare the sum of elapsed time divided by the sum of generated seconds. Use multiple text lengths and voices, and listen for changes in content, timbre and prosody. A fixed seed does not guarantee identical samples across execution paths or GPUs.

## License

[Apache-2.0](LICENSE). This is an independent project. VoxCPM, model weights and other dependencies retain their own licenses.
