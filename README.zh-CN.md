# VoxCPM2-CUDA

[English](README.md) · [实测方法与数据](docs/benchmarks.md)

针对 NVIDIA 单卡的 [VoxCPM2](https://github.com/OpenBMB/VoxCPM) 推理加速实验。使用 PyTorch 原生 CUDA Graph 重放重复计算，保留模型权重、扩散步数和 48 kHz 输出。提供 Python 接口、本地 HTTP 服务和配对基准测试，适用于参考音克隆和短句配音。

## 0.2 版批量合成

同一台 RTX 4080 Laptop 12 GB，四条对白交替跑四轮，三种方案都生成 58.24 秒音频。单句路径已修复特征编码器输入布局。

| 合成方式 | 16 条总用时 | RTF | 每轮首批平均等待 |
|---|---:|---:|---:|
| 逐条 | 19.91 秒 | 0.3419 | 1.25 秒 |
| 四条并行 | 10.18 秒 | 0.1748 | 2.55 秒 |
| 四条并行并合并投影 | 10.04 秒 | 0.1724 | 2.51 秒 |

批量模式适合离线配音。交互场景优先使用逐条模式。批量版在固定宽度下能复现这组测试的输出，改变宽度后波形可能不同。建议先试听。[完整测试条件和匿名数据](docs/batching.md)

## 早期单句实测

RTX 4080 Laptop 12 GB，Windows，BF16，12 步，三种声线各两轮，共 18.88 秒音频。RTF 为总耗时除以音频总长，越低越好。

| 方案 | 热机耗时 | RTF |
|---|---:|---:|
| 原型 · 原版 8192 | 82.48 秒 | 4.368 |
| 原型 · 计算图 8192 | 7.82 秒 | 0.414 |
| 原型 · 计算图 1024 | 6.31 秒 | 0.334 |
| 独立复测 · 本机 HTTP 服务 | 6.53 秒 | 0.346 |

原型对照的最快方案吞吐量为原版的 13.06 倍。正式服务保留两套 KV 缓存，单独测量了本机 HTTP 开销。首个请求包含参考音处理、预热和捕获，实测 14.05 秒。以上数据仅代表本次短句测试。原版和加速版的波形有差异，正式使用前请试听。

## 使用

建议使用独立的 Python 3.12 环境，先装好支持 CUDA 的 PyTorch 和 [VoxCPM 指定版本](https://github.com/OpenBMB/VoxCPM/tree/300e4260b509066151d623dc9c0aa922cf82232b)。本项目使用上游内部接口，升级后需重新验证。已安装上游时执行以下命令。

~~~sh
git clone https://github.com/flyingrtx2333/VoxCPM2-CUDA.git
cd VoxCPM2-CUDA
python -m pip install -e .
~~~

也可用 **python -m pip install -e ".[upstream]"** 一并安装指定版本的上游。将 [VoxCPM2 模型](https://huggingface.co/openbmb/VoxCPM2) 下载到 **models/VoxCPM2**。仓库不含模型权重和任何声线，请自行准备获得授权的参考音。

~~~python
import soundfile as sf
from voxcpm2_cuda.engine import Engine, load_model

engine = Engine(load_model("models/VoxCPM2"))
audio = engine.generate("今天的雨停了，我们出发吧。", "local/reader.wav", seed=42)
sf.write("sample.wav", audio, 48000)
~~~

引擎需要独占模型，由同一个线程加载和推理。支持一次生成一条、两条或四条完整语音，暂不支持流式输出、续写克隆和动态切换 LoRA。

## 本地服务

创建 **local/voices.json**，音频路径相对于该文件。

~~~json
{"reader": {"name": "讲述者", "path": "reader.wav", "cfg": 2.05}}
~~~

~~~sh
voxcpm2-cuda --model models/VoxCPM2 --voices local/voices.json --port 9882
~~~

在另一个终端查询状态。返回 **ready** 后即可合成。

~~~sh
curl -fsS http://127.0.0.1:9882/health
curl -fsS http://127.0.0.1:9882/speak -H 'Content-Type: application/json' \
  -d '{"speaker":"reader","text":"雨停了，我们出发吧。","seed":42}' -o sample.wav
~~~

批量接口接收两条或四条请求，按输入顺序返回包含 000.wav、001.wav 等文件的 ZIP。每条可以有独立的参考声线、种子和 CFG。批量模式仅支持 12 步、CFG 1.84 或 2.05，且每一条都须满足短缓存限制。单独发送的请求仍然依次执行。

~~~sh
curl -fsS http://127.0.0.1:9882/speak-batch -H 'Content-Type: application/json' \
  -d '[{"speaker":"reader","text":"雨停了。","seed":42},{"speaker":"reader","text":"出发吧。","seed":43}]' -o speech.zip
~~~

Python 可调用 **engine.generate_batch(jobs)**，用 reference 路径指定声线，每条都需要 seed。可选参数 **Engine(model, pack_dit=True)** 或命令行 **--pack-dit** 会合并扩散网络的投影矩阵，使用同一份权重存储。只适合独占、固定权重的原始模型。

- 服务只监听本机回环地址，未内置认证。最多同时接受 5 个请求，通过同一推理线程依次执行，超出后返回 429。
- **/speak** 支持 speaker、text 和可选的 style、seed、steps、cfg、limit。响应为单声道 48 kHz PCM16 WAV。响应头 **X-Inference-Route** 标明本次执行路径。
- 单条请求默认加速 7、12、14 步与 CFG 1.84、2.05 的组合。风格和文本编码、参考音帧、3 个特殊标记与最大生成长度合计不超过 1024 时使用短缓存。超出短缓存或使用其他参数时自动走原版完整缓存路径。
- **/health** 显示图数量、缓存声线数、显存、队列和失败数。首次遇到新配置会捕获计算图。图执行出现运行时异常时，当前请求失败，后续单条请求使用原版路径，批量请求须等引擎重启。若 disabled 为真，排查后重启进程。
- 测试前请停下同卡的其他模型实例，避免重复加载。下面的命令先预热，再交替测试两种路径。两条路径都复用参考音缓存。结果按 JSON 行输出。

~~~sh
voxcpm2-bench --model models/VoxCPM2 --reference local/reader.wav \
  --text "今天的雨停了，我们出发吧。" --seed 42 --steps 12 --kv 1024 --rounds 3
python -m unittest discover -s tests -q
~~~

## Windows 桌面控制面板

在 64 位 Windows 上，可以从桌面或托盘打开小窗，查看语音服务状态、合成计数、排队数和 GPU 显存。关闭窗口会收起到托盘。停止服务需要确认，正在合成或排队时禁用停止按钮。

~~~powershell
.\windows\install.ps1 -TaskName 'VoxCPM2' -Port 9882
~~~

将示例任务名换成本机的语音服务计划任务名。安装脚本在本机编译并创建桌面快捷方式，保留原有计划任务和开机设置。[首次设置、日常使用与卸载](windows/README.md)

使用 [Apache-2.0](LICENSE) 许可证。上游代码、模型权重与第三方依赖遵循各自的许可。
