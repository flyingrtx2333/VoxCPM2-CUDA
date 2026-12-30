# VoxCPM2 Windows 控制面板

<img src="panel.png" alt="VoxCPM2 控制面板，示例数据" width="414">

小窗通过 Windows 任务计划程序控制一个本地语音服务，通过回环地址读取状态。打开面板不会加载模型，也不会新开网络端口。适用于 64 位 Windows 10/11、系统自带的 Windows PowerShell 5.1 和 .NET Framework 4.8。界面为简体中文。

## 已有语音服务计划任务

先在任务计划程序中确认任务名、启动命令和端口。请绑定直接运行 VoxCPM2 且在服务存活期间持续运行的任务。任务应支持手动启动和停止。只启动另一个独立进程后立即退出的脚本不适用。

在仓库根目录运行以下命令，将示例任务名换成本机任务名。位于子文件夹的任务使用完整路径，例如 `\Speech\VoxCPM2`。

~~~powershell
.\windows\install.ps1 -TaskName 'VoxCPM2' -Port 9882
~~~

脚本在本机编译 WPF 程序，默认安装在 `%LOCALAPPDATA%\VoxCPM2-CUDA`，并为当前用户创建桌面快捷方式。可用 `-Destination` 指定目录，或用 `-NoShortcut` 跳过快捷方式。程序目录下的 `panel.json` 只存任务名和端口。安装不会更改计划任务的触发器、权限或开机设置。

## 只有命令行服务

先按[本地服务指南](../README.zh-CN.md#本地服务)确认模型、声线和 Python 环境能正常工作。结束手动运行的实例，在激活虚拟环境的 Windows PowerShell 中从仓库根目录执行以下示例。它注册一个按需运行的当前用户任务，没有开机触发器。已有任务时无需重复注册。

~~~powershell
$python = Join-Path (Split-Path (Get-Command python.exe).Source) 'pythonw.exe'
$model = (Resolve-Path '.\models\VoxCPM2').Path
$voices = (Resolve-Path '.\local\voices.json').Path
$arguments = '-m voxcpm2_cuda.serve --model "{0}" --voices "{1}" --port 9882' -f $model,$voices
$action = New-ScheduledTaskAction -Execute $python -Argument $arguments -WorkingDirectory $PWD.Path
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'VoxCPM2' -Action $action -Principal $principal -Settings $settings
.\windows\install.ps1 -TaskName 'VoxCPM2' -Port 9882
~~~

## 使用

- 双击桌面 **VoxCPM2** 打开小窗。单击右上角 × 或按 Esc 收起，单击托盘图标重新打开。右击托盘图标可以退出面板。上述操作均保留服务当前状态。
- **启动服务** 启动指定任务。模型加载期间会显示启动中，直到 `/health` 就绪。权限不足时 Windows 可能要求管理员确认。
- **停止服务** 会影响使用该服务的所有应用。确认后面板会再次检查当前进程、忙碌状态和队列。检查只覆盖本机服务，无法阻止上游应用随后提交新请求。Windows 结束任务时会释放模型，服务下次启动时请求计数归零。
- 小窗可见时每三秒刷新。显存条从左到右依次表示服务预留、其余已用和可用。服务预留取自最近的 `/health` 统计，含 PyTorch 缓存。整卡数据取自 `nvidia-smi` 的 GPU 0。多卡或设备重映射时请先核对设备。**复制状态** 只复制运行摘要，不包含参考音、声线列表或合成内容。
- 若任务状态与本机端口不一致、健康检查失败或端口被其他程序占用，面板会禁用开关。请核对任务运行历史、服务日志和端口。

## 验证与卸载

运行 `powershell.exe -NoProfile -Sta -File .\tests\windows-panel.ps1` 检查界面状态与开关逻辑。若安装在其他目录，追加 `-Exe` 和程序路径。测试使用模拟状态，保留所有实际服务的运行状态。

升级前右击托盘图标退出面板，再次运行安装脚本。卸载时退出面板并移除其快捷方式和安装文件即可。服务及其计划任务独立保留。
