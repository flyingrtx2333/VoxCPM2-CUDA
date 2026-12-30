# SPDX-License-Identifier: Apache-2.0
# No real task or server is touched. Run in Windows PowerShell -Sta after building.
param([string]$Exe = "$env:LOCALAPPDATA\VoxCPM2-CUDA\VoxCPM2.exe")
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationFramework
[Reflection.Assembly]::LoadFrom((Resolve-Path $Exe).Path) | Out-Null
$settings = [VoxPanel.Settings]::new()
$settings.Port = 9882
$panel = [VoxPanel.Panel]::new($settings)
$gpu = [VoxPanel.Gpu]::new()
$gpu.Total = 12000
$gpu.Free = 4000
$health = [VoxPanel.Health]::new()
$health.model = 'VoxCPM2'
$health.pid = 32
$health.status = 'ready'
$health.busy = $false
$health.queued = 0
$health.reserved_mib = 6200
function Test-Mode($task, $data, $closed, $expected, $enabled) {
    $state = [VoxPanel.State]::Resolve($task, $data, $closed)
    $panel.Render($state, $gpu)
    if ($state.Mode.ToString() -ne $expected -or $panel.Window.FindName('Action').IsEnabled -ne $enabled) {
        throw "Expected $expected with enabled=$enabled, got $($state.Mode)"
    }
}
Test-Mode 1 $null $true Blocked $false
Test-Mode 2 $null $true Starting $false
Test-Mode 3 $null $true Offline $true
Test-Mode 3 $null $false Blocked $false
Test-Mode 3 $health $false Blocked $false
Test-Mode 4 $null $true Starting $false
Test-Mode 4 $null $false Blocked $false
Test-Mode 4 $health $false Idle $true
$health.queued = 1
Test-Mode 4 $health $false Busy $false
$health.queued = 0
$health.busy = $true
Test-Mode 4 $health $false Busy $false
$health.busy = $null
Test-Mode 4 $health $false Blocked $false
$health.status = 'loading'
Test-Mode 4 $health $false Starting $false
$health.model = 'another-service'
Test-Mode 4 $health $false Blocked $false
Write-Output '13 panel state tests passed.'
