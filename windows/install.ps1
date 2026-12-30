# SPDX-License-Identifier: Apache-2.0
# Compile locally with the .NET Framework built into 64-bit Windows.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$TaskName,
    [ValidateRange(1,65535)][int]$Port = 9882,
    [string]$Destination = (Join-Path $env:LOCALAPPDATA 'VoxCPM2-CUDA'),
    [switch]$NoShortcut
)
$ErrorActionPreference = 'Stop'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$csc = Join-Path $framework 'csc.exe'
if (!(Test-Path $csc)) { throw 'The Windows .NET Framework compiler was not found.' }
$scheduler = New-Object -ComObject Schedule.Service
$scheduler.Connect()
$task = $scheduler.GetFolder('\').GetTask($TaskName)
if (!$task.Enabled) { throw 'Enable the selected scheduled task first.' }
$dir = [IO.Directory]::CreateDirectory($Destination).FullName
$exe = Join-Path $dir 'VoxCPM2.exe'
if (Get-Process -Name VoxCPM2 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) {
    throw 'Exit the panel from the notification area before updating it.'
}

# Draw the same waveform for the desktop shortcut and the tray.
Add-Type -AssemblyName System.Drawing
$icon = Join-Path $dir 'VoxCPM2.ico'
$image = New-Object Drawing.Bitmap 64,64
$g = [Drawing.Graphics]::FromImage($image)
$g.SmoothingMode = 'AntiAlias'
$brush = [Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(84,73,226))
$g.FillEllipse($brush,1,1,62,62)
$pen = [Drawing.Pen]::new([Drawing.Color]::White,4.5)
$pen.StartCap = $pen.EndCap = 'Round'
$heights = @(5,11,19,8,13)
for ($i=0; $i -lt 5; $i++) {
    $x = 14 + $i * 9
    $g.DrawLine($pen, $x, (32-$heights[$i]), $x, (32+$heights[$i]))
}
$ico = [Drawing.Icon]::FromHandle($image.GetHicon())
$file = [IO.File]::Create($icon)
try { $ico.Save($file) }
finally { $file.Dispose(); $ico.Dispose(); $g.Dispose(); $pen.Dispose(); $brush.Dispose(); $image.Dispose() }

$refs = 'System','System.Core','System.Drawing','System.Windows.Forms','System.Web.Extensions','Microsoft.CSharp','System.Xaml' |
    ForEach-Object { "/reference:$framework\$_.dll" }
$refs += 'PresentationCore','PresentationFramework','WindowsBase' |
    ForEach-Object { "/reference:$framework\WPF\$_.dll" }
& $csc /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 /utf8output @refs `
    "/out:$exe" "/win32icon:$icon" "/resource:$PSScriptRoot\Panel.xaml,Panel.xaml" `
    "$PSScriptRoot\Controller.cs" "$PSScriptRoot\Panel.cs"
if ($LASTEXITCODE) { throw "Build failed ($LASTEXITCODE)." }
@{ TaskName = $task.Path; Port = $Port } | ConvertTo-Json |
    Set-Content -Encoding UTF8 -LiteralPath (Join-Path $dir 'panel.json')
if (!$NoShortcut) {
    $desktop = [Environment]::GetFolderPath('DesktopDirectory')
    $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop 'VoxCPM2.lnk'))
    if ($shortcut.TargetPath -and $shortcut.TargetPath -ne $exe) {
        throw 'Another VoxCPM2 shortcut exists. Rename it or use -NoShortcut.'
    }
    $shortcut.TargetPath = $exe
    $shortcut.WorkingDirectory = $dir
    $shortcut.IconLocation = "$exe,0"
    $shortcut.Description = "VoxCPM2 CUDA - 127.0.0.1:$Port"
    $shortcut.Save()
}
Write-Output "Built $exe"
