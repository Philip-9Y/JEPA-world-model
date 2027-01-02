# Create/refresh the two desktop shortcuts for RuthlessGrasp (internal project JEPA-Grasp).
# Uses pythonw (no console) and an ASCII-path copy of the robot-arm icon.
# The icon copy at %LOCALAPPDATA%\JepaGrasp\jepa_grasp.ico makes Explorer show
# our icon reliably (project path contains Chinese/spaces, which caused the old
# desktop icons to keep showing the Python icon).
# Run:  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts\create_studio_shortcut.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$desk = [Environment]::GetFolderPath('Desktop')
$pyw = Join-Path $root '.venv\Scripts\pythonw.exe'
$iconSrc = Join-Path $root 'assets\jepa_grasp_icon.ico'
$iconDir = Join-Path $env:LOCALAPPDATA 'JepaGrasp'
New-Item -ItemType Directory -Force -Path $iconDir | Out-Null
$icon = Join-Path $iconDir 'jepa_grasp.ico'
Copy-Item -LiteralPath $iconSrc -Destination $icon -Force
$ws = New-Object -ComObject WScript.Shell
# Remove any previous/test shortcuts created by this script (our own names only).
Get-ChildItem -LiteralPath $desk -Filter 'JEPA-Grasp*.lnk' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
Get-ChildItem -LiteralPath $desk -Filter 'RuthlessGrasp*.lnk' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

function New-Lnk($name, $module, $desc) {
    $lnk = Join-Path $desk $name
    $s = $ws.CreateShortcut($lnk)
    $s.TargetPath = $pyw
    $s.Arguments = '-m ' + $module
    $s.WorkingDirectory = $root
    $s.IconLocation = $icon + ',0'   # ASCII path: Explorer actually renders this icon
    $s.Description = $desc
    $s.WindowStyle = 1
    $s.Save()
    return $lnk
}

$l1 = New-Lnk 'RuthlessGrasp.lnk' 'experiments.studio.app' 'RuthlessGrasp 实时交互软件：真JEPA九物体规划 + 随机1物体视觉/规则入篮；训练监督；项目进程'
$l2 = New-Lnk 'RuthlessGrasp 训练.lnk' 'experiments.studio.train_app' 'RuthlessGrasp 模型训练软件：真实PyTorch训练，实时曲线，latest/best'

foreach ($l in @($l1, $l2)) {
    $s = $ws.CreateShortcut($l)
    Write-Output ("LNK=" + $l)
    Write-Output ("  target=" + $s.TargetPath + " args=" + $s.Arguments + " icon=" + $s.IconLocation + " workdir=" + $s.WorkingDirectory)
}
# Ask Explorer to refresh icons (no admin required).
try { Start-Process -FilePath "$env:SystemRoot\System32\ie4uinit.exe" -ArgumentList '-show' -WindowStyle Hidden -Wait } catch {}
try { Start-Process -FilePath "$env:SystemRoot\System32\ie4uinit.exe" -ArgumentList '-ClearIconCache' -WindowStyle Hidden -Wait } catch {}
try {
    Add-Type -Namespace Win32 -Name Shell -MemberDefinition '[DllImport("shell32.dll")] public static extern void SHChangeNotify(int eventId, int flags, IntPtr item1, IntPtr item2);'
    [Win32.Shell]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
} catch {}
