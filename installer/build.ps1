# Builds installer\build\out\BetterWindowsSearch-Setup-<version>.exe
#
# Needs Inno Setup 6 (https://jrsoftware.org/isinfo.php). Everything else is fetched.
#   powershell -ExecutionPolicy Bypass -File installer\build.ps1 [-Iscc path\to\ISCC.exe] [-Uv path\to\uv.exe]
param(
    [string]$Iscc,
    [string]$Uv
)
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$repo = Split-Path $here -Parent
$build = Join-Path $here "build"
New-Item -ItemType Directory -Force $build | Out-Null

# uv: bundled into the installer, and used here to build the wheel.
$uvExe = Join-Path $build "uv.exe"
if ($Uv) {
    Copy-Item $Uv $uvExe -Force
} elseif (-not (Test-Path $uvExe)) {
    $zip = Join-Path $build "uv.zip"
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    Expand-Archive $zip (Join-Path $build "uv-unpacked") -Force
    Copy-Item (Join-Path $build "uv-unpacked\uv.exe") $uvExe -Force
    Remove-Item $zip, (Join-Path $build "uv-unpacked") -Recurse -Force
}

$wheelDir = Join-Path $build "wheel"
Remove-Item $wheelDir -Recurse -Force -ErrorAction SilentlyContinue
& $uvExe build --wheel --out-dir $wheelDir $repo
if ($LASTEXITCODE -ne 0) { throw "building the wheel failed" }

& $uvExe run --no-project --with pillow python (Join-Path $here "make_icon.py") (Join-Path $build "bws.ico")
if ($LASTEXITCODE -ne 0) { throw "drawing the icon failed" }

$version = (Select-String -Path (Join-Path $repo "pyproject.toml") -Pattern '^version\s*=\s*"(.+)"').Matches[0].Groups[1].Value

if (-not $Iscc) {
    $Iscc = @(
        (Get-Command iscc -ErrorAction SilentlyContinue).Source,
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}
if (-not $Iscc) { throw "Inno Setup 6 was not found. Install it or pass -Iscc." }

& $Iscc "/DAppVersion=$version" (Join-Path $here "bws.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Get-ChildItem (Join-Path $build "out") | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }
