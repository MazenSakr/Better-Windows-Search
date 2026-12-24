# Run by the installer after the files are copied. Builds the app's private Python
# with everything it needs. PyTorch (about 3 GB) is only worth its size on an NVIDIA
# card; every other machine runs the model through ONNX Runtime, which is already
# among the app's own libraries and uses any DirectX 12 graphics adapter.
param(
    [Parameter(Mandatory = $true)][string]$AppDir,
    [switch]$Light
)
$ErrorActionPreference = "Stop"
$Host.UI.RawUI.WindowTitle = "Better Windows Search - downloading components"

$uv = Join-Path $AppDir "uv.exe"
$runtime = Join-Path $AppDir "runtime"
$python = Join-Path $runtime "Scripts\python.exe"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir "python"
$env:UV_CACHE_DIR = Join-Path $AppDir "cache"
$env:UV_HTTP_TIMEOUT = "300"  # the PyTorch download is large; the default 30 s gives up on slow links
# Progress bars help someone watching the window, but fill the log with thousands of lines.
if ($env:BWS_SETUP_UNATTENDED) { $env:UV_NO_PROGRESS = "1" }
try { Start-Transcript -Path (Join-Path $AppDir "setup.log") -Force | Out-Null } catch {}

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Run {
    # Downloads are resumable from uv's cache, so a dropped connection is worth retrying.
    foreach ($attempt in 1..3) {
        & $uv @args
        if ($LASTEXITCODE -eq 0) { return }
        Write-Host "That did not work (attempt $attempt of 3)." -ForegroundColor Yellow
        Start-Sleep -Seconds 5
    }
    throw "uv $($args[0]) failed with exit code $LASTEXITCODE"
}

try {
    Step "Setting up Python"
    Run venv $runtime --python 3.13 --managed-python --allow-existing

    $nvidia = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match "NVIDIA" }
    $torch = [bool]$nvidia -and -not $Light
    if ($torch) {
        Step "Downloading PyTorch for your NVIDIA graphics card (about 3 GB)"
        Run pip install --python $python torch torchvision --index-url "https://download.pytorch.org/whl/cu128"
    }

    Step "Installing Better Windows Search"
    $wheel = Get-ChildItem (Join-Path $AppDir "*.whl") | Sort-Object Name | Select-Object -Last 1
    Run pip install --python $python --reinstall-package better-windows-search $wheel.FullName
    if ($torch) { Run pip install --python $python "sentence-transformers>=6.1" }

    Step "Checking"
    $check = "import bws.ui, bws.voice, bws.onnx_embedder, onnxruntime as o, ctranslate2, sounddevice; print('ONNX Runtime', o.__version__, o.get_available_providers())"
    if ($torch) { $check += "; import torch, sentence_transformers; print('PyTorch', torch.__version__, '| NVIDIA card usable:', torch.cuda.is_available())" }
    & $python -c $check
    if ($LASTEXITCODE -ne 0) { throw "the installed app failed its self-check" }

    Remove-Item $env:UV_CACHE_DIR -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host ""
    Write-Host "Done." -ForegroundColor Green
    try { Stop-Transcript | Out-Null } catch {}
    exit 0
} catch {
    Write-Host ""
    Write-Host "Setup could not finish: $_" -ForegroundColor Red
    Write-Host "Check your internet connection and run the installer again."
    Write-Host "Details: $(Join-Path $AppDir 'setup.log')"
    try { Stop-Transcript | Out-Null } catch {}
    if (-not $env:BWS_SETUP_UNATTENDED) { Read-Host "Press Enter to close" }
    exit 1
}
