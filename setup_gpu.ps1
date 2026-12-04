<#
  One-shot GPU setup for the Toxic-Chat Detector on an NVIDIA machine.

  Creates a local virtual environment, installs the CUDA build of PyTorch plus
  the project dependencies, verifies the GPU is visible to PyTorch, builds the
  clean (leakage-free) dataset, and optionally fine-tunes BERT on the GPU.

  Usage:
    .\setup_gpu.ps1                 setup only, then build the dataset
    .\setup_gpu.ps1 -Train          also fine-tune BERT (batch 16)
    .\setup_gpu.ps1 -Train -Batch 8 use a smaller batch if VRAM is tight
    .\setup_gpu.ps1 -Cuda cu124     try a different CUDA build if the GPU is not detected

  If PowerShell blocks the script, run:
    powershell -ExecutionPolicy Bypass -File .\setup_gpu.ps1 -Train
#>
param(
    [switch]$Train,
    [int]$Batch = 16,
    [int]$Epochs = 3,
    [string]$Cuda = "cu121"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Step($msg) {
    Write-Host ""
    Write-Host "=== $msg ===" -ForegroundColor Cyan
}

# 1. Python present?
Step "Checking Python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python not found on PATH." -ForegroundColor Red
    Write-Host "Install Python 3.12 from python.org, tick Add Python to PATH, then re-run." -ForegroundColor Red
    exit 1
}
& python --version

# 2. Virtual environment
Step "Creating virtual environment (.venv)"
if (-not (Test-Path ".venv")) { & python -m venv .venv }
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip --quiet

# 3. Dependencies. Install CUDA PyTorch first so the GPU build wins over the default CPU wheel.
Step "Installing CUDA PyTorch ($Cuda) plus libraries (one-time, about 2.5 GB)"
& $vpy -m pip install torch --index-url "https://download.pytorch.org/whl/$Cuda"
& $vpy -m pip install transformers scikit-learn pandas numpy tqdm

# 4. Verify the GPU is visible
Step "Verifying GPU"
$probe = & $vpy -c "import torch; print('CUDA', torch.cuda.is_available()); print('Device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
Write-Host $probe
if ($probe -notmatch "CUDA True") {
    Write-Host "PyTorch does NOT see a GPU." -ForegroundColor Yellow
    Write-Host "Update your NVIDIA driver, or retry with a different CUDA build: .\setup_gpu.ps1 -Cuda cu124" -ForegroundColor Yellow
    Write-Host "You can still run the CPU baseline (shown at the end)." -ForegroundColor Yellow
}

# 5. Build the clean, leakage-free dataset
Step "Building clean dataset (dedupe plus split)"
& $vpy -X utf8 "src\dataset.py"

# 6. Optional training
if ($Train) {
    Step "Fine-tuning BERT on the GPU (batch=$Batch, epochs=$Epochs)"
    & $vpy -X utf8 "src\train_bert.py" --batch $Batch --epochs $Epochs
    Step "Done. Try a prediction:"
    Write-Host '  .\.venv\Scripts\python.exe -X utf8 src\predict.py --text "you always twist my words"'
}
else {
    Step "Setup complete"
    Write-Host "Train BERT on your GPU:" -ForegroundColor Green
    Write-Host "  .\.venv\Scripts\python.exe -X utf8 src\train_bert.py --batch $Batch --epochs $Epochs"
    Write-Host "Or run the fast CPU baseline (no GPU needed):" -ForegroundColor Green
    Write-Host "  .\.venv\Scripts\python.exe -X utf8 src\baseline.py"
}
