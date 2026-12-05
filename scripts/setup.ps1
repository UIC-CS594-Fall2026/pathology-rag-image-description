# Windows setup, run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-BundleZip PATH] [-RawFrom DIR]
# Creates .venv and .venv-qwen (Python 3.11), fetches the bundle, models and datasets, builds Library B, makes the token.
# Stops at the first failing step. Set $env:S2_DATA first to keep the ~17 GB of data outside the repo (e.g. outside OneDrive).
param([string]$BundleZip = "", [string]$RawFrom = "")
$ErrorActionPreference = "Stop"

function Step($name, [scriptblock]$cmd) {
    Write-Host "`n== $name"
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "step failed: $name (exit $LASTEXITCODE)" }
}

$py = ".venv\Scripts\python.exe"
$qpy = ".venv-qwen\Scripts\python.exe"
Step "main venv (.venv)" { if (-not (Test-Path $py)) { py -3.11 -m venv .venv } else { $global:LASTEXITCODE = 0 } }
Step "main packages" { & $py -m pip install -r requirements.txt }
Step "Qwen venv (.venv-qwen)" { if (-not (Test-Path $qpy)) { py -3.11 -m venv .venv-qwen } else { $global:LASTEXITCODE = 0 } }
Step "Qwen packages" { & $qpy -m pip install -r requirements-qwen.txt }
if ($BundleZip) { Step "bundle" { & $py scripts\fetch_bundle.py --zip $BundleZip } }
else { Step "bundle" { & $py scripts\fetch_bundle.py } }
Write-Host "`nCONCH is gated: request access at https://huggingface.co/MahmoodLab/CONCH and log in (hf auth login) before this step."
Step "models" { & $py scripts\download_models.py }
if ($RawFrom) { Step "datasets" { & $py scripts\download_data.py --accept-licences --from $RawFrom } }
else { Step "datasets (licences)" { & $py scripts\download_data.py }; $global:LASTEXITCODE = 0
       $ok = Read-Host "Accept the PathVQA and ARCH terms printed above? (yes/no)"
       if ($ok -ne "yes") { throw "licences not accepted" }
       Step "datasets" { & $py scripts\download_data.py --accept-licences } }
Step "Library B" { & $py scripts\build_library.py }
& $py app\make_token.py --check *> $null
if ($LASTEXITCODE -ne 0) { Step "token" { & $py app\make_token.py } }
Step "check" { & $py scripts\check_setup.py }
Write-Host "`nSetup complete. Start the GPU notebook (app\gpu), then: $py app\backend\server.py --approve-g1-origin <tunnel URL> --g1-url <tunnel URL>"
