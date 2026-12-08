<#
.SYNOPSIS
  Create the CPU benchmark environment inside a transfer bundle on a clean Windows computer.

.DESCRIPTION
  Creates <bundle>\.venv-bench with the exact package set of the packaged EduGuard build
  (requirements-packaged-reference.txt, installed with --no-deps), the repacked llama_cpp_python 0.3.35
  CPU build from <bundle>\wheelhouse, and the CPU-only PyTorch wheel. Then runs the preflight.

  Only <bundle>\.venv-bench is created. No global Python packages, PATH entries, environment variables,
  CUDA installations or system settings are changed.

.PARAMETER Python
  Python 3.10 interpreter used to create the venv (reference: 3.10.11 x64 from python.org).
  Default: the "py -3.10" launcher.

.PARAMETER Offline
  Install only from <bundle>\wheelhouse (bundle built with --download-wheels); no internet access.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File evaluation\cpu_benchmark\setup_cpu_env.ps1
  powershell -ExecutionPolicy Bypass -File evaluation\cpu_benchmark\setup_cpu_env.ps1 -Python C:\Python310\python.exe -Offline
#>
param(
    [string]$Python = "",
    [switch]$Offline
)
$ErrorActionPreference = "Stop"
$Bundle = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Bundle
$Req = Join-Path $PSScriptRoot "requirements-packaged-reference.txt"
$Wheelhouse = Join-Path $Bundle "wheelhouse"
$Venv = Join-Path $Bundle ".venv-bench"
$VenvPy = Join-Path $Venv "Scripts\python.exe"

Write-Host "Bundle: $Bundle"
if (-not (Test-Path (Join-Path $Bundle "evaluation\cpu_benchmark\artifacts.lock.json"))) { throw "Not a transfer bundle: artifacts.lock.json missing." }
if (-not (Get-ChildItem $Wheelhouse -Filter "llama_cpp_python-0.3.35-*.whl" -ErrorAction SilentlyContinue)) {
    throw "wheelhouse\llama_cpp_python-0.3.35-*.whl missing; rebuild the bundle with make_transfer_bundle.py."
}

# ---- 1. Python 3.10 ---------------------------------------------------------------------------
if ($Python) { $PyExe = $Python; $PyArgs = @() } else { $PyExe = "py"; $PyArgs = @("-3.10") }
$ver = & $PyExe @PyArgs -c "import sys, platform; print(platform.python_version(), platform.architecture()[0])"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 not found. Install Python 3.10.11 (64-bit) from python.org or pass -Python <path>." }
Write-Host "Python: $ver"
if ($ver -notmatch "^3\.10\.\d+ 64bit") { throw "Python 3.10 64-bit is required (found: $ver)." }
if ($ver -notmatch "^3\.10\.11 ") { Write-Warning "Reference Python is 3.10.11; preflight will report the difference." }

# ---- 2. venv ----------------------------------------------------------------------------------
if (Test-Path $VenvPy) {
    Write-Host "Reusing $Venv"
} else {
    & $PyExe @PyArgs -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed." }
}

# ---- 3. packages (exact set, no dependency resolution) ----------------------------------------
$common = @("-m", "pip", "install", "--no-deps", "--disable-pip-version-check", "--only-binary=:all:",
            "--find-links", $Wheelhouse)
if ($Offline) {
    $common += @("--no-index")
} else {
    $common += @("--extra-index-url", "https://download.pytorch.org/whl/cpu")
}
& $VenvPy @common -r $Req
if ($LASTEXITCODE -ne 0) { throw "Package installation failed (see pip output above)." }
& $VenvPy -m pip check
if ($LASTEXITCODE -ne 0) { Write-Warning "pip check reported issues (the reference set is installed as-is; preflight compares versions)." }

# ---- 4. preflight -----------------------------------------------------------------------------
Write-Host ""
Write-Host "Running preflight..."
& $VenvPy -m evaluation.cpu_benchmark.preflight
$rc = $LASTEXITCODE
Write-Host ""
if ($rc -eq 0) {
    Write-Host "Environment ready. Next: the smoke test in PORTABLE_EVALUATION_GUIDE.md (section 6)."
} else {
    Write-Host "Preflight reported FAIL items; fix them before benchmarking (PORTABLE_EVALUATION_GUIDE.md, section 9)."
}
exit $rc
