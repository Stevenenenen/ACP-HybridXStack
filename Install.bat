@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
title ACP-HybridXStack - Installation
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "VIRTUAL_ENV="
set "UV_PROJECT_ENVIRONMENT=.venv"
set "UV_PYTHON_DOWNLOADS=automatic"
set "UV_HTTP_TIMEOUT=120"
set "PY=.venv\Scripts\python.exe"
echo ACP-HybridXStack - Windows x64 setup
echo An empty model cache needs about 22.81 GB, plus Python and dependencies.
echo You can run Install.bat again after a network interruption.
echo.
if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /i not "%PROCESSOR_ARCHITEW6432%"=="AMD64" (
  echo This installer requires x64 Windows.
  goto failed
)
for %%F in (pyproject.toml uv.lock scripts\install_assets.py scripts\encoder_files.json checkpoints\model.json) do if not exist "%%F" (
  echo Missing %%F. Extract the entire project before running Install.bat.
  goto failed
)

echo [1/4] Checking uv 0.11.13 ...
set "UV_HASH=97d32ea028fb68915fc8112d68c380b98a808f8eab86e7b1cb3542746de3ef26"
for %%U in (uv.exe) do set "UV_EXE=%%~$PATH:U"
if defined UV_EXE (
  call :verify_uv
  if not errorlevel 1 goto uv_ready
)
set "UV_EXE=cache\tools\uv-0.11.13.exe"
if exist "%UV_EXE%" (
  call :verify_uv
  if not errorlevel 1 goto uv_ready
  echo Local uv failed verification. Move "%UV_EXE%" aside before retrying.
  goto failed
)
echo Getting a private copy of uv from PyPI. No system PATH changes.
set "UV_WHEEL=https://files.pythonhosted.org/packages/d9/89/01f90839cd1204e7a328cc36da27a09bc8b1a9692d3f9b79cee0a0945e1b/uv-0.11.13-py3-none-win_amd64.whl"
powershell.exe -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue';" ^
  "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12;" ^
  "Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
  "$exe=[IO.Path]::GetFullPath($env:UV_EXE); [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($exe));" ^
  "$tmp=$exe+'.'+[Guid]::NewGuid().ToString('N'); try {" ^
  "Invoke-WebRequest -UseBasicParsing -Uri $env:UV_WHEEL -OutFile $tmp -TimeoutSec 180;" ^
  "if ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($tmp))).Replace('-','') -ne '974ec55646a7e680f91cdf4f77fbc6e2a71157240cd0efa387d458709b63ab04') {throw 'Invalid uv wheel checksum'};" ^
  "$zip=[IO.Compression.ZipFile]::OpenRead($tmp); try {" ^
  "[IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry('uv-0.11.13.data/scripts/uv.exe'),$exe)" ^
  "} finally {$zip.Dispose()} } finally {[IO.File]::Delete($tmp)}"
if errorlevel 1 goto failed
call :verify_uv
if errorlevel 1 goto failed

:uv_ready
echo [2/4] Checking Python 3.11 and locked packages ...
if not exist "%PY%" goto sync
"%PY%" -B -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,11) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 (
  echo Existing .venv is incompatible. Keep it safe and install in a fresh project folder.
  goto failed
)
"%UV_EXE%" sync --offline --check --locked --inexact --python 3.11 --default-index https://pypi.org/simple
if not errorlevel 1 goto assets

:sync
echo Preparing the local Python environment. The PyTorch download can take a while.
"%UV_EXE%" sync --locked --inexact --python 3.11 --default-index https://pypi.org/simple
if errorlevel 1 goto failed

:assets
echo [3/4] Verifying model files and downloading missing files ...
"%PY%" -B -u scripts\install_assets.py
if errorlevel 1 goto failed
echo [4/4] Testing the installed predictor components ...
"%PY%" -B -u scripts\install_assets.py --smoke-test
if errorlevel 1 goto failed
echo.
echo Installation complete. Double-click Start_Predictor.bat to launch.
if not defined ACP_INSTALL_NO_PAUSE pause
exit /b 0

:failed
echo.
echo Installation failed. Check the message above and see README.md before retrying.
if not defined ACP_INSTALL_NO_PAUSE pause
exit /b 1

:verify_uv
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; if ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($env:UV_EXE))).Replace('-','') -ne $env:UV_HASH) {exit 1}"
exit /b %errorlevel%
