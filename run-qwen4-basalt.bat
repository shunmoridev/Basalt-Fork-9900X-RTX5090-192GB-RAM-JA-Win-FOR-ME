@echo off
setlocal
set "ROOT=%~dp0"
set "ENGINE=%ROOT%build\tuned\bin\basalt.exe"
set "CONFIG=%ROOT%basalt-qwen4-nvfp4-hybrid.json"
set "PYTHON=python"
if exist "%ROOT%run-qwen4-basalt.local.bat" call "%ROOT%run-qwen4-basalt.local.bat"
set "PROFILE=%ROOT%data\profiles\qwen4exp-40x256.prof"
if not exist "%ENGINE%" (
  echo Basalt engine missing at "%ENGINE%"
  exit /b 1
)
"%PYTHON%" --version >nul 2>&1 || (
  echo Python missing at "%PYTHON%"
  exit /b 1
)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
set "TEMP=%ROOT%build"
set "TMP=%TEMP%"
set "USERPROFILE=%ROOT%build\qwen4-runtime"
if exist "%ROOT%build\qwen4-python" set "PYTHONPATH=%ROOT%build\qwen4-python;%PYTHONPATH%"
set "PYTHONDONTWRITEBYTECODE=1"
pushd "%ROOT%"
echo Basalt Qwen4 35B-A3B NVFP4 Hybrid
echo Default endpoint http://127.0.0.1:8080/v1  ^|  Ctrl+C to stop
"%PYTHON%" -m serve.server --engine-bin "%ENGINE%" --config "%CONFIG%" --expert-profile "%PROFILE%" %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
