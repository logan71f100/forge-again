@echo off
rem ============================================================================
rem forge-again launcher (Windows 10/11) -- fully self-contained.
rem First run downloads a portable Python 3.12, builds the venv and installs
rem PyTorch (CUDA 12.6) + all dependencies. Later runs skip finished steps.
rem Usage:  start.bat [sd^|xl^|flux] [--debug]
rem Env:    FORGE_MODELS_DIR  models folder   (default: .\models)
rem         FORGE_PORT        UI port         (default: 7860)
rem ============================================================================
setlocal EnableExtensions
cd /d "%~dp0"

if "%FORGE_MODELS_DIR%"=="" set "FORGE_MODELS_DIR=%~dp0models"
if "%FORGE_PORT%"=="" set "FORGE_PORT=7860"
rem HuggingFace token (optional): put a read token in .hf_token next to this
rem script to lift anonymous rate limits on model downloads. Gitignored.
if "%HF_TOKEN%"=="" if exist "%~dp0.hf_token" set /p HF_TOKEN=<"%~dp0.hf_token"
set "PYDIR=%~dp0python"
set "VENV=%~dp0venv"
set "STAMP=%VENV%\.deps_installed"
set "PYURL=https://github.com/astral-sh/python-build-standalone/releases/download/20260718/cpython-3.12.13+20260718-x86_64-pc-windows-msvc-install_only.tar.gz"
set "GITDIR=%~dp0git"
set "GITURL=https://github.com/git-for-windows/git/releases/download/v2.55.0.windows.3/MinGit-2.55.0.3-64-bit.zip"

rem ------------------------------------------------------------- mode select
rem "--debug" anywhere on the line turns on run tracing (timings, card memory
rem and decisions for every generation, written to debug-runs\); it is not a mode
set "MODE="
set "DEBUG_ARG="
for %%A in (%*) do (
    if /i "%%~A"=="--debug" ( set "DEBUG_ARG=--debug" ) else ( if not defined MODE set "MODE=%%~A" )
)
if "%MODE%"=="" if exist "%~dp0current_mode.txt" set /p MODE=<"%~dp0current_mode.txt"
rem no argument and no saved mode: default to sd -- modes switch in one click
rem from the UI once running, so there is no reason to block on a menu here
if "%MODE%"=="" set "MODE=sd"
if "%MODE%"=="1" goto sd
if /i "%MODE%"=="sd" goto sd
if "%MODE%"=="3" goto flux
if /i "%MODE%"=="flux" goto flux
goto xl

:sd
echo   -^> SD 1.5 mode
set "MODENAME=sd"
set "REPLACER_DEF_SAMPLER=DPM++ 2M"
set "REPLACER_DEF_SCHEDULER=Karras"
set "REPLACER_DEF_WIDTH=512"
set "REPLACER_DEF_HEIGHT=512"
set "REPLACER_DEF_STEPS=25"
set "REPLACER_DEF_CFG=7.0"
set "REPLACER_DEF_DENOISE=0.5"
set "REPLACER_FLUX_GUIDANCE=3.5"
goto common

:xl
echo   -^> SDXL mode
set "MODENAME=xl"
set "REPLACER_DEF_SAMPLER=DPM++ 2M"
set "REPLACER_DEF_SCHEDULER=Karras"
set "REPLACER_DEF_WIDTH=1024"
set "REPLACER_DEF_HEIGHT=1024"
set "REPLACER_DEF_STEPS=25"
set "REPLACER_DEF_CFG=5.0"
set "REPLACER_DEF_DENOISE=0.75"
set "REPLACER_FLUX_GUIDANCE=3.5"
goto common

:flux
echo   -^> Flux Fill mode
set "MODENAME=flux"
set "REPLACER_DEF_SAMPLER=Euler"
set "REPLACER_DEF_SCHEDULER=Simple"
set "REPLACER_DEF_WIDTH=1024"
set "REPLACER_DEF_HEIGHT=1024"
set "REPLACER_DEF_STEPS=20"
set "REPLACER_DEF_CFG=1.0"
set "REPLACER_DEF_DENOISE=1.0"
set "REPLACER_FLUX_GUIDANCE=30"
goto common

:common
set "REPLACER_DEF_MASK_EXPAND=15"
set "REPLACER_DEF_BOX_THRESHOLD=0.35"
set "REPLACER_DEF_MASK_BLUR=6"
set "REPLACER_DEF_PADDING=48"
set "REPLACER_DEF_FILL=original"

rem --------------------------------------------------------------- bootstrap
if not exist "%PYDIR%\python.exe" (
    echo [bootstrap] Downloading portable Python 3.12 ...
    curl -L --fail -o "%~dp0_py.tar.gz" "%PYURL%" || goto :fail
    echo [bootstrap] Extracting Python ...
    if exist "%~dp0_pytmp" rmdir /s /q "%~dp0_pytmp"
    mkdir "%~dp0_pytmp"
    tar -xzf "%~dp0_py.tar.gz" -C "%~dp0_pytmp" || goto :fail
    move "%~dp0_pytmp\python" "%PYDIR%" >nul || goto :fail
    rmdir /s /q "%~dp0_pytmp"
    del "%~dp0_py.tar.gz"
)

rem launch.py clones three helper repos (assets, huggingface_guess, BLIP) and
rem calls `git rev-parse` on them even when they already exist, so git is a hard
rem requirement -- not an optional convenience. Bootstrap a portable MinGit the
rem same way Python is bootstrapped, so a machine without Git for Windows still
rem works. Only used when git isn't already on PATH.
where git >nul 2>&1
if errorlevel 1 (
    if not exist "%GITDIR%\cmd\git.exe" (
        echo [bootstrap] git not found; downloading portable Git ...
        curl -L --fail -o "%~dp0_git.zip" "%GITURL%" || goto :failgit
        echo [bootstrap] Extracting Git ...
        if exist "%GITDIR%" rmdir /s /q "%GITDIR%"
        mkdir "%GITDIR%"
        tar -xf "%~dp0_git.zip" -C "%GITDIR%" || goto :failgit
        del "%~dp0_git.zip"
    )
    set "PATH=%GITDIR%\cmd;%PATH%"
)

if not exist "%VENV%\Scripts\python.exe" (
    echo [bootstrap] Creating virtual environment ...
    "%PYDIR%\python.exe" -m venv "%VENV%" || goto :fail
)

rem The stamp records a fingerprint of requirements_versions.txt, not just "ok".
rem With a boolean stamp an upgraded install never re-ran pip, so dependency
rem changes (including security bumps) only ever reached fresh installs.
rem Capture via a temp file, NOT `for /f (' "..exe" .. ')`: for/f runs its
rem command through cmd/c, which strips the outer quotes, so a venv path with a
rem space (e.g. "C:\Stable Diffusion\...") split the command and REQHASH came
rem back empty -- the stamp then held "ECHO is off." and deps reinstalled on
rem every launch (issue #7). Have Python write the hash; read it with set /p.
set "REQHASH="
set "REQHASHFILE=%VENV%\.reqhash.tmp"
"%VENV%\Scripts\python.exe" -c "import hashlib,io;open(r'%REQHASHFILE%','w').write(hashlib.sha256(open(r'%~dp0requirements_versions.txt','rb').read()).hexdigest()[:16])" 2>nul
if exist "%REQHASHFILE%" set /p REQHASH=<"%REQHASHFILE%"
if exist "%REQHASHFILE%" del "%REQHASHFILE%" >nul 2>&1

set "NEEDDEPS=1"
if exist "%STAMP%" if defined REQHASH findstr /x /c:"%REQHASH%" "%STAMP%" >nul 2>&1 && set "NEEDDEPS="

if defined NEEDDEPS (
    if exist "%STAMP%" echo [bootstrap] requirements_versions.txt changed since last install -- updating ...
    echo [bootstrap] Upgrading pip ...
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
)

rem PyTorch depends on the graphics card, so card_setup.py picks the build: the
rem current one for RTX 20-series and newer, the older one for the cards and
rem drivers that one left behind. It runs on every start and says nothing when
rem the right build is installed, so a new card or a newer driver is picked up
rem by itself. "python card_setup.py show" says what it found.
"%VENV%\Scripts\python.exe" "%~dp0card_setup.py" torch || goto :fail

if defined NEEDDEPS (
    echo [bootstrap] Installing requirements ...
    "%VENV%\Scripts\python.exe" -m pip install --no-build-isolation -r "%~dp0requirements_versions.txt" || goto :fail
    if defined REQHASH (>"%STAMP%" echo %REQHASH%) else (>"%STAMP%" echo unknown)
    echo [bootstrap] Environment ready.
)

rem Extension installers run on every startup and can pull pinned packages past
rem their documented caps (onnxruntime wants protobuf>=4, open-clip-torch caps
rem it <4). Restore any drift so the pins are self-correcting.
"%VENV%\Scripts\python.exe" "%~dp0check_pins.py"

rem --------------------------------------------------------------- configure
rem Fatal: a failed mode write leaves the UI pointed at the wrong model folder.
"%VENV%\Scripts\python.exe" "%~dp0set_mode.py" %MODENAME% || goto :fail

rem AI assistant vision model (~7.5 GB, first run only; set FORGE_NO_LLM=1 to skip)
rem Deliberately NOT fatal: a failed or interrupted model download shouldn't
rem stop Forge itself from starting -- the assistant just stays unavailable.
"%VENV%\Scripts\python.exe" "%~dp0download_llm.py"
if errorlevel 1 echo [warn] The AI assistant model download did not complete. Forge will start without it.

rem ControlNet models (~6GB, first run only). Forge fetches preprocessors on
rem demand but expects the models themselves to be placed by hand; this gets a
rem working set. Runs once -- see download_controlnet.py for the env vars.
"%VENV%\Scripts\python.exe" "%~dp0download_controlnet.py"
if errorlevel 1 echo [warn] ControlNet model download did not complete. Forge will start without them.

rem extra launch arguments: one line in extra-args.txt (optional, next to this
rem script) and/or the FORGE_EXTRA_ARGS environment variable
set "EXTRA_ARGS="
if exist "%~dp0extra-args.txt" set /p EXTRA_ARGS=<"%~dp0extra-args.txt"

rem open the UI in the default browser once it is up (set FORGE_NO_BROWSER=1
rem to suppress, e.g. for headless/service use)
set "AUTOLAUNCH=--autolaunch"
if defined FORGE_NO_BROWSER set "AUTOLAUNCH="

:launch
set /p CKMODE=<"%~dp0current_mode.txt"
set "SD_WEBUI_RESTART=1"
rem Unbuffered stdout. Python block-buffers when its output is a FILE rather
rem than a console, so `start.bat > run.log` -- the capture this script tells
rem people to use for a bug report -- runs thousands of characters behind. A
rem stalled generation's console output was still sitting unflushed in the
rem buffer while that very stall was being diagnosed, which is precisely when
rem it is needed and precisely when the process will not exit to flush it.
set "PYTHONUNBUFFERED=1"

rem Expandable segments let the CUDA caching allocator grow and reuse one
rem virtual region instead of a pile of fixed-size blocks. Without it a decode
rem can fail a 256 MB request while holding GIGABYTES of reserved-but-
rem unusable cache -- observed here as an OOM with 6.92 GB allocated against a
rem 10.12 GB limit, i.e. not exhaustion but fragmentation. Matters most on a
rem card too small to hold the model, where weights are streamed in and out
rem every run and the allocator is churned hardest.
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

set "HF_HOME=%FORGE_MODELS_DIR%\hf-cache"
"%VENV%\Scripts\python.exe" "%~dp0launch.py" --listen --port %FORGE_PORT% --api --no-half-vae --disable-xformers --skip-python-version-check --ckpt-dir "%FORGE_MODELS_DIR%\checkpoints\%CKMODE%" --lora-dir "%FORGE_MODELS_DIR%\Lora" --vae-dir "%FORGE_MODELS_DIR%\VAE" --text-encoder-dir "%FORGE_MODELS_DIR%\text_encoder" --esrgan-models-path "%FORGE_MODELS_DIR%\ESRGAN" %AUTOLAUNCH% %DEBUG_ARG% %EXTRA_ARGS% %FORGE_EXTRA_ARGS%

set "RC=%ERRORLEVEL%"

rem UI-triggered restarts relaunch through this loop: mark them so the server
rem does not open another browser tab each time
if exist "%~dp0tmp\restart" ( del /q "%~dp0tmp\restart" & set "SD_WEBUI_RESTARTING=1" & goto launch )

rem Without this check a crash and a clean shutdown looked identical: the
rem window simply vanished, taking the traceback with it.
if not "%RC%"=="0" goto :crashed
exit /b 0

:crashed
echo.
echo [forge] Forge exited with error code %RC%.
echo [forge] The messages above this line explain why. Frequent causes:
echo [forge]   * a dependency failed to install -^> delete venv\.deps_installed and re-run
echo [forge]   * an out-of-date NVIDIA driver
echo [forge]   * the port is already in use     -^> set FORGE_PORT to something else
echo [forge]
echo [forge] To capture everything for a bug report:  start.bat ^> run.log 2^>^&1
echo.
pause
exit /b %RC%

:failgit
echo.
echo [bootstrap] Could not download or extract portable Git.
echo [bootstrap] Forge needs git to fetch three helper repositories.
echo [bootstrap] Check your internet connection and re-run, or install Git for
echo [bootstrap] Windows yourself from https://git-scm.com/download/win
echo.
pause
exit /b 1

:fail
echo.
echo [bootstrap] SETUP FAILED. Fix the error above and re-run. Partial state is
echo [bootstrap] kept so a re-run resumes where it stopped.
echo.
pause
exit /b 1
