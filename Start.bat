@echo off
setlocal
title MBscancrop
rem Files dropped onto Start.bat: pass the call on as it is, otherwise names with ampersands or exclamation marks fail
set "MBSCANCROP_COMMAND_LINE="
set "DROPPED="
set "FIRST="
setlocal EnableDelayedExpansion
set "LINE=!cmdcmdline!"
if /i not "!LINE:%~nx0=!"=="!LINE!" set "DROPPED=1"
for /f "delims=" %%A in ("!DROPPED!!LINE!") do (
    endlocal
    set "MBSCANCROP_COMMAND_LINE=%%A"
)
set "DROPPED="
if "%MBSCANCROP_COMMAND_LINE:~0,1%"=="1" set "DROPPED=1"
cd /d "%~dp0"
rem Own Python environment, independent of Anaconda and other installations
set "PYTHONHOME="
set "PYTHONPATH="
set "QT_PLUGIN_PATH="
set "QT_QPA_PLATFORM_PLUGIN_PATH="
set "VIRTUAL_ENV="
set "CONDA_PREFIX="
rem Otherwise Windows PowerShell finds the modules of PowerShell 7 when started from there
set "PSModulePath="
set "BASE=%LOCALAPPDATA%\MBscancrop"
set "UV_CACHE_DIR=%BASE%\cache"
set "UV_PYTHON_INSTALL_DIR=%BASE%\python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_NO_CONFIG=1"
set "UVDIR=%BASE%\uv-0.11.32"
set "SCRIPT=%~dp0program\MBscancrop.py"
if not exist "%SCRIPT%" goto notunpacked
if exist "%UVDIR%\uvw.exe" goto environment

echo First start: the program downloads its components once, about 200 MB.
echo Usually this takes 1 to 5 minutes. Please leave this window open.
echo.
set "FIRST=1"
echo Step 1 of 3: installer
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0program\setup.ps1" -Target "%UVDIR%"
if errorlevel 1 goto failed

:environment
if not defined FIRST goto sync
echo.
echo Step 2 of 3: Python and libraries (the largest part)
:sync
"%UVDIR%\uv.exe" sync --script "%SCRIPT%" --locked
if errorlevel 1 goto failed
if defined FIRST echo.
if defined FIRST echo Step 3 of 3: starting. The first time the window can take up to a minute to appear.
if defined DROPPED goto dropped
start "" "%UVDIR%\uvw.exe" run --locked --gui-script "%SCRIPT%" %*
exit /b 0

:dropped
start "" "%UVDIR%\uvw.exe" run --locked --gui-script "%SCRIPT%"
rem without /b: otherwise cmd would run whatever follows an ampersand in a dropped name
exit 0

:notunpacked
echo Please unpack the ZIP file first and then run Start.bat from the unpacked folder.
pause
if defined DROPPED exit 1
exit /b 1

:failed
echo.
echo That did not work. Please check the internet connection and run Start.bat again.
echo If that does not help, please report the text of this window on GitHub under "Issues".
pause
if defined DROPPED exit 1
exit /b 1
