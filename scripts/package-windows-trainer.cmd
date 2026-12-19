@echo off
rem Build the multi-SM OEM delivery trainer (windows-delivery preset, gs_train.exe)
rem and package it as a distributable zip + sha256 archive.
rem Usage: scripts\package-windows-trainer.cmd [output-dir] [-AllowDirty] [clean] [reconfigure]
rem   output-dir   default: build-delivery\gs_train-sm80-<timestamp>
rem   -AllowDirty  allow packaging from a dirty working tree (local testing only)
rem   clean        clean build-windows-delivery before building
rem   reconfigure  force CMake reconfiguration before building
setlocal EnableExtensions

chcp 65001 >nul
for %%i in ("%~dp0..") do set "ROOT=%%~fi"
set "BUILD=%ROOT%\build-windows-delivery"

set "OUT="
set "ALLOW_DIRTY="
set "DO_CLEAN=0"
set "DO_RECONFIGURE=0"

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="-AllowDirty" (
    set "ALLOW_DIRTY=-AllowDirty"
) else if /i "%~1"=="--allow-dirty" (
    set "ALLOW_DIRTY=-AllowDirty"
) else if /i "%~1"=="clean" (
    set "DO_CLEAN=1"
) else if /i "%~1"=="reconfigure" (
    set "DO_RECONFIGURE=1"
) else if not defined OUT (
    set "OUT=%~1"
) else (
    echo Unknown argument: %~1
    echo Usage: scripts\package-windows-trainer.cmd [output-dir] [-AllowDirty] [clean] [reconfigure]
    exit /b 1
)
shift
goto :parse_args
:args_done

if defined OUT goto :have_out
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"`) do set "STAMP=%%i"
set "OUT=%ROOT%\build-delivery\gs_train-sm80-%STAMP%"
:have_out

if defined VCINSTALLDIR goto :have_msvc
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSROOT="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT (
    echo Visual Studio with the C++ x64 tools was not found.
    exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
chcp 65001 >nul
:have_msvc

set "NEED_CONFIGURE=0"
if "%DO_CLEAN%"=="1" set "NEED_CONFIGURE=1"
if "%DO_RECONFIGURE%"=="1" set "NEED_CONFIGURE=1"

if not "%DO_CLEAN%"=="1" goto :after_clean
if not exist "%BUILD%\build.ninja" goto :after_clean
cmake --build "%BUILD%" --target clean
if errorlevel 1 exit /b 1
:after_clean

if not exist "%BUILD%\build.ninja" set "NEED_CONFIGURE=1"
if not exist "%BUILD%\CMakeCache.txt" set "NEED_CONFIGURE=1"
if not exist "%BUILD%\CMakeFiles\rules.ninja" set "NEED_CONFIGURE=1"

if "%NEED_CONFIGURE%"=="1" goto :do_configure

powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; $rules = '%BUILD%\CMakeFiles\rules.ninja'; $cache = '%BUILD%\CMakeCache.txt'; $utf8 = [System.Text.UTF8Encoding]::new($false, $true); try { [void]$utf8.GetString([System.IO.File]::ReadAllBytes($rules)) } catch { Remove-Item -Force $rules, '%BUILD%\.ninja_deps' -ErrorAction SilentlyContinue; exit 2 }; $c = [System.IO.File]::ReadAllText($cache); if ($c -notmatch '(?m)^GSPLAT_DELIVERY_MODE:BOOL=ON\r?$' -or $c -notmatch '(?m)^GSPLAT_ENABLE_GUI:BOOL=OFF\r?$' -or $c -notmatch '(?m)^ENABLE_COMPILER_CACHE:BOOL=OFF\r?$' -or $c -notmatch '(?m)^CMAKE_CUDA_ARCHITECTURES:STRING=80-virtual(;[0-9]+-real)*\r?$') { exit 2 }"
if errorlevel 2 goto :do_configure
if errorlevel 1 exit /b 1
goto :build

:do_configure
pushd "%ROOT%"
cmake --preset windows-delivery
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" exit /b %RC%

:build
cmake --build "%BUILD%" --target GeosunSplat
if errorlevel 1 exit /b 1

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0package-windows-trainer.ps1" -BuildDir "%BUILD%" -Output "%OUT%" %ALLOW_DIRTY%
exit /b %ERRORLEVEL%
