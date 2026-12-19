@echo off
rem Build the unified windows-release preset (GeosunSplat.exe + optional geosunsplat_tests).
rem Usage: scripts\build-windows-release.cmd [test] [clean] [reconfigure]
rem   test         Also build geosunsplat_tests (reusing all objects) and run ctest
rem   clean        Clean build outputs and reconfigure before building
rem   reconfigure  Force CMake reconfiguration before building
rem
rem With Chinese MSVC, cl reports its /showIncludes notes in UTF-8 and compiler
rem caches garble them. CMake must configure under code page 65001 with
rem ENABLE_COMPILER_CACHE=OFF so ninja tracks header dependencies reliably.
setlocal EnableExtensions

chcp 65001 >nul
for %%i in ("%~dp0..") do set "ROOT=%%~fi"
set "BUILD=%ROOT%\build-windows-release"

set "DO_TEST=0"
set "DO_CLEAN=0"
set "DO_RECONFIGURE=0"

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="test" (
    set "DO_TEST=1"
) else if /i "%~1"=="clean" (
    set "DO_CLEAN=1"
) else if /i "%~1"=="reconfigure" (
    set "DO_RECONFIGURE=1"
) else (
    echo Unknown argument: %~1
    echo Usage: scripts\build-windows-release.cmd [test] [clean] [reconfigure]
    exit /b 1
)
shift
goto :parse_args
:args_done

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

rem Clean before configuring: clean also deletes generated version .rc files.
if not "%DO_CLEAN%"=="1" goto :after_clean
if not exist "%BUILD%\build.ninja" goto :after_clean
cmake --build "%BUILD%" --target clean
if errorlevel 1 exit /b 1
:after_clean

if not exist "%BUILD%\build.ninja" set "NEED_CONFIGURE=1"
if not exist "%BUILD%\CMakeCache.txt" set "NEED_CONFIGURE=1"
if not exist "%BUILD%\CMakeFiles\rules.ninja" set "NEED_CONFIGURE=1"

if "%NEED_CONFIGURE%"=="1" goto :do_configure

powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; $rules = '%BUILD%\CMakeFiles\rules.ninja'; $cache = '%BUILD%\CMakeCache.txt'; $utf8 = [System.Text.UTF8Encoding]::new($false, $true); try { [void]$utf8.GetString([System.IO.File]::ReadAllBytes($rules)) } catch { Remove-Item -Force $rules, '%BUILD%\.ninja_deps' -ErrorAction SilentlyContinue; Write-Host 'Regenerating rules.ninja under UTF-8 (65001)...'; exit 2 }; $c = [System.IO.File]::ReadAllText($cache); if ($c -notmatch '(?m)^ENABLE_COMPILER_CACHE:BOOL=OFF\r?$' -or $c -notmatch '(?m)^GSPLAT_BUILD_TESTS:BOOL=ON\r?$') { exit 2 }"
if errorlevel 2 goto :do_configure
if errorlevel 1 exit /b 1
goto :build

:do_configure
if not exist "%BUILD%\CMakeFiles\rules.ninja" goto :run_cmake
powershell -NoProfile -Command "$p = '%BUILD%\CMakeFiles\rules.ninja'; $utf8 = [System.Text.UTF8Encoding]::new($false, $true); try { [void]$utf8.GetString([System.IO.File]::ReadAllBytes($p)) } catch { Remove-Item -Force $p, '%BUILD%\.ninja_deps' -ErrorAction SilentlyContinue; Write-Host 'Regenerating rules.ninja under UTF-8 (65001)...' }"
if errorlevel 1 exit /b 1

:run_cmake
pushd "%ROOT%"
cmake --preset windows-release
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" exit /b %RC%

rem Purge any first-party .obj whose .ninja_deps record has #deps 0 (e.g. from an
rem earlier IDE/CP936/cached build) so header edits never leave stale objects behind.
if not exist "%BUILD%\.ninja_deps" goto :build
if not exist "%BUILD%\CMakeCache.txt" goto :build
powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; $build = '%BUILD%'; $line = Select-String -Path (Join-Path $build 'CMakeCache.txt') -Pattern '^CMAKE_MAKE_PROGRAM:FILEPATH=(.+)$' | Select-Object -First 1; if (-not $line) { exit 0 }; $ninja = $line.Matches[0].Groups[1].Value.Trim(); if (-not (Test-Path $ninja)) { exit 0 }; $depsOut = & $ninja -C $build -t deps; if ($LASTEXITCODE -ne 0) { throw 'ninja -t deps failed' }; $stale = @(); foreach ($row in $depsOut) { if ($row -match '^((?:CMakeFiles|src)/.+\.(?:c|cc|cpp|cxx|cu)\.obj):\s+#deps 0,') { $obj = Join-Path $build $Matches[1]; if (Test-Path $obj) { $stale += $obj } } }; if ($stale.Count -gt 0) { Write-Host ('Purging ' + $stale.Count + ' zero-dep object file(s) to restore header dependency tracking...'); Remove-Item -Force -LiteralPath $stale }"
if errorlevel 1 exit /b 1

:build
if "%DO_TEST%"=="1" goto :build_with_tests
cmake --build "%BUILD%" --target GeosunSplat
if errorlevel 1 exit /b 1
goto :smoke

:build_with_tests
cmake --build "%BUILD%" --target GeosunSplat geosunsplat_tests
if errorlevel 1 exit /b 1

:smoke
"%BUILD%\GeosunSplat.exe" --version
if errorlevel 1 (
    echo Smoke test failed: GeosunSplat.exe --version returned errorlevel %ERRORLEVEL%.
    exit /b 1
)

"%BUILD%\GeosunSplat.exe" --headless --help >nul
if errorlevel 1 (
    echo Smoke test failed: GeosunSplat.exe --headless --help returned errorlevel %ERRORLEVEL%.
    exit /b 1
)

if not "%DO_TEST%"=="1" goto :done
ctest --test-dir "%BUILD%" --output-on-failure
if errorlevel 1 exit /b 1

:done
echo.
echo Built %BUILD%\GeosunSplat.exe
if "%DO_TEST%"=="1" echo Passed ctest in %BUILD%
