@echo off
rem Build the native C++ MxHarmonia core on Windows with MSVC (x64).
rem Requires Visual Studio 2022 BuildTools / "x64 Native Tools Command Prompt".
setlocal
set ROOT=%~dp0..
set SRC=%ROOT%\src\mxharmonia\csrc\harmonia_core.cpp
set OUTDIR=%ROOT%\src\mxharmonia\_native
if not exist "%OUTDIR%" mkdir "%OUTDIR%"
cd /d "%OUTDIR%"
cl /nologo /O2 /arch:AVX2 /openmp /LD /std:c++17 /EHsc "%SRC%" /Fe:harmonia_core.dll
if errorlevel 1 exit /b 1
echo Built %OUTDIR%\harmonia_core.dll
