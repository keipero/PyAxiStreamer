# C++ 計算核をビルドし、streamer_drift_diffusion/_native/streamer_native.dll を作る。
#   powershell -ExecutionPolicy Bypass -File cpp/build.ps1
$ErrorActionPreference = "Stop"
$source = $PSScriptRoot
$build = Join-Path $source "build"
cmake -S $source -B $build -G "Visual Studio 17 2022" -A x64
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $build --config Release --parallel
exit $LASTEXITCODE
