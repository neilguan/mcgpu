@echo off
REM Build script for mcgpu on Windows (native NVIDIA Vulkan).
REM Prerequisites (one-time; see README.md):
REM   - Visual Studio 2022 Build Tools (C++ workload)
REM   - Rust toolchain (rustup, MSVC ABI)
REM   - LunarG Vulkan SDK (optional; SPIR-V is prebuilt)

setlocal enabledelayedexpansion

set ROOT=%~dp0
pushd "%ROOT%"

echo === Building shaders (Windows-side glslangValidator from Vulkan SDK) ===
where /q glslangValidator
if errorlevel 1 (
    echo   glslangValidator not on PATH; assuming SPIR-V is up to date.
    echo   If you want to rebuild shaders, install the Vulkan SDK ^& add %%VULKAN_SDK%%\Bin to PATH,
    echo   then run:  bash tools\build_shaders.sh
) else (
    bash tools\build_shaders.sh
    if errorlevel 1 (
        echo ERROR: shader build failed
        popd
        exit /b 1
    )
)

echo === Building atlas + block table (uses Python) ===
where /q python
if errorlevel 1 (
    echo   Python not found; using committed assets/atlas.png + src/block_table.rs
) else (
    python tools\gen_atlas.py
    if errorlevel 1 (
        echo ERROR: atlas generation failed
        popd
        exit /b 1
    )
)

echo === Cargo build (release) ===
cargo build --release
if errorlevel 1 (
    echo ERROR: cargo build failed
    popd
    exit /b 1
)

echo.
echo === Build OK ===
echo Run with:  target\release\mcgpu.exe
echo Controls: WASD + mouse look (F to toggle mouse lock, Esc to unlock/exit)
echo.
popd
endlocal
