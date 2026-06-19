@echo off
REM Build script for mcgpu on Windows (native NVIDIA Vulkan).
REM Prerequisites (one-time; see README.md):
REM   - Visual Studio 2022 Build Tools (C++ workload)
REM   - Rust toolchain (rustup, MSVC ABI)
REM   - LunarG Vulkan SDK (optional; SPIR-V is prebuilt)

setlocal enabledelayedexpansion

set ROOT=%~dp0
pushd "%ROOT%"

echo === Building shaders ===
REM Check if SPIR-V files already exist (prebuilt from the repo).
if exist "shaders\spirv\gen.comp.spv" (
    echo   SPIR-V files found; skipping shader compilation.
    echo   To rebuild after editing GLSL, run: bash tools/build_shaders.sh
) else (
    REM Try using bash + glslangValidator to compile.
    where /q bash
    if errorlevel 1 (
        echo ERROR: bash not found. Install Git for Windows or WSL.
        echo   Or manually run: tools\bin\glslangValidator -V --target-env vulkan1.3 -Ishaders shaders\*.glsl
        popd
        exit /b 1
    )
    bash tools/build_shaders.sh
    if errorlevel 1 (
        echo ERROR: shader build failed
        popd
        exit /b 1
    )
)

echo === Building atlas + block table ===
where /q python
if errorlevel 1 (
    if exist "assets\atlas.png" (
        echo   atlas.png found; skipping generation.
    ) else (
        echo ERROR: python not found and atlas.png missing.
        echo   Install Python or copy assets/atlas.png from the WSL build.
        popd
        exit /b 1
    )
) else (
    if exist "assets\atlas.png" (
        echo   atlas.png found; skipping generation.
    ) else (
        python tools/gen_atlas.py
        if errorlevel 1 (
            echo ERROR: atlas generation failed
            popd
            exit /b 1
        )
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
