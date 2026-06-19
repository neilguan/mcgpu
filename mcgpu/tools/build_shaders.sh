#!/usr/bin/env bash
# Compiles all GLSL shaders in shaders/ to SPIR-V (.spv) in shaders/spirv/.
# Uses glslangValidator: system one on Windows (from Vulkan SDK),
# or the vendored Linux binary in tools/bin on WSL/Linux.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHADER_DIR="$ROOT/shaders"
OUT_DIR="$SHADER_DIR/spirv"

mkdir -p "$OUT_DIR"

# Detect OS and pick the right glslangValidator.
GLSLANG=""
if command -v glslangValidator &>/dev/null; then
    GLSLANG="glslangValidator"   # system (Windows Vulkan SDK, or Linux package)
elif [ -x "$ROOT/tools/bin/glslangValidator" ]; then
    GLSLANG="$ROOT/tools/bin/glslangValidator"  # vendored Linux binary
else
    echo "ERROR: glslangValidator not found."
    echo "  Windows: install LunarG Vulkan SDK and add %VULKAN_SDK%/Bin to PATH"
    echo "  Linux/WSL: download to tools/bin/ (see tools/bin/README)"
    exit 1
fi

echo "Using glslangValidator: $GLSLANG"
echo "Building shaders..."

shopt -s nullglob
for src in "$SHADER_DIR"/*.vert.glsl "$SHADER_DIR"/*.frag.glsl "$SHADER_DIR"/*.comp.glsl; do
    base="$(basename "$src")"
    out="$OUT_DIR/${base%.*}.spv"
    echo "  + $base -> spirv/$(basename "$out")"
    "$GLSLANG" -V --target-env vulkan1.3 -I"$SHADER_DIR" "$src" -o "$out"
done

echo "Done."
