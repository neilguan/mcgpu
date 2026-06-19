#!/usr/bin/env bash
# Compiles all GLSL shaders in shaders/ to SPIR-V (.spv) in shaders/spirv/.
# Uses the vendored glslangValidator binary (no system install required).
# Output .spv files are loaded in-engine via include_bytes!("../shaders/spirv/X.spv").

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHADER_DIR="$ROOT/shaders"
OUT_DIR="$SHADER_DIR/spirv"
GLSLANG="$ROOT/tools/bin/glslangValidator"

mkdir -p "$OUT_DIR"

if [ ! -x "$GLSLANG" ]; then
    echo "ERROR: glslangValidator not found at $GLSLANG"
    exit 1
fi

echo "Building shaders..."
shopt -s nullglob
for src in "$SHADER_DIR"/*.vert.glsl "$SHADER_DIR"/*.frag.glsl "$SHADER_DIR"/*.comp.glsl; do
    base="$(basename "$src")"
    out="$OUT_DIR/${base%.*}.spv"  # strips ".glsl" leaving "<name>.vert.spv" etc.
    echo "  + $base -> spirv/$(basename "$out")"
    "$GLSLANG" -V --target-env vulkan1.3 -I"$SHADER_DIR" "$src" -o "$out"
done

echo "Done."
