# mcgpu

GPU-accelerated Minecraft-style voxel engine. WebGPU + TypeScript + Vite + WGSL.
 16³ cubic chunks, infinite vertical depth, GPU-built indirect draw.

The **differentiator vs other voxel engines**: terrain *generation* itself runs
on the GPU. Per frame:

```
gen.wgsl      writes voxel ids into voxelArena SSBO            (1 dispatch / chunk)
mesh.wgsl     greedy-meshes voxels into vertexSSBO + AO         (1 dispatch / chunk)
finalize.wgsl builds DrawCmd array into drawBuf                (1 dispatch / frame)
render pass   renderPass.drawIndirect(drawBuf, 0)              (zero CPU readback)
```

CPU never touches voxel data. No CPU meshing, no CPU job inflation.

## Go-crazy features in gen.wgsl

| Bit | Flag | Effect |
|-----|------|--------|
| 0   | `GEN_FLAG_USE_SIMPLEX`    | Use simplex3d + domain-warp instead of plain Perlin |
| 1   | `GEN_FLAG_TEMPHUMID_BIO`  | GPU biome dispatch via temperature + humidity noise (tectonic borrow) |
| 2   | `GEN_FLAG_WORM_CAVES`     | GPU worm-tunnel cave carving (8 seed walks + 3D simplex) |
| --  | (always on)               | Detail-level octave reduction (DH detailLevel borrow) |

Toggle at runtime: `engine.ts:GEN_FLAGS_DEFAULT` bitmask. Visual A/B by clearing
a bit.

## Borrowed structural patterns

Per `/home/neil/minecraft/AGENTS.md`:

* CubicChunks: `IColumn` + `IHeightMap` -> `src/column.ts`. Per-(cx,cz) column
  tracks vertical cube stack + 256-entry heightmap (top-most non-air Y).
* distant-horizons: `EDhApiDetailLevel` enum -> chunk `detailLevel` field (was
  `tier` in old impl). Each level N covers `(1<<N)³` world blocks; gen octaves
  drop with `(BASE - N, floor 2/2/1)`.
* tectonic: multi-source terrain shaping. gen.wgsl samples 6 noise sources
  (contin/elev/mount/temp/humid/worm) and blends them.

## Reference source

The old Vulkan impl at `/mnt/c/stuff/mcgpu/` is the port source. Its GLSL
shaders (`shaders/*.glsl`) and Rust scaffolding (`src/*.rs`) were ported to
WGSL+TS verbatim where possible.

## Run

```bash
npm install
python3 tools/gen_atlas.py        # regenerate assets/atlas.png + src/blocks.json
npm run dev                        # Vite dev server on :5173 (WSL)
# open http://localhost:5173 in Chrome/Edge on Windows (DX12 backend, RTX 3060)
```

Shader edits hot-reload in <1s (no SPIR-V prebuild, no cargo rebuild). WGSL
compile errors land in DevTools with `file:line`.

## Controls

| Key | Action |
|-----|--------|
| WASD | Move |
| Space / Shift | Up / Down |
| Ctrl (hold) | Sprint (3× fly speed) |
| Mouse | Look (after clicking canvas to lock pointer) |
| F | Toggle pointer lock |
| Esc | Unlock mouse |

## Test

```bash
npm test                           # vitest, no GPU device needed
```

Tests cover struct byte sizes (cross-language contract vs WGSL),
pure-function correctness (voxelIndex, pack helpers, LRU eviction, neighbor
linking, bit-cast for i32 reads), WGSL source invariants (atomic-on-struct-field
bug-hunt regression guard), and Python-verified matrix math (camera.ts cross-
checked against `tools/verify_camera_math.py` numpy reference values).

## Linear algebra (per AGENTS.md mandate)

Never reason out LA by hand. Reference values generated via Python numpy and
hardcoded into TS source:

* `tools/verify_camera_math.py` -> references in `tests/camera.test.ts`
* `tools/verify_face_geometry.py` -> FACE_CORNERS + AO_OFFSETS in `src/world.ts`
  (re-derived + asserted against in `tests/world.test.ts`)

## Status

* P0 bootstrap       -- done
* P1 asset pipeline  -- done (32x32 atlas.png + 63 block ids)
* P2 WGSL shader port -- done (common/noise/biome/gen/mesh/finalize/vert/frag)
* P3 GPU host + chunk manager + column borrow -- done
* P4 go-crazy chunk-gen -- done (simplex+domain-warp, temp/humid biome, worm
  caves, detail-level octave reduction, GPU-built indirect draw)
* P5 deferred         -- break/place, day/night, water, sky pass, Hi-Z culling
