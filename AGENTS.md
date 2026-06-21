# AGENTS.md

WebGPU-accelerated Minecraft-style voxel engine. TypeScript + WebGPU + Vite +
WGSL. 16³ cubic chunks, infinite vertical depth, GPU-accelerated terrain gen +
greedy meshing + GPU-built indirect draw. Replaces prior Vulkan impl
(`/mnt/c/stuff/mcgpu/`) — that impl's GLSL shaders and Rust CPU scaffolding are
the code source for the port.

## Repo layout

```
/home/neil/minecraft/
  AGENTS.md                     # this file (repo root, global)
  Bare Bones 1.21.11/            # resource pack (texture source)
  CubicChunks/                   # CODE source: IColumn/IHeightMap/Cube patterns
  distant-horizons/              # CONCEPT source: detailLevel naming
  tectonic/                      # CONCEPT source: multi-source terrain shaping
  mcgpu/                         # active WebGPU impl (port target)
    src/                         TS host + struct mirrors
    shaders/                     WGSL (port from /mnt/c/stuff/mcgpu/shaders/*.glsl)
    tools/                       gen_atlas.py + python linear algebra scripts
    tests/                       vitest unit tests (no GPU needed)
```

The old Vulkan impl at `/mnt/c/stuff/mcgpu/` is reference-only. Read its
`shaders/*.glsl` and `src/*.rs` for port, do not edit it.

The three mod repos are concept sources (graphify graphs built in each). Their
Java code is MC-coupled and does not port directly; only their proven
structural patterns do:
* **CubicChunks**: 16³ `Cube`, `IColumn` (per-XZ vertical cube stack +
  `IHeightMap` storing top-non-transparent-Y per column). Borrowed in
  `mcgpu/src/column.ts`.
* **distant-horizons**: `EDhApiDetailLevel` enum (BLOCK=0, each level doubles
  chunk footprint). "tier" in old impl → renamed `detailLevel` here.
* **tectonic**: terrain shaping = multi-source noise tilted by height-limit
  modifiers. Borrowed in `mcgpu/shaders/gen.wgsl` (3→6 noise sources).

## Working modes — ALWAYS ACTIVE

* `/caveman full` — terse compressed prose in agent responses. Articles,
  filler, hedging dropped. Technical substance preserved. Code/commits/security
  warnings stay normal English.
* `/ponytail full` — lazy-senior discipline. Before any code, climb the ladder:
  need to exist at all (YAGNI)? stdlib? native? already-installed dep? one
  line? minimum-that-works last. No unrequested abstractions. Mark deliberate
  shortcuts with `// ponytail: <what + ceiling + upgrade path>`.
* `graphify` — `graphify query`/`path`/`explain` before grepping raw files in
  the mod repos (each has `graphify-out/graph.json` built). Cheaper + more
  accurate than raw grep on multi-kLOC Java repos.

If any mode is missing, invoke it before doing work.

## Tests — ALWAYS WRITE, ALWAYS FIRST

Write tests BEFORE implementation (TDD). For any new pure function, bug fix,
or behavior change: write the failing test first, see it fail, then
implement until it passes. Tests are a regular part of work, not a separate
phase. Every new module gets a `tests/<module>.test.ts` covering at minimum:

* **Struct layout byte sizes** (StructInfo 64B, ChunkVertex 20B, etc.) — these
  MUST match the WGSL `struct` declarations byte-for-byte or the GPU reads
  garbage. The test is the cross-language contract.
* **Pure function correctness** — every pure function (voxelIndex, slot math,
  LRU eviction, neighbor linking, bit-pack helpers) gets direct assertions.
* **Regression tests for bugs found** — file-scoped `bug_hunt_<n>` module
  describing the bug; test must fail on the buggy code, pass after fix.

Run: `npm test` (vitest, no GPU). Tests must not require a real WebGPU device —
mock the adapter/device where needed, test the CPU-side pure logic. GPU-shader
correctness verified separately via the screenshot-hash strategy below.

Never weaken a test to make it pass. If a test reveals a bug, fix the bug.

## Linear algebra — ALWAYS USE PYTHON

NEVER reason out linear algebra by hand. Whenever the implementation needs
verified matrix/vector math (atlas UV generation, projection matrices, noise
reference outputs, bit-pack mask generation, FACE_CORNERS/AO_OFFSETS tables),
write a Python script in `mcgpu/tools/` that uses `numpy` to compute the
values, then:
1. Print/reference them in the script ( runnable: `python3 tools/<name>.py` ).
2. Hardcode the verified output in the TS source as a typed array.
3. Add a vitest test that re-derives the value via a simpler formula and
   asserts the hardcoded constant matches (catches transcription typos).

This applies to:
* Projection/view matrix construction (camera.rs port)
* Voxel index bit-packing (CubicChunks AddressTools borrow)
* Vertex struct field bit-pack masks (uv/face/ao/blockId packing)
* Noise function reference outputs (Perlin/simplex/fbm at known seeds)
* Atlas UV math (tile index → atlas UV transform)
* FACE_CORNERS (24 vec3) + AO_OFFSETS (72 vec3) lookup tables

```bash
# Example workflow for a new table
python3 tools/verify_face_geometry.py > /tmp/expected.json
# paste /tmp/expected.json as typed const in src/world.ts
# tests/world.test.ts re-derives and compares against the const
```

## Conventions

* TypeScript strict mode, `target: ESNext`, `lib: ["ESNext", "DOM"]`.
* WebGPU types from `@webgpu/types`.
* Vite dev server (`npm run dev`) on WSL; Chrome on Windows at
  `localhost:5173` (DX12 backend native, RTX 3060).
* Tests via vitest (`npm test`) — no GPU device dependency.
* WGSL shaders are runtime-compiled by wgpu (no prebuild step — the user's
  stated reason for switching off Vulkan for token-efficient debugging).
* `import x from './foo.wgsl?raw'` to load WGSL as text in ts (Vite raw import
  plugin).
* Structs in `world.ts` use explicit `@align(N)` annotations matching WGSL
  `struct` declarations.
* Document mod borrowings inline: `// CC: IColumn borrow`,
  `// tectonic: terrain shaping`, `// DH: detailLevel naming`.
* Don't commit unless user explicitly asks.

## Debug loop (the user's stated concern)

WSL Vite + Chrome on Windows gives:
* Hot-reload WGSL edits in <1s (no SPIR-V prebuild, no cargo rebuild).
* DevTools Console for `console.log` anywhere in TS host code.
* WebGPU Inspector panel visualize buffers/textures live.
* WGSL compile errors land in DevTools with file:line.

Per-feature GPU correctness: encode+submit single-frame screenshot via
`copyTextureToBuffer` + `mapAsync`, hash it, compare against an expected
hash. Turns "does the cave shader look right" into a one-line assertion.

## Commit message style

Conventional: `feat(gen): add worm-tunnel cavern carving`, `fix(mesh): AO
field allele bit 23`, `test(world): struct byte sizes match WGSL layout`.
Subject ≤50 chars. Body explains "why" when non-obvious.
