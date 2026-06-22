// src/world.ts
// Engine-side mirrors of GPU chunk types. Sizes must match the struct
// declarations in shaders/common.wgsl exactly.
//
// Ported from /mnt/c/stuff/mcgpu/src/world.rs. WGSL has no native struct-size
// concept in TS, so the byte sizes are asserted in tests/world.test.ts as the
// cross-language contract.

// ---- Constants (mirror common.wgsl) ----

export const CHUNK_DIM = 16;
export const CHUNK_VOL = CHUNK_DIM * CHUNK_DIM * CHUNK_DIM;  // 4096

// ponytail: WebGPU maxBufferSize cap on this adapter = 2GiB (=2147483648).
//   MAX_ACTIVE_CHUNKS (vertex SSBO) = 10922 * 16384 verts * 12B = 2,147,483,648 ≈ 2GiB
// bug_hunt_55: ChunkVertex 20→12B (pos u8). Cap 6553→10922. r=11 ry=8 =
// 23·17·23 = 8993 ≤ 10922.
export const MAX_CHUNKS = 16384;
export const MAX_ACTIVE_CHUNKS = 10922;
export const MAX_VERTS_PER_CHUNK = 16384;
export const MAX_VERTS = MAX_ACTIVE_CHUNKS * MAX_VERTS_PER_CHUNK;

// bug_hunt_67: LOD0 cube geometry. Exported from world.ts instead of
// engine.ts to avoid gpu.ts→engine.ts circular dependency (gpu.ts must
// allocate the LOD0 cube meshed SSBO whose size derives from these).
// engine.ts still re-exports these for its own callers; SSBO mirrors layout
// (17·7·17 = 2023 slots) pinned by tests/world.test.ts.
export const RENDER_RADIUS = 8;
export const RENDER_RADIUS_Y = 3;
export const LOD0_CUBE_SLOTS = (2 * RENDER_RADIUS + 1) * (2 * RENDER_RADIUS_Y + 1) * (2 * RENDER_RADIUS + 1);

// Chunk state machine (must match common.wgsl CS_*)
export const CS_EMPTY           = 0;
export const CS_GENERATING      = 1;
export const CS_GENERATED       = 2;
export const CS_MESHING         = 3;
export const CS_MESHED          = 4;
export const CS_DIRTY           = 5;
export const CS_PENDING_NEIGHBOR = 6;
export const NEIGHBOR_NONE = 0xFFFFFFFF;  // u32::MAX

// Biome ids (must match common.wgsl BIOME_*)
export const BIOME_PLAINS    = 0;
export const BIOME_FOREST    = 1;
export const BIOME_DESERT    = 2;
export const BIOME_MOUNTAINS = 3;
export const BIOME_OCEAN     = 4;
// bug_hunt_22: expanded palette (savanna/taiga/snowy/beach/swamp) for
// "good world generation" ask. Must mirror shaders/common.wgsl exactly.
export const BIOME_SAVANNA   = 5;
export const BIOME_TAIGA     = 6;
export const BIOME_SNOWY     = 7;
export const BIOME_BEACH     = 8;
export const BIOME_SWAMP     = 9;
export const BIOME_COUNT     = 10;

// CC: IHeightMap borrow — per-chunk per-column topmost-non-transparent-Y.
// Indexed by slot * 256 + (lz * 16 + lx). Stored value = worldY + 1024 (u32
// non-negative encoding). HEIGHTMAP_SENTINEL = no solid in column at all.
// bug_hunt_23: spawn resolution reads this SSBO (1KB/chunk) instead of
// cpuVoxels mirror (16KB/chunk).
export const COLUMN_HEIGHTMAP_PER_CHUNK = 256;  // 16*16 = (lx,lz) pairs
export const COLUMN_HEIGHTMAP_BYTES = COLUMN_HEIGHTMAP_PER_CHUNK * 4;
export const HEIGHTMAP_SENTINEL = 0xFFFFFFFF;
export const HEIGHTMAP_Y_OFFSET = 1024;

// Block ids (must match common.wgsl BLOCK_* and src/blocks.json)
export const BLOCK_AIR     = 0;
export const BLOCK_STONE   = 1;
export const BLOCK_DIRT    = 2;
export const BLOCK_GRASS   = 3;
export const BLOCK_SAND    = 5;
export const BLOCK_PLANKS  = 12;
export const BLOCK_GLASS   = 27;

// Hotbar: block ids accessible by number key 1..N (main.ts binds).
export const HOTBAR: ReadonlyArray<number> = [
    BLOCK_GRASS, BLOCK_STONE, BLOCK_DIRT, BLOCK_SAND, BLOCK_PLANKS,
];

// gen_flags bits (FrameUbo.genFlags) — controls go-crazy feature toggles.
export const GEN_FLAG_USE_SIMPLEX    = 1;   // bit 0
export const GEN_FLAG_TEMPHUMID_BIO  = 2;   // bit 1
export const GEN_FLAG_WORM_CAVES     = 4;   // bit 2

// ---- Struct mirrors (typed arrays) ----
// WebGPU buffer layout: structs use 4-byte aligned scalar layout per WGSL.
// We mirror with Uint32Array views over an ArrayBuffer.

// ChunkInfo: 64 bytes = 16 u32 fields.
// Field layout matches shaders/common.wgsl struct ChunkInfo byte-for-byte.
export const CHUNK_INFO_U32 = 16;
export const CHUNK_INFO_BYTES = CHUNK_INFO_U32 * 4;
export function chunkInfoView(buffer: ArrayBuffer, byteOffset = 0): Uint32Array {
    return new Uint32Array(buffer, byteOffset, CHUNK_INFO_U32);
}
export interface ChunkInfoFields {
    state: number;
    slot: number;
    coordX: number; coordY: number; coordZ: number;
    detailLevel: number;
    vertexOffset: number;
    vertexCount: number;
    drawLayer: number;
    neighbors_posX: number;
    neighbors_negX: number;
    neighbors_posY: number;
    neighbors_negY: number;
    neighbors_posZ: number;
    neighbors_negZ: number;
    biomeId: number;
    _pad0: number;
}
// Field offsets (in u32s) within a ChunkInfo struct. Index into the Uint32Array view.
export const CI_OFFSET = {
    state: 0,
    slot: 1,
    coordX: 2, coordY: 3, coordZ: 4,
    detailLevel: 5,
    vertexOffset: 6,
    vertexCount: 7,
    drawLayer: 8,
    neighbors_posX: 9,
    neighbors_negX: 10,
    neighbors_posY: 11,
    neighbors_negY: 12,
    neighbors_posZ: 13,
    neighbors_negZ: 14,
    biomeId: 15,
    // _pad0 at index 16 -- wait, that puts us at u32 index 16 in a 16-u32 struct.
    // The wgsl struct has _pad0 as the 17th field but the struct is 16 u32s = 64B.
    // Re-checking shaders/common.wgsl ChunkInfo: it has 16 named fields + _pad0.
    // That's 17 u32s = 68B. Bug! Fix below by removing _pad0 from the TS struct
    // (WGSL adds implicit padding to reach struct alignment if needed; the
    // ChunkInfo struct aligns naturally to 16 bytes already with 16 u32s = 64B
    // so the WGSL _pad0 in the declaration is a no-op.)
    // ponytail: removing _pad0 from wgsl ChunkInfo is the simplest fix; the
    // struct is already 64B without it.
};
// Re-read: 16 named u32 fields in WGSL struct without _pad0 = 64 bytes aligned to 16.
// Tests assert CHUNK_INFO_BYTES == 64. _pad0 in wgsl would push it to 68, breaking
// the test. Remove _pad0 from shaders/common.wgsl ChunkInfo declaration.

// ChunkVertex: 12 bytes = 3 u32 fields.
// bug_hunt_55: x/y/z packed as u8 chunk-local (was 3×i32=12B). World base
// lives in ChunkInfo.coordX/Y/Z; vert adds back after unpacking.
export const CHUNK_VERTEX_U32 = 3;
export const CHUNK_VERTEX_BYTES = CHUNK_VERTEX_U32 * 4;
export interface ChunkVertexFields {
    packed_pos: number;       // bug_hunt_55: x:8 | y:8 | z:8 | pad:8 (chunk-local 0..15)
    packed_uv_face: number;  // bug_hunt_50: u16 UV u + u16 UV v
    light: number;           // bug_hunt_53: sky:4 | face:3 | blockId:8
}
export const CV_OFFSET = { packed_pos: 0, packed_uv_face: 1, light: 2 };

// DrawCmd: 16 bytes = 4 u32 fields (matches WGPUBufferUsage.INDIRECT drawIndirect layout).
export const DRAW_CMD_U32 = 4;
export const DRAW_CMD_BYTES = DRAW_CMD_U32 * 4;
export const DC_OFFSET = { vertexCount: 0, instanceCount: 1, firstVertex: 2, firstInstance: 3 };

// FrameUbo: matches shaders/common.wgsl struct FrameUbo.
// Layout: 2 mat4x4 (128B) + 4 vec4 (64B) + 2 vec2 (16B) + 2 vec2 (16B) + 4 u32 (16B) + 4 u32 pad (16B) = 256B
// NOTE: WGSL uniform layout requires 16-byte alignment for vec4 and mat4x4;
// the struct as declared in common.wgsl is:
//   mat4x4 viewProj (64B)
//   mat4x4 invViewProj (64B)
//   vec4 camPos (16B)
//   vec4 sunDir (16B)
//   vec4 fogColor_frame (16B)
//   vec2 nearFar (8B)
//   vec2 viewport (8B)
//   u32 frameCounter (4B)
//   i32 playerChunkX, playerChunkY, playerChunkZ (12B)
//   u32 genFlags, _pad0, _pad1, _pad2 (16B)
// Total: 64+64+16+16+16+8+8+4+12+16 = 224B  -> need to round up to 16B alignment = 224B
// (already 16-aligned since 224 = 14*16). Final size = 224 bytes.
export const FRAME_UBO_BYTES = 224;
// u32 offsets within the FrameUbo, taking vec4s as 4 u32s.
export const FU_OFFSET = {
    viewProj:       0,   // 4x4 = 16 u32
    invViewProj:    16,  // 4x4 = 16 u32
    camPos:         32,  // vec4 = 4 u32
    sunDir:         36,
    fogColor_frame: 40,
    nearFar:        44,  // vec2 = 2 u32
    viewport:       46,
    frameCounter:   48,
    playerChunkX:   49,
    playerChunkY:   50,
    playerChunkZ:   51,
    genFlags:       52,
    // Block outline: integer world coords of the targeted voxel. NaN triples
    // signal "no current selection" — outline shader clips verts offscreen.
    // Reuses 3 of the 4 UBO trailing pad slots; FRAME_UBO_BYTES stays 224.
    selX:           53,
    selY:           54,
    selZ:           55,
};
export const FRAME_UBO_U32 = 56;  // 224 / 4

// BlockInfoSsbo: 32 bytes = 8 u32 fields.
export const BLOCK_INFO_U32 = 8;
export const BLOCK_INFO_BYTES = BLOCK_INFO_U32 * 4;
export interface BlockInfoFields {
    top: number;
    bottom: number;
    side: number;
    flags: number;
    emissive: number;
    tint_top: number;
    tint_side: number;
    tint_bottom: number;
}
export const BI_OFFSET = {
    top: 0, bottom: 1, side: 2, flags: 3,
    emissive: 4, tint_top: 5, tint_side: 6, tint_bottom: 7,
};

// EditCmd: 32 bytes = 8 u32 fields.
export const EDIT_CMD_U32 = 8;
export const EDIT_CMD_BYTES = EDIT_CMD_U32 * 4;

// ---- Pure helper functions ----

// Linear voxel index inside a 16^3 chunk. CC: AddressTools.getLocalAddress borrow.
export function voxelIndex(x: number, y: number, z: number): number {
    return x + CHUNK_DIM * (y + CHUNK_DIM * z);
}

// Pack uv (2x u8), face (3 bits), ao (4 bits), blockId (8 bits) into a u32.
export function packUvFace(u: number, v: number, face: number, ao: number, blockId: number): number {
    return (
        (u & 0xFF)
      | ((v & 0xFF) << 8)
      | ((face & 0x7) << 16)
      | ((ao & 0xF) << 19)
      | ((blockId & 0xFF) << 24)
    );
}

// Unpack helpers for testing the pack format.
export function unpackU(packed: number): number { return packed & 0xFF; }
export function unpackV(packed: number): number { return (packed >> 8) & 0xFF; }
export function unpackFace(packed: number): number { return (packed >> 16) & 0x7; }
export function unpackAo(packed: number): number { return (packed >> 19) & 0xF; }
export function unpackBlockId(packed: number): number { return (packed >> 24) & 0xFF; }

// Phase 3 LOD: worldScale per detailLevel (DH: detailLevel naming).
// Each level N covers (1<<N)^3 world blocks per voxel. Level 0 = 1, level 1 = 2,
// level 2 = 4, etc. Shader mirrors this in gen.wgsl/mesh.wgsl/vert.wgsl.
export function worldScale(detailLevel: number): number {
    return 1 << detailLevel;
}

// LOD1 chunk size in world blocks along each axis.
export const LOD1_CHUNK_DIM_WORLD = CHUNK_DIM * worldScale(1);  // 32

// Floor-divide a world coord by CHUNK_DIM to get chunk coord.
// JS `%` is truncated toward zero (like C); chunk coords need floor semantics
// (bug-hunt fix3 was about this in old impl's raycast.comp).
export function worldToChunk(p: number): number {
    return Math.floor(p / CHUNK_DIM);
}

// Local voxel coord within a chunk from a world coord.
export function worldToLocal(p: number): number {
    return ((p % CHUNK_DIM) + CHUNK_DIM) % CHUNK_DIM;
}

// Auto-generated by tools/verify_face_geometry.py — see that file for derivation.
// bug_hunt_6: regenerated 2026-06-20. Old table had -1 on face-axis for
// negative faces (should be 0 = rendered in neighbor's space) + wrong winding
// (normals inward → back-face culled → only +X/+Z faces visible).
// 24 corner offsets (4 per face, CCW from outside), indexed by face*4 + corner.
export const FACE_CORNERS: ReadonlyArray<readonly [number, number, number]> = [
    [1,0,0], [1,1,0], [1,1,1], [1,0,1],  // +X
    [0,0,0], [0,0,1], [0,1,1], [0,1,0],  // -X
    [0,1,0], [0,1,1], [1,1,1], [1,1,0],  // +Y
    [0,0,0], [1,0,0], [1,0,1], [0,0,1],  // -Y
    [0,0,1], [1,0,1], [1,1,1], [0,1,1],  // +Z
    [0,0,0], [0,1,0], [1,1,0], [1,0,0],  // -Z
];

// 72 AO occluder offsets (3 per corner per face), indexed by (face*4 + corner)*3 + k
// where k=0 is s1, k=1 is s2, k=2 is the diagonal corner sample.
// Regenerated with corrected face corners.
export const AO_OFFSETS: ReadonlyArray<readonly [number, number, number]> = [
    [1,-1,-1], [1,-1,0], [1,0,-1],     // +X c0
    [1,0,-1], [1,1,-1], [1,1,0],       // +X c1
    [1,0,1], [1,1,0], [1,1,1],         // +X c2
    [1,-1,0], [1,-1,1], [1,0,1],       // +X c3
    [-1,-1,-1], [-1,-1,0], [-1,0,-1],  // -X c0
    [-1,-1,0], [-1,-1,1], [-1,0,1],    // -X c1
    [-1,0,1], [-1,1,0], [-1,1,1],      // -X c2
    [-1,0,-1], [-1,1,-1], [-1,1,0],    // -X c3
    [-1,1,-1], [-1,1,0], [0,1,-1],     // +Y c0
    [-1,1,0], [-1,1,1], [0,1,1],       // +Y c1
    [0,1,1], [1,1,0], [1,1,1],         // +Y c2
    [0,1,-1], [1,1,-1], [1,1,0],       // +Y c3
    [-1,-1,-1], [-1,-1,0], [0,-1,-1],  // -Y c0
    [0,-1,-1], [1,-1,-1], [1,-1,0],    // -Y c1
    [0,-1,1], [1,-1,0], [1,-1,1],      // -Y c2
    [-1,-1,0], [-1,-1,1], [0,-1,1],    // -Y c3
    [-1,-1,1], [-1,0,1], [0,-1,1],     // +Z c0
    [0,-1,1], [1,-1,1], [1,0,1],       // +Z c1
    [0,1,1], [1,0,1], [1,1,1],         // +Z c2
    [-1,0,1], [-1,1,1], [0,1,1],       // +Z c3
    [-1,-1,-1], [-1,0,-1], [0,-1,-1],  // -Z c0
    [-1,0,-1], [-1,1,-1], [0,1,-1],    // -Z c1
    [0,1,-1], [1,0,-1], [1,1,-1],      // -Z c2
    [0,-1,-1], [1,-1,-1], [1,0,-1],    // -Z c3
];

// FACE_DIRNormals: 6 face direction unit vectors.
export const FACE_DIR: ReadonlyArray<readonly [number, number, number]> = [
    [1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1],
];

// Per-face UV: 6 faces x 4 corners = 24 entries. Index by face*4 + corner.
// bug_hunt_7: was single 4-entry FACE_UV applied to all faces → textures
// mirrored on +X/+Y/-Z. Python LA computed per-face UV so each face's
// corner 0 maps to world-bottom-left from outside viewer's perspective.
// bug_hunt_8: V axis flipped on side faces (+X/-X/+Z/-Z). WebGPU
// copyExternalImageToTexture default places PNG top-row at texture row 0;
// atlas has V=0 at image top. World-top corner gets V=0 for upright textures.
export const FACE_UV: ReadonlyArray<readonly [number, number]> = [
    // +X
    [1,1], [1,0], [0,0], [0,1],
    // -X
    [0,1], [1,1], [1,0], [0,0],
    // +Y
    [1,0], [1,1], [0,1], [0,0],
    // -Y
    [0,0], [1,0], [1,1], [0,1],
    // +Z
    [0,1], [1,1], [1,0], [0,0],
    // -Z
    [1,1], [1,0], [0,0], [0,1],
];

// cornerAO: 0..3 brightness, 0=fully occluded, 3=fully clear.
// s1, s2 = the 2 edge-neighbor occluders; corner = the diagonal occluder.
export function cornerAO(s1: number, s2: number, corner: number, airBlockId = 0): number {
    const s1b = s1 !== airBlockId;
    const s2b = s2 !== airBlockId;
    const cb  = corner !== airBlockId;
    if (s1b && s2b) return 0;
    return 3 - (Number(s1b) + Number(s2b) + Number(cb));
}

// ---- DDA voxel raycast (Amanatides-Woo) ----
// Pure function. Steps through voxel grid from `origin` along `dir` (need not
// be normalized but should be unit-ish for `reach` to be in world units).
// `isSolid(x,y,z)` callback returns true if voxel at world coord is non-air.
// Returns { hit: {x,y,z}, prev: {x,y,z} } where `prev` is the air voxel just
// before the hit (use for placement). Returns null if no hit within reach.
export interface RayHit {
    hit:  { x: number; y: number; z: number };
    prev: { x: number; y: number; z: number };
}
export function ddaRaycast(
    origin: [number, number, number],
    dir:    [number, number, number],
    reach:  number,
    isSolid: (x: number, y: number, z: number) => boolean,
): RayHit | null {
    let x = Math.floor(origin[0]);
    let y = Math.floor(origin[1]);
    let z = Math.floor(origin[2]);
    const stepX = dir[0] > 0 ? 1 : -1;
    const stepY = dir[1] > 0 ? 1 : -1;
    const stepZ = dir[2] > 0 ? 1 : -1;
    // ponytail: guard /0; if dir component is 0, tDelta = Infinity (never steps that axis).
    const tDeltaX = dir[0] !== 0 ? Math.abs(1 / dir[0]) : Infinity;
    const tDeltaY = dir[1] !== 0 ? Math.abs(1 / dir[1]) : Infinity;
    const tDeltaZ = dir[2] !== 0 ? Math.abs(1 / dir[2]) : Infinity;
    // Distance to first boundary along each axis.
    const fracX = dir[0] > 0 ? (x + 1 - origin[0]) : (origin[0] - x);
    const fracY = dir[1] > 0 ? (y + 1 - origin[1]) : (origin[1] - y);
    const fracZ = dir[2] > 0 ? (z + 1 - origin[2]) : (origin[2] - z);
    let tMaxX = dir[0] !== 0 ? fracX * tDeltaX : Infinity;
    let tMaxY = dir[1] !== 0 ? fracY * tDeltaY : Infinity;
    let tMaxZ = dir[2] !== 0 ? fracZ * tDeltaZ : Infinity;
    let prevX = x, prevY = y, prevZ = z;
    let t = 0;
    // ponytail: hard cap on iterations to avoid infinite loop on edge cases.
    const MAX_STEPS = 256;
    for (let i = 0; i < MAX_STEPS && t <= reach; i++) {
        if (isSolid(x, y, z)) {
            return {
                hit:  { x, y, z },
                prev: { x: prevX, y: prevY, z: prevZ },
            };
        }
        prevX = x; prevY = y; prevZ = z;
        if (tMaxX < tMaxY && tMaxX < tMaxZ) {
            x += stepX; t = tMaxX; tMaxX += tDeltaX;
        } else if (tMaxY < tMaxZ) {
            y += stepY; t = tMaxY; tMaxY += tDeltaY;
        } else {
            z += stepZ; t = tMaxZ; tMaxZ += tDeltaZ;
        }
    }
    return null;
}
