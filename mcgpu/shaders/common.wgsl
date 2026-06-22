// shaders/common.wgsl
// Shared declarations used by all shaders. Concatenated before parent shader
// by gpu.ts:buildShader(). Ported from /mnt/c/stuff/mcgpu/shaders/common.glsl.
//
// WGSL has no #include. gpu.ts prepends this preamble to each shader that
// needs it.

// ---- Engine-wide constants ----

const ATLAS_DIM_TILES : u32 = 32u;     // 32x32 grid of 16x16 tiles in atlas.
const TILE_PX        : u32 = 16u;

const CHUNK_DIM      : u32 = 16u;
const CHUNK_VOL      : u32 = CHUNK_DIM * CHUNK_DIM * CHUNK_DIM;  // 4096

const MAX_CHUNKS          : u32 = 16384u; // arena slot pool (voxelArena 256MB + heightmaps 16MB)
const MAX_ACTIVE_CHUNKS   : u32 = 6553u;  // vertex SSBO budget (caps full r=9 dy=17 = 6137; adapter 2GiB cap)
const MAX_VERTS_PER_CHUNK  : u32 = 16384u;  // bug_hunt_4: was 4096, overflowed silently
const MAX_VERTS           : u32 = MAX_ACTIVE_CHUNKS * MAX_VERTS_PER_CHUNK;

// Chunk state machine (CPU + GPU agree)
const CS_EMPTY            : u32 = 0u;
const CS_GENERATING        : u32 = 1u;
const CS_GENERATED         : u32 = 2u;
const CS_MESHING           : u32 = 3u;
const CS_MESHED            : u32 = 4u;
const CS_DIRTY             : u32 = 5u;
const CS_PENDING_NEIGHBOR  : u32 = 6u;

// Per-chunk biome ids
const BIOME_PLAINS    : u32 = 0u;
const BIOME_FOREST    : u32 = 1u;
const BIOME_DESERT    : u32 = 2u;
const BIOME_MOUNTAINS : u32 = 3u;
const BIOME_OCEAN     : u32 = 4u;
// bug_hunt_22: expanded palette for "good world generation" ask.
// Old: 5 biomes (plains/forest/desert/mountains/ocean). New: +4 biomes
// mapped via temp/humid value noise grid. CubicChunks' IHeightMap stores
// biome per-column; we use per-chunk biome (already wired, see biome.wgsl).
const BIOME_SAVANNA   : u32 = 5u;
const BIOME_TAIGA     : u32 = 6u;
const BIOME_SNOWY     : u32 = 7u;
const BIOME_BEACH     : u32 = 8u;
const BIOME_SWAMP     : u32 = 9u;
// bug_hunt_40: +2 biomes for surface variety. Jungle = wet hot (lush grass +
// mossy cobble subsurface). Mesa = dry hot (terracotta strata — distinct
// color band visible on cliff faces). Total: 12 biomes.
const BIOME_JUNGLE    : u32 = 10u;
const BIOME_MESA      : u32 = 11u;
const BIOME_COUNT     : u32 = 12u;

const BLOCK_AIR : u32 = 0u;

// gen_flags bit positions (FrameUbo.genFlags)
const GEN_FLAG_USE_SIMPLEX    : u32 = 1u;   // bit 0: 1=use simplex, 0=use perlin
const GEN_FLAG_TEMPHUMID_BIO : u32 = 2u;   // bit 1: 1=temperature/humidity biome sel
const GEN_FLAG_WORM_CAVES     : u32 = 4u;   // bit 2: 1=worm-tunnel cave carving

// ---- Bind group 0 (frame-global storage + atlas) ----

struct ChunkInfo {
    state:        u32,
    slot:         u32,
    coordX:       i32,
    coordY:       i32,
    coordZ:       i32,
    // DH: detailLevel naming (was `tier` in old impl). Each level N covers (1<<N)^3 world blocks.
    detailLevel:  u32,
    vertexOffset: u32,
    vertexCount:  u32,
    drawLayer:    u32,
    neighbors_posX: u32,
    neighbors_negX: u32,
    neighbors_posY: u32,
    neighbors_negY: u32,
    neighbors_posZ: u32,
    neighbors_negZ: u32,
    biomeId:      u32,
    // 16 u32 fields = 64B. WGSL all-u32 struct: 4-byte stride, 4-byte align.
    // No _pad0 needed; struct is naturally 4-byte aligned.
};

struct ChunkTable {
    chunks: array<ChunkInfo>,
};

// Voxel arena: 1 voxel per u32 (low 8 bits). Indexed by slot*CHUNK_VOL + idx.
// bug_hunt_10: was 4 voxels packed per u32 — writeVoxel's read-modify-write
// raced between invocations with lx=0..3 (same u32 word, different bytes).
// Last writer won → 3 of 4 X-columns erased per word → "1 in 4 blocks
// generates along X" symptom. 1-voxel-per-u32 means each write hits a unique
// address → no race. Costs 4x memory (2MB→8MB arena); trivial.
@group(0) @binding(0) var<storage, read_write> voxelArena: array<u32>;

// bug_hunt_67: LOD1 boundary geometry divergence (LOD1 chunk's coarser surface
// visible through LOD0 detailed air pockets at the LOD0/LOD1 boundary).
// Solution: fragment-shader discard on LOD1 frags whose world voxel falls in
// an LOD0 chunk that is MESHED/DIRTY/MESHING. Indexed: cube-rel pos
// (dx, dy, dz) ∈ [-RENDER_RADIUS, +RENDER_RADIUS] × [-RENDER_RADIUS_Y, +RENDER_RADIUS_Y] × [-RENDER_RADIUS, +RENDER_RADIUS]
// Stored as flat indexed u32 array: 17·7·17 = 2023 entries = ~8KB.
// Value: 1 = LOD0 chunk meshed here, 0 = no LOD0 / not meshed (LOD1 fills).
// ster playerChunk (LOD0 cube anchor) comes from FrameUbo.playerChunkX/Y/Z.
const LOD0_DIM_X : u32 = 17u;
const LOD0_DIM_Y : u32 = 7u;
const LOD0_DIM_Z : u32 = 17u;
const LOD0_RADIUS : i32 = 8;
const LOD0_RADIUS_Y : i32 = 3;

@group(0) @binding(10) var<storage, read> lod0CubeMeshed: array<u32>;

fn lod0CubeIndex(dx: i32, dy: i32, dz: i32) -> u32 {
    let cx = u32(dx + LOD0_RADIUS);
    let cy = u32(dy + LOD0_RADIUS_Y);
    let cz = u32(dz + LOD0_RADIUS);
    return cy * LOD0_DIM_X * LOD0_DIM_Z + cx * LOD0_DIM_Z + cz;
}

// Returns true iff the LOD0 chunk containing worldPos is meshed/active.
// Uses playerChunk (LOD0 cube anchor) from FrameUbo.
// ponytail: 1 u32 read per LOD1 frag. ~1 ns texture-like. Upgrade: prebake as
// 3D texture (depth24) + textureLoad; same cost.
fn lod0MeshedAt(worldWorldPos: vec3<f32>, anchorY: i32) -> bool {
    // LOD0 chunk coord = floor(worldPos / CHUNK_DIM).
    let lc = vec3<i32>(floor(worldWorldPos / f32(CHUNK_DIM)));
    let anchor = vec3<i32>(frame.playerChunkX, anchorY, frame.playerChunkZ);
    let d = lc - anchor;
    // Out-of-cube: LOD0 will never mesh here → return false (LOD1 must render).
    if (d.x < -LOD0_RADIUS || d.x > LOD0_RADIUS) { return false; }
    if (d.y < -LOD0_RADIUS_Y || d.y > LOD0_RADIUS_Y) { return false; }
    if (d.z < -LOD0_RADIUS || d.z > LOD0_RADIUS) { return false; }
    return lod0CubeMeshed[lod0CubeIndex(d.x, d.y, d.z)] != 0u;
}

@group(0) @binding(1) var<storage, read_write> chunkTable: ChunkTable;

// bug_hunt_53: read-only mirrors for FRAGMENT stage (writes go via binding 0/1
// in compute; frag only reads). Avoids WGSL sync-scope conflict with read_write.
@group(0) @binding(13) var<storage, read> voxelArenaRO: array<u32>;
@group(0) @binding(14) var<storage, read> chunkTableRO: ChunkTable;

struct ChunkVertex {
    packed_pos: u32,       // bug_hunt_55: x:8 | y:8 | z:8 | pad:8 (chunk-local 0..15)
    packed_uv_face: u32,  // bug_hunt_50: u16 UV u + u16 UV v
    light: u32,           // bug_hunt_53: sky:4 | face:3 | blockId:8 (ao moved to frag)
    // bug_hunt_54: owning chunk handle flows via DrawCmd.firstInstance + @builtin(instance_index), not stored per-vert.
};

@group(0) @binding(2) var<storage, read_write> vertexSSBO: array<ChunkVertex>;

// Read-only mirror of vertexSSBO for vertex shader stage. WGSL forbids binding
// read_write storage to VERTEX stage. Same backing GPUBuffer; engine binds
// gpu.vertexSSBO twice (binding 2 + binding 12) with appropriate access modes.
@group(0) @binding(12) var<storage, read> vertexSSBOView: array<ChunkVertex>;

struct DrawCmd {
    vertexCount:   u32,
    instanceCount: u32,
    firstVertex:   u32,
    firstInstance: u32,
};

struct IndirectDrawBuffer {
    // ponytail: WGSL spec requires atomic<u32> for atomicAdd. Struct never
    // value-copied, so atomic member is safe. Layout matches u32 (4B).
    drawCount: atomic<u32>,
    _pad0:     u32,
    _pad1:     u32,
    _pad2:     u32,
    cmds: array<DrawCmd>,
};

@group(0) @binding(3) var<storage, read_write> drawBuf: IndirectDrawBuffer;

// Per-frame job list (chunk handles) for gen/mesh/finalize passes.
struct ChunkJobsBuf {
    chunkHandles: array<u32>,
};

@group(0) @binding(6) var<storage, read> chunkJobs: ChunkJobsBuf;

// Atomic per-chunk vertex budget counter. ponytail: WGSL forbids atomicAdd on
// a non-atomic struct member, so vertexCount atomics live here (separate SSBO)
// rather than on ChunkInfo.vertexCount. ChunkInfo.vertexCount is mirror-only
// (set by tax readback in finalize) — see finalize.wgsl: atomicLoad here.
@group(0) @binding(7) var<storage, read_write> chunkVertexCounts: array<atomic<u32>>;

// Edit command (single-slot for v1).
struct EditCmd {
    applyFlag:     u32,
    chunkIdx:      u32,
    voxelX:        u32,
    voxelY:        u32,
    voxelZ:        u32,
    newBlockId:    u32,
    blockIdForAdj: u32,
    pad:           u32,
};

@group(0) @binding(8) var<storage, read_write> editCmd: EditCmd;

// CC: IHeightMap borrow. Per-chunk per-column topmost-non-transparent-Y.
// Indexed by slot * 256 + (lz * 16 + lx). Value = worldY of topmost non-air
// in this chunk's column, or HEIGHTMAP_SENTINEL (0xFFFFFFFF) if no solid
// exists (all-air column, e.g. sky chunk above terrain). u32 storage; worldY
// is offset by 1024 to keep non-negative (TECTONIC_HEIGHT_MIN=-512 → stored
// offset 512, peaks at 640 → stored offset 1664, all fit u32).
// ponytail: u32 over i32 — Int32Array readback view at host would need
// reinterpret; u32 + offset keeps everything in Uint32Array (cheaper read).
// bug_hunt_23: spawn-readback path uses this SSBO. Was: cpuVoxels mirror
// (16KB per chunk). Now: columnHeightmaps (1KB per chunk). Spawn latency
// 5x fewer bytes read = 5x faster warmup.
@group(0) @binding(9) var<storage, read_write> columnHeightmaps: array<u32>;

const HEIGHTMAP_SENTINEL : u32 = 0xFFFFFFFFu;  // no solid in column
const HEIGHTMAP_Y_OFFSET : i32 = 1024;          // offset stored value by this on read

// Block table: indexed by block id. 32B/entry, scalar mapping of old impl.
struct BlockInfoSsbo {
    top:        u32,
    bottom:     u32,
    side:       u32,
    flags:      u32,
    emissive:   u32,
    tint_top:   u32,
    tint_side:  u32,
    tint_bottom: u32,
};

@group(0) @binding(5) var<storage, read> blockTable: array<BlockInfoSsbo>;

// Atlas texture + sampler. WGSL splits GLSL's combined sampler2D into 2 resources
// (sampler + texture_2d) sharing binding slots is forbidden; use distinct slots.
@group(0) @binding(4) var atlasSampler: sampler;
@group(0) @binding(11) var atlasTexture: texture_2d<f32>;

// Per-frame uniform. Bound group(1). Matches src/world.ts FrameUbo struct.
struct FrameUbo {
    viewProj:       mat4x4<f32>,
    invViewProj:    mat4x4<f32>,
    camPos:         vec4<f32>,  // xyz pos, w gameTime
    sunDir:         vec4<f32>,  // xyz dir (world), w sunIntensity
    fogColor_frame: vec4<f32>,  // xyz fogColor, w frameIndex
    nearFar:        vec2<f32>,
    viewport:       vec2<f32>,
    frameCounter:   u32,
    playerChunkX:   i32,
    playerChunkY:   i32,
    playerChunkZ:   i32,
    genFlags:       u32,  // bit0=simplex, bit1=tempHumidBiome, bit2=wormCaves
    // Rendered block outline (engine.raycastVoxel result; NaN = no selection).
    // ponytail: reuses 3 of the 4 trailing u32 pad slots in FrameUbo — byte
    // size stays 224 and FU_OFFSET.test pins the offset.
    selX:           f32,
    selY:           f32,
    selZ:           f32,
};

@group(1) @binding(0) var<uniform> frame: FrameUbo;

// ---- Helpers ----

fn voxelIndex(p: vec3<u32>) -> u32 {
    return p.x + CHUNK_DIM * (p.y + CHUNK_DIM * p.z);
}

// VsOut: shared vertex-stage output / fragment-stage input struct.
// Declared in common.wgsl so vert.wgsl + frag.wgsl both see the same type.
// bug_hunt_53: +chunkIdx (flat) for per-frag AO. ao removed (computed in frag).
struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) face: u32,
    @location(1) @interpolate(flat) blockId: u32,
    @location(2) uv: vec2<f32>,
    @location(3) worldPos: vec3<f32>,
    @location(4) normal: vec3<f32>,
    @location(5) @interpolate(flat) light: u32,
    @location(6) @interpolate(flat) chunkIdx: u32,
};

// Read/write 1 voxel (8-bit, low byte of u32 slot). bug_hunt_10: was packed
// 4-per-u32 with non-atomic rmw → race condition erased 3 of 4 X-columns.
fn readVoxel(slot: u32, p: vec3<u32>) -> u32 {
    let idx = slot * CHUNK_VOL + voxelIndex(p);
    return voxelArena[idx] & 0xFFu;
}

fn writeVoxel(slot: u32, p: vec3<u32>, val: u32) {
    let idx = slot * CHUNK_VOL + voxelIndex(p);
    voxelArena[idx] = val & 0xFFu;
}

// bug_hunt_53: read-only voxel read for FRAGMENT stage. Computes absolute
// voxel index from world pos via chunkTableRO lookup. Returns AIR if chunk
// not generated or world Y outside chunk-local range.
// ponytail: only handles in-chunk sampling; cross-chunk neighbor AO falls
// back to AIR (acceptable: chunk-boundary AO is slightly off, vanilla-style).
fn readVoxelRO(chunkIdx: u32, lp: vec3<i32>) -> u32 {
    if (chunkIdx >= MAX_CHUNKS) { return BLOCK_AIR; }
    let ci = chunkTableRO.chunks[chunkIdx];
    if (lp.x < 0 || lp.x >= i32(CHUNK_DIM)) { return BLOCK_AIR; }
    if (lp.y < 0 || lp.y >= i32(CHUNK_DIM)) { return BLOCK_AIR; }
    if (lp.z < 0 || lp.z >= i32(CHUNK_DIM)) { return BLOCK_AIR; }
    let idx = ci.slot * CHUNK_VOL + voxelIndex(vec3<u32>(lp));
    return voxelArenaRO[idx] & 0xFFu;
}

// bug_hunt_53: neighbor-aware frag-stage voxel sampler. Ports mesh.wgsl's
// sampleVoxelOrNeighbor logic to RO bindings. Single OOB axis walks one
// neighbor chunk; multi-axis OOB returns AIR (rare, only at chunk corners).
// Without this, every chunk boundary showed a 1-block ring of AIR-AO.
fn readVoxelNeighborRO(chunkIdx: u32, lp: vec3<i32>, offset: vec3<i32>) -> u32 {
    if (chunkIdx >= MAX_CHUNKS) { return BLOCK_AIR; }
    let ci = chunkTableRO.chunks[chunkIdx];
    let q = lp + offset;
    let x_oob = q.x < 0 || q.x >= i32(CHUNK_DIM);
    let y_oob = q.y < 0 || q.y >= i32(CHUNK_DIM);
    let z_oob = q.z < 0 || q.z >= i32(CHUNK_DIM);
    var n_oob: i32 = 0;
    if (x_oob) { n_oob = n_oob + 1; }
    if (y_oob) { n_oob = n_oob + 1; }
    if (z_oob) { n_oob = n_oob + 1; }

    if (n_oob == 0) {
        let idx = ci.slot * CHUNK_VOL + voxelIndex(vec3<u32>(q));
        return voxelArenaRO[idx] & 0xFFu;
    }
    if (n_oob > 1) { return BLOCK_AIR; }

    var neighborHandle: u32 = 0xFFFFFFFFu;
    var local = q;
    if (x_oob) {
        if (q.x >= i32(CHUNK_DIM)) { neighborHandle = ci.neighbors_posX; local.x = 0; }
        else                        { neighborHandle = ci.neighbors_negX; local.x = i32(CHUNK_DIM) - 1; }
    } else if (y_oob) {
        if (q.y >= i32(CHUNK_DIM)) { neighborHandle = ci.neighbors_posY; local.y = 0; }
        else                        { neighborHandle = ci.neighbors_negY; local.y = i32(CHUNK_DIM) - 1; }
    } else {
        if (q.z >= i32(CHUNK_DIM)) { neighborHandle = ci.neighbors_posZ; local.z = 0; }
        else                        { neighborHandle = ci.neighbors_negZ; local.z = i32(CHUNK_DIM) - 1; }
    }
    if (neighborHandle == 0xFFFFFFFFu) { return BLOCK_AIR; }
    let nc = chunkTableRO.chunks[neighborHandle];
    if (nc.state < CS_GENERATED) { return BLOCK_AIR; }
    let idx = nc.slot * CHUNK_VOL + voxelIndex(vec3<u32>(local));
    return voxelArenaRO[idx] & 0xFFu;
}

// bug_hunt_53: AO tables moved here from mesh.wgsl so frag.wgsl can compute
// per-frag AO without re-declaring.
// FACE_DIR[6]: face axis-direction (0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z).
const FACE_DIR : array<vec3<i32>, 6> = array<vec3<i32>, 6>(
    vec3<i32>(1,0,0),  vec3<i32>(-1,0,0),
    vec3<i32>(0,1,0),  vec3<i32>(0,-1,0),
    vec3<i32>(0,0,1),  vec3<i32>(0,0,-1),
);

// FACE_CORNERS[f*4+c]: 4 corner offsets (CCW from outside) for face f.
// Voxel at lp occupies [lp, lp+1]^3. Face-axis: +face→1, -face→0.
const FACE_CORNERS : array<vec3<i32>, 24> = array<vec3<i32>, 24>(
    vec3<i32>(1,0,0), vec3<i32>(1,1,0), vec3<i32>(1,1,1), vec3<i32>(1,0,1),
    vec3<i32>(0,0,0), vec3<i32>(0,0,1), vec3<i32>(0,1,1), vec3<i32>(0,1,0),
    vec3<i32>(0,1,0), vec3<i32>(0,1,1), vec3<i32>(1,1,1), vec3<i32>(1,1,0),
    vec3<i32>(0,0,0), vec3<i32>(1,0,0), vec3<i32>(1,0,1), vec3<i32>(0,0,1),
    vec3<i32>(0,0,1), vec3<i32>(1,0,1), vec3<i32>(1,1,1), vec3<i32>(0,1,1),
    vec3<i32>(0,0,0), vec3<i32>(0,1,0), vec3<i32>(1,1,0), vec3<i32>(1,0,0),
);

// AO_OFFSETS[f*12 + c*3 + k]: 6 faces × 4 corners × 3 occluder offsets.
// bug_hunt_73: uniform [edge1, edge2, diagonal] order per corner so frag.wgsl's
// cornerAO(s1, s2, cc) call gets the two EDGE occluders as s1/s2 (the
// "if both sides solid → fully occluded" early-return fires on (edge, edge)
// pairs, never (diag, edge)). Old table had non-uniform intra-corner ordering
// → early-return fired on (diag, edge) pairs → wrong-position dark spots.
// Generated by tools/verify_ao_offsets.py — do not hand-edit.
const AO_OFFSETS : array<vec3<i32>, 72> = array<vec3<i32>, 72>(
    vec3<i32>(1,0,-1), vec3<i32>(1,-1,0), vec3<i32>(1,-1,-1),
    vec3<i32>(1,1,0), vec3<i32>(1,0,-1), vec3<i32>(1,1,-1),
    vec3<i32>(1,1,0), vec3<i32>(1,0,1), vec3<i32>(1,1,1),
    vec3<i32>(1,0,1), vec3<i32>(1,-1,0), vec3<i32>(1,-1,1),
    vec3<i32>(-1,0,-1), vec3<i32>(-1,-1,0), vec3<i32>(-1,-1,-1),
    vec3<i32>(-1,0,1), vec3<i32>(-1,-1,0), vec3<i32>(-1,-1,1),
    vec3<i32>(-1,1,0), vec3<i32>(-1,0,1), vec3<i32>(-1,1,1),
    vec3<i32>(-1,1,0), vec3<i32>(-1,0,-1), vec3<i32>(-1,1,-1),
    vec3<i32>(0,1,-1), vec3<i32>(-1,1,0), vec3<i32>(-1,1,-1),
    vec3<i32>(0,1,1), vec3<i32>(-1,1,0), vec3<i32>(-1,1,1),
    vec3<i32>(1,1,0), vec3<i32>(0,1,1), vec3<i32>(1,1,1),
    vec3<i32>(1,1,0), vec3<i32>(0,1,-1), vec3<i32>(1,1,-1),
    vec3<i32>(0,-1,-1), vec3<i32>(-1,-1,0), vec3<i32>(-1,-1,-1),
    vec3<i32>(1,-1,0), vec3<i32>(0,-1,-1), vec3<i32>(1,-1,-1),
    vec3<i32>(1,-1,0), vec3<i32>(0,-1,1), vec3<i32>(1,-1,1),
    vec3<i32>(0,-1,1), vec3<i32>(-1,-1,0), vec3<i32>(-1,-1,1),
    vec3<i32>(0,-1,1), vec3<i32>(-1,0,1), vec3<i32>(-1,-1,1),
    vec3<i32>(1,0,1), vec3<i32>(0,-1,1), vec3<i32>(1,-1,1),
    vec3<i32>(1,0,1), vec3<i32>(0,1,1), vec3<i32>(1,1,1),
    vec3<i32>(0,1,1), vec3<i32>(-1,0,1), vec3<i32>(-1,1,1),
    vec3<i32>(0,-1,-1), vec3<i32>(-1,0,-1), vec3<i32>(-1,-1,-1),
    vec3<i32>(0,1,-1), vec3<i32>(-1,0,-1), vec3<i32>(-1,1,-1),
    vec3<i32>(1,0,-1), vec3<i32>(0,1,-1), vec3<i32>(1,1,-1),
    vec3<i32>(1,0,-1), vec3<i32>(0,-1,-1), vec3<i32>(1,-1,-1),
);

// cornerAO: 0 (fully occluded) .. 3 (no occlusion). s1/s2/corner are the 3
// occluder cubes adjacent to the face corner vertex.
fn cornerAO(s1: u32, s2: u32, corner: u32) -> u32 {
    let s1b = s1 != BLOCK_AIR;
    let s2b = s2 != BLOCK_AIR;
    let cb  = corner != BLOCK_AIR;
    if (s1b && s2b) { return 0u; }
    return 3u - (u32(s1b) + u32(s2b) + u32(cb));
}

// FACE_NORMALS[6]: face enum (0=+X,1=-X,2=+Y,3=-Y,4=+Z,5=-Z) -> normal.
fn faceNormal(f: u32) -> vec3<f32> {
    switch f {
        case 0u: { return vec3<f32>( 1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>( 0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>( 0.0,-1.0, 0.0); }
        case 4u: { return vec3<f32>( 0.0, 0.0, 1.0); }
        case 5u: { return vec3<f32>( 0.0, 0.0,-1.0); }
        default: { return vec3<f32>(0.0); }
    }
}

fn isOpaque(blockId: u32) -> bool {
    return blockId != BLOCK_AIR;
}
