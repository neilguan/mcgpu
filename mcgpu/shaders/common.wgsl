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

const MAX_CHUNKS          : u32 = 8192u;  // arena slot pool (CubicChunks borrow: 32MB voxel arena)
const MAX_ACTIVE_CHUNKS   : u32 = 2873u;  // vertex SSBO budget (caps full r=6 dy=17 = 2873 chunks; bug_hunt_17)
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

@group(0) @binding(1) var<storage, read_write> chunkTable: ChunkTable;

struct ChunkVertex {
    x: i32,
    y: i32,
    z: i32,
    packed_uv_face: u32,  // u:8 | v:8 | face:3 | ao:4 | block_id:8
    light: u32,           // low 4 bits = skylight level 0..15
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
struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) face: u32,
    @location(1) @interpolate(flat) blockId: u32,
    @location(2) @interpolate(flat) ao: u32,
    @location(3) uv: vec2<f32>,
    @location(4) worldPos: vec3<f32>,
    @location(5) normal: vec3<f32>,
    @location(6) @interpolate(flat) light: u32,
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
