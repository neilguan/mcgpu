// shaders/common.glsl
// Shared declarations used by all shaders. #include "common.glsl" from a parent shader.
// Parent shaders must declare version + include BEFORE this file:
//   #version 460
//   #extension GL_GOOGLE_include_directive : enable
//   #include "common.glsl"
// Extension directives (other than #version) live here so shared across stages.

#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_shader_8bit_storage  : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable

// ----- Engine-wide constants -----------------------------------------------

// Atlas dims (must match src/block_table.rs constants).
const uint ATLAS_DIM_TILES = 32;     // 32x32 grid of 16x16 tiles in the atlas.
const uint TILE_PX        = 16;

const uint CHUNK_DIM     = 16;            // 16x16x16 voxels per sub-chunk
const uint CHUNK_VOL     = CHUNK_DIM * CHUNK_DIM * CHUNK_DIM;  // 4096

const uint MAX_CHUNKS          = 8192;   // arena slot pool (32 MB voxel SSBO)
const uint MAX_ACTIVE_CHUNKS   = 16384;  // simultaneous vert-budget ceiling
const uint MAX_VERTS_PER_CHUNK = 24576;  // ~6144 quads; pathological chunks early-out
const uint MAX_VERTS          = MAX_ACTIVE_CHUNKS * MAX_VERTS_PER_CHUNK;  // ~400M verts

// Chunk state machine (CPU + GPU agree on these)
const uint CS_EMPTY            = 0;
const uint CS_GENERATING       = 1;       // gen shader running on this chunk
const uint CS_GENERATED        = 2;       // voxels ready
const uint CS_MESHING          = 3;       // mesher running on this chunk
const uint CS_MESHED           = 4;       // meshed; indirect draw ready
const uint CS_DIRTY            = 5;       // edited; re-mesh needed
const uint CS_PENDING_NEIGHBOR = 6;       // mesh deferred until neighbor generated

// Block-id constants (must match src/block_table.rs)
const uint BLOCK_AIR           = 0;

// ----- Bindless resources ----------------------------------------------------
// Set 0, binding 0: voxel storage (one large SSBO of MAX_CHUNKS * CHUNK_VOL bytes).
// Chunk N's voxel data is at offset N * CHUNK_VOL + linear_voxel_index(x,y,z).
layout(set = 0, binding = 0, scalar) buffer VoxelArena {
    uint8_t voxels[];                       // CHANGE r to u8; accesses via uint8_t(x)
} voxelArena;

// Set 0, binding 9: skylight storage (1 byte per voxel; bit 0 = sky-exposed).
// Mirrors voxelArena layout. Written by sky.comp, read by mesh.comp.
layout(set = 0, binding = 9, scalar) buffer SkyArena {
    uint8_t sky[];
} skyArena;

// Set 0, binding 1: chunk index metadata
struct ChunkInfo {
    uint state;
    uint slot;                              // index into voxelArena
    ivec3 coord;
    uint age;
    uint vertexOffset;                      // offset into vertex SSBO
    uint vertexCount;                       // number of vertices produced by mesher
    uint drawLayer;                         // LOD layer 0=res, 1=coarse, 2=coarser
    uint neighbors[6];                       // +X,-X,+Y,-Y,+Z,-Z chunk handle (u32::MAX = none)
    uint pad;                                // align to 16-byte boundary
};

layout(set = 0, binding = 1, scalar) buffer ChunkTable {
    ChunkInfo chunks[];                     // indexed by chunk handle (0..MAX_CHUNKS-1)
} chunkTable;

// Set 0, binding 2: vertex SSBO written by mesher, consumed by vert shader
struct ChunkVertex {
    int x;           // world X position of this vertex
    int y;           // world Y position
    int z;           // world Z position
    uint packed_uv_face; // u:8 | v:8 | face:3 | ao:4 | block_id:8
    uint light;           // baked AO via msb nibble, dynamic via low nibble later
};

layout(set = 0, binding = 2, scalar) buffer VertexSSBO {
    ChunkVertex v[];
} vertexSSBO;

// Set 0, binding 3: indirect draw command array
// vkCmdDrawIndirectCommand: vertexCount, instanceCount, firstVertex, firstInstance
struct DrawCmd {
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
};

layout(set = 0, binding = 3, scalar) buffer IndirectDrawBuffer {
    uint drawCount;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    DrawCmd cmds[];
} drawBuf;

// Set 0, binding 4: atlas texture (single 2D image with 32x32 grid of 16x16 tiles).
layout(set = 0, binding = 4) uniform sampler2D atlasSampler;

// Set 0, binding 6: per-frame job list (chunk handles) for either gen or mesh pass.
// Length = (push constant job_count).
layout(set = 0, binding = 6, scalar) readonly buffer ChunkJobsBuf {
    uint chunkHandles[];                     // chunk handles to process this frame
} chunkJobs;

// Set 0, binding 7: raycast result SSBO. Written by raycast.comp, read back by CPU.
// Only the first 28 bytes are used for v1: didHit, chunkIdx, voxelX, voxelY, voxelZ, normal.
struct RaycastResult {
    uint  didHit;        // 0 or 1
    uint  chunkIdx;      // handle into chunkTable
    uint  voxelX;        // chunk-local voxel X (0..15)
    uint  voxelY;
    uint  voxelZ;
    uint  normal;        // face enum (0..5 or 0xFFFFFFFF for none)
    uint  blockId;       // existing block id at hit (for break requests)
    uint  pad;
};

layout(set = 0, binding = 7, scalar) buffer RaycastBuf {
    RaycastResult r;
} raycastBuf;

// Set 0, binding 8: edit command SSBO. Written by CPU, read by edit.comp.
struct EditCmd {
    uint applyFlag;       // 1 = apply this edit, 0 = no-op
    uint chunkIdx;     // handle into chunkTable
    uint voxelX;       // chunk-local voxel coords (0..15)
    uint voxelY;
    uint voxelZ;
    uint newBlockId;   // block id to set (0 for air = break)
    uint blockIdForAdj; // optional block id for the "place adjacent" case
    uint pad;
};

layout(set = 0, binding = 8, scalar) buffer EditCmdBuf {
    EditCmd cmd;
} editCmd;

// ----- Push constants -------------------------------------------------------

// Frame UBO -- bound in dynamic uniform buffer at set 1
layout(set = 1, binding = 0, std140) uniform FrameUbo {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 camPos;                  // .xyz pos, .w gameTime
    vec4 sunDir;                  // .xyz (world), .w sunIntensity
    vec4 fogColorSunDir;          // .xyz fogColor, .w frameIndex
    vec2 nearFar;
    vec2 viewport;
    uint   frameCounter;
    uint   playerChunkX;
    uint   playerChunkY;
    uint   playerChunkZ;
} frame;

// ----- Helpers --------------------------------------------------------------

// Linear voxel index inside a 16^3 chunk.
uint voxelIndex(uvec3 p) {
    return p.x + CHUNK_DIM * (p.y + CHUNK_DIM * p.z);
}

// Chunk handle from world chunk coordinate (caller must handle miss).
// Note: actual lookup goes through an atomic compare in the streaming pass;
// this is a placeholder used inside mesh/gen when handle is already known.

// Tall-noise helpers are in the gen shader; not reproduced here.

// Transform a packed face bit into a normal vector.
// face encodes one of 6 directions; uses bits 0..2.
const vec3 FACE_NORMALS[6] = vec3[6](
    vec3( 1, 0, 0),  // +X, face=0
    vec3(-1, 0, 0),  // -X, face=1
    vec3( 0, 1, 0),  // +Y, face=2
    vec3( 0,-1, 0),  // -Y, face=3
    vec3( 0, 0, 1),  // +Z, face=4
    vec3( 0, 0,-1)   // -Z, face=5
);

const vec2 FACE_UVS[4] = vec2[4](
    vec2(0, 0),
    vec2(1, 0),
    vec2(1, 1),
    vec2(0, 1)
);

// Conservative: returns true if block is "empty" -- air or any transparent
// non-solid leaves/lava. Solid check used for face culling in mesher.
bool isOpaque(uint8_t blockId) {
    return blockId != uint8_t(BLOCK_AIR);
}
