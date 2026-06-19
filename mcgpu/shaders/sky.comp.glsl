// shaders/sky.comp.glsl
// Skylight precompute pass. For each chunk, 16x16 invocations (one per (x,z)
// column) walk y from chunk-top down. Each voxel gets sky=1 if the column
// above it (within this chunk AND any +Y neighbor chain) is clear of solid
// blocks; sky=0 otherwise (caves, overhangs, etc).
//
// Result is written to skyArena (1 byte per voxel, mirroring voxelArena).
// mesh.comp reads this instead of doing per-voxel ray casts -- ~1000x faster.
//
// Dispatched as (N, 1, 1) where N = number of chunks to sky-compute this frame,
// each workgroup = 16x16 invocations = 256 columns.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_shader_8bit_storage  : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#include "common.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(push_constant) uniform PC {
    uint jobCount;
    uint jobOffset;
} pc;

const uint MAX_SKY_CHAIN = 32;  // max +Y neighbor chunks to traverse (covers ~512 blocks of headroom)

void main() {
    uvec2 lid = gl_LocalInvocationID.xy;
    uint jobIdx = gl_WorkGroupID.x;
    if (jobIdx >= pc.jobCount) return;

    uint chunkIdx = chunkJobs.chunkHandles[pc.jobOffset + jobIdx];
    if (chunkIdx >= MAX_CHUNKS) return;

    ChunkInfo ci = chunkTable.chunks[chunkIdx];
    // Run on any chunk about to be meshed: freshly GENERATED or DIRTY (edited).
    if (ci.state != CS_GENERATED && ci.state != CS_DIRTY) return;

    uint slot = ci.slot;
    uint x = lid.x;
    uint z = lid.y;

    // Step 1: probe +Y neighbor chain. If any chunk above has a solid voxel
    // in this column, colAboveClear = false for the entire own chunk.
    bool colAboveClear = true;
    ChunkInfo probe = ci;
    for (uint hop = 0; hop < MAX_SKY_CHAIN; ++hop) {
        uint nHandle = probe.neighbors[2u];  // +Y face
        if (nHandle == 0xFFFFFFFFu) break;     // edge of loaded world: assume clear (fogged anyway)
        ChunkInfo nc = chunkTable.chunks[nHandle];
        if (nc.state < CS_GENERATED) break;    // pending: assume clear
        probe = nc;
        // Scan this neighbor chunk's column for any solid voxel.
        for (uint y = 0; y < CHUNK_DIM; ++y) {
            uint8_t b = voxelArena.voxels[probe.slot * CHUNK_VOL + voxelIndex(uvec3(x, y, z))];
            if (b != uint8_t(BLOCK_AIR)) {
                colAboveClear = false;
                break;
            }
        }
        if (!colAboveClear) break;
    }

    // Step 2: walk own chunk y from top down. Each solid voxel's sky value is
    // the current colAboveClear flag. Once we hit a solid voxel, everything
    // below it in this column is shadowed (set colAboveClear=false for next y).
    bool clearFromTop = colAboveClear;
    for (int y = int(CHUNK_DIM) - 1; y >= 0; --y) {
        uint vIdx = slot * CHUNK_VOL + voxelIndex(uvec3(x, y, z));
        uint8_t b = voxelArena.voxels[vIdx];
        uint8_t sky = (b != uint8_t(BLOCK_AIR))
            ? (clearFromTop ? uint8_t(0x1u) : uint8_t(0x0u))
            : uint8_t(0x0u);  // air voxels default to 0; mesh skips them anyway
        skyArena.sky[vIdx] = sky;
        if (b != uint8_t(BLOCK_AIR)) {
            clearFromTop = false;  // solid casts shadow on everything below in this column
        }
    }

    // No state transition here; sky pass just writes auxiliary data.
    // Mesh pass will follow on the same chunk list (barrier in gpu.rs separates them).
}
