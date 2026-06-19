// shaders/edit.comp.glsl
// Reads an edit command (chunkIdx, voxelX/Y/Z, newBlockId) from editCmd SSBO
// and writes the voxel into voxelArena, then flags the chunk + 6 neighbors as
// CS_DIRTY so they will be re-meshed on the next frame.
//
// Dispatched with 1 workgroup of 1 invocation per frame.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_shader_8bit_storage  : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_nonuniform_qualifier  : enable
#include "common.glsl"

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    if (editCmd.cmd.applyFlag == 0u) return;
    uint chunkIdx = editCmd.cmd.chunkIdx;
    if (chunkIdx == 0xFFFFFFFFu) return;
    if (chunkIdx >= MAX_CHUNKS) return;

    ChunkInfo ci = chunkTable.chunks[chunkIdx];
    if (ci.state == CS_EMPTY) return;

    // Write the voxel.
    uvec3 lp = uvec3(editCmd.cmd.voxelX, editCmd.cmd.voxelY, editCmd.cmd.voxelZ);
    if (lp.x < CHUNK_DIM && lp.y < CHUNK_DIM && lp.z < CHUNK_DIM) {
        voxelArena.voxels[ci.slot * CHUNK_VOL + voxelIndex(lp)] = uint8_t(editCmd.cmd.newBlockId);
    }

    // Flag the chunk + 6 neighbors as DIRTY.
    // Since the chunk being edited is on the border, its 6 neighbors must
    // re-mesh too (their border-facing faces might newly be exposed).
    atomicExchange(chunkTable.chunks[chunkIdx].state, CS_DIRTY);

    // Look up neighbor chunks via the stored neighbor handles.
    // For v2 we could check whether the edit was at the chunk border; for now
    // always mark neighbors dirty -- it's a small extra compute cost per edit.
    for (uint f = 0; f < 6; ++f) {
        uint n = ci.neighbors[f];
        if (n != 0xFFFFFFFFu && n < MAX_CHUNKS) {
            uint ns = chunkTable.chunks[n].state;
            // Only mark DIRTY if currently MESHED or other drawable state.
            if (ns == CS_MESHED) {
                atomicExchange(chunkTable.chunks[n].state, CS_DIRTY);
            }
        }
    }

    // Clear the apply flag so this edit doesn't keep applying.
    editCmd.cmd.applyFlag = 0u;
}
