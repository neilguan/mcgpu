// shaders/finalize.comp.glsl
// Finalize pass: builds vkCmdDrawIndirectCommand entries for all MESHED chunks.
// One invocation per chunk in the active set (dispatched as MAX_ACTIVE_CHUNKS workgroups * 64 invocations,
// but the active set size is bounded by pc.activeCount). Each invocation checks one chunk handle
// from the per-frame "active chunk list" SSBO.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_shader_8bit_storage  : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#include "common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PC {
    uint activeCount;
    uint jobOffset;
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= pc.activeCount) return;
    if (idx >= MAX_ACTIVE_CHUNKS) return;

    uint chunkIdx = chunkJobs.chunkHandles[pc.jobOffset + idx];
    if (chunkIdx >= MAX_CHUNKS) return;

    ChunkInfo ci = chunkTable.chunks[chunkIdx];
    // Draw MESHED chunks (fresh mesh) AND DIRTY chunks (edited this frame;
    // re-mesh queued for next frame, but old mesh vertices are still valid
    // in the vertex SSBO, so keep drawing them this frame to avoid flicker).
    if (ci.state != CS_MESHED && ci.state != CS_DIRTY) return;
    if (ci.vertexCount == 0u) return;

    // Reserve a slot in the indirect draw buffer (after the 4-uint header).
    uint slot = atomicAdd(drawBuf.drawCount, 1u);

    drawBuf.cmds[slot].vertexCount  = ci.vertexCount;
    drawBuf.cmds[slot].instanceCount = 1u;
    drawBuf.cmds[slot].firstVertex  = ci.vertexOffset;
    drawBuf.cmds[slot].firstInstance = 0u;
}
