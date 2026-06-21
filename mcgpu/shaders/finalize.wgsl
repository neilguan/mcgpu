// shaders/finalize.wgsl
// Finalize pass: builds DrawCmd entries for all MESHED chunks.
// Ported from /mnt/c/stuff/mcgpu/shaders/finalize.comp.glsl.
// One invocation per chunk in the active set (dispatched as MAX_ACTIVE_CHUNKS
// workgroups * 64 invocations, active set bounded by frame.active_count).
//
// go-crazy feature #5: GPU indirect draw built on-GPU. Host calls
// pass.drawIndirect(drawBuf, 0) — no CPU readback.

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= MAX_ACTIVE_CHUNKS) { return; }

    let chunkIdx = chunkJobs.chunkHandles[idx];
    if (chunkIdx >= MAX_CHUNKS) { return; }

    let ci = chunkTable.chunks[chunkIdx];
    if (ci.state != CS_MESHED && ci.state != CS_DIRTY && ci.state != CS_MESHING) {
        return;
    }
    // ponytail: vertexCount atomics live in chunkVertexCounts SSBO, not on
    // ChunkInfo struct (WGSL forbids atomics on non-atomic struct members).
    // atomicLoad returns the current value safely (under finalize's barrier).
    let vertexCount = atomicLoad(&chunkVertexCounts[chunkIdx]);
    if (ci.state != CS_MESHING && vertexCount == 0u) { return; }

    var vcount = vertexCount;
    if (vcount > MAX_VERTS_PER_CHUNK) {
        vcount = MAX_VERTS_PER_CHUNK;
    }

    let slot = atomicAdd(&drawBuf.drawCount, 1u);
    if (slot >= MAX_ACTIVE_CHUNKS) { return; }

    drawBuf.cmds[slot].vertexCount   = vcount;
    drawBuf.cmds[slot].instanceCount = 1u;
    drawBuf.cmds[slot].firstVertex   = ci.vertexOffset;
    drawBuf.cmds[slot].firstInstance = chunkIdx;  // bug_hunt_54: vert reads via @builtin(instance_index)
}
