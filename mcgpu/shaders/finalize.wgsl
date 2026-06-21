// shaders/finalize.wgsl
// Finalize pass: builds DrawCmd entries for all MESHED chunks.
// Ported from /mnt/c/stuff/mcgpu/shaders/finalize.comp.glsl.
// One invocation per chunk in the active set (dispatched as MAX_ACTIVE_CHUNKS
// workgroups * 64 invocations, active set bounded by frame.active_count).
//
// go-crazy feature #5: GPU indirect draw built on-GPU. Host calls
// pass.drawIndirect(drawBuf, 0) — no CPU readback.
//
// bug_hunt_66: writes cmd at slot = idx (gid.x), NOT atomicAdd slot. CPU
// render loop iterates drawIndirect at slot i and uses activeJobs.handles[i]
// to pick per-chunk pipeline (LOD0 no-bias vs LOD1 depthBias). atomicAdd's
// GPU-invocation-order slots didn't match CPU-sorted order → LOD1 pipeline
// applied to wrong chunks → z-fight persisted. With slot = idx, slot i in
// drawBuf corresponds to activeJobs.handles[i] (CPU upload to jobListActive
// preserves sorted order). Skipped chunks leave zeroed cmd → drawIndirect
// no-op (vertexCount=0).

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

    // bug_hunt_66: slot = idx mirrors CPU's activeJobs.handles order. drawBuf
    // was zeroed at frame start (zeroDrawCount), so skipped chunks leave
    // vertexCount=0 → drawIndirect no-op. No atomicAdd or drawCount bookkeeping
    // (CPU loop hard-codes count = activeJobs.handles.length).
    drawBuf.cmds[idx].vertexCount   = vcount;
    drawBuf.cmds[idx].instanceCount = 1u;
    drawBuf.cmds[idx].firstVertex   = ci.vertexOffset;
    drawBuf.cmds[idx].firstInstance = chunkIdx;  // bug_hunt_54: vert reads via @builtin(instance_index)
}
