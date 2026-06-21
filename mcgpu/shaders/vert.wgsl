// shaders/vert.wgsl
// Vertex shader: unpacks ChunkVertex and projects to clip space.
// Ported from /mnt/c/stuff/mcgpu/shaders/passthrough.vert.glsl.
// VsOut struct declared in common.wgsl (shared with frag.wgsl).
// bug_hunt_54: chunkIdx from DrawCmd.firstInstance via @builtin(instance_index).

@vertex
fn main(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> VsOut {
    let vert = vertexSSBOView[vi];

    let worldPos = vec3<f32>(f32(vert.x), f32(vert.y), f32(vert.z));

    // bug_hunt_50: UV unpacked from u16 (was u8, capped UV≤1.0 → greedy rects
    // with UV>1 wrapped to ~1.0, stretched textures). New layout:
    //   packed_uv_face: u:16 | v:16 (each scales by 256 → 0..256 range)
    //   light:           sky:4 | face:3 | blockId:8 | reserved:17
    // bug_hunt_53: ao removed from light (computed per-frag via voxelArenaRO).
    let uf = vert.packed_uv_face;
    let u = f32(uf & 0xFFFFu) / 256.0;
    let v_uv = f32((uf >> 16u) & 0xFFFFu) / 256.0;
    let lf = vert.light;
    let face = (lf >> 4u) & 0x7u;
    let blockId = (lf >> 7u) & 0xFFu;

    var out: VsOut;
    out.clip_pos = frame.viewProj * vec4<f32>(worldPos, 1.0);
    out.face = face;
    out.blockId = blockId;
    out.uv = vec2<f32>(u, v_uv);
    out.worldPos = worldPos;
    out.normal = faceNormal(face);
    out.light = vert.light;
    out.chunkIdx = ii;  // bug_hunt_54: from DrawCmd.firstInstance
    return out;
}
