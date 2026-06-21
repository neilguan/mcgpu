// shaders/vert.wgsl
// Vertex shader: unpacks ChunkVertex and projects to clip space.
// Ported from /mnt/c/stuff/mcgpu/shaders/passthrough.vert.glsl.
// VsOut struct declared in common.wgsl (shared with frag.wgsl).

@vertex
fn main(@builtin(vertex_index) vi: u32) -> VsOut {
    let vert = vertexSSBOView[vi];

    let worldPos = vec3<f32>(f32(vert.x), f32(vert.y), f32(vert.z));

    let uf = vert.packed_uv_face;
    let u = f32(uf & 0xFFu) / 255.0;
    let v = f32((uf >> 8u) & 0xFFu) / 255.0;
    let face = (uf >> 16u) & 0x7u;
    let ao   = (uf >> 19u) & 0xFu;
    let blockId = (uf >> 24u) & 0xFFu;

    var out: VsOut;
    out.clip_pos = frame.viewProj * vec4<f32>(worldPos, 1.0);
    out.face = face;
    out.blockId = blockId;
    out.ao = ao;
    out.uv = vec2<f32>(u, v);
    out.worldPos = worldPos;
    out.normal = faceNormal(face);
    out.light = vert.light;
    return out;
}
