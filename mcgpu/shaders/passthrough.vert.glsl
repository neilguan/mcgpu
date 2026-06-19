// shaders/passthrough.vert.glsl
// Vertex shader: unpacks ChunkVertex (16B/vertex) and projects to clip space.

#version 460
#extension GL_GOOGLE_include_directive : enable
#include "common.glsl"

layout(location = 0) flat out uint v_face;
layout(location = 1) flat out uint v_blockId;
layout(location = 2) flat out uint v_ao;
layout(location = 3) out vec2 v_uv;
layout(location = 4) out vec3 v_worldPos;
layout(location = 5) out vec3 v_normal;
layout(location = 6) flat out uint v_light;

void main() {
    uint vi = gl_VertexIndex;
    ChunkVertex vert = vertexSSBO.v[vi];

    vec3 worldPos = vec3(float(vert.x), float(vert.y), float(vert.z));

    // Unpack uv_face_block.
    uint uf = vert.packed_uv_face;
    float u = float(uf & 0xFFu) / 255.0;
    float v = float((uf >> 8) & 0xFFu) / 255.0;
    uint face = (uf >> 16) & 0x7u;
    uint ao   = (uf >> 19) & 0xFu;
    uint blockId = (uf >> 24) & 0xFFu;

    v_face = face;
    v_blockId = blockId;
    v_ao = ao;
    v_uv = vec2(u, v);
    v_worldPos = worldPos;
    v_normal = FACE_NORMALS[face];
    v_light = vert.light;  // bit 0 = skylight; baked by mesher.

    gl_Position = frame.viewProj * vec4(worldPos, 1.0);
}
