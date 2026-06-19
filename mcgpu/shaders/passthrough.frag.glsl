// shaders/passthrough.frag.glsl
// Fragment shader: samples atlas tile (block_id+face -> tile index -> atlas UV),
// applies per-face shading, baked AO, exponential fog, and basic directional sun.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_nonuniform_qualifier : enable
#include "common.glsl"

layout(location = 0) flat in uint v_face;
layout(location = 1) flat in uint v_blockId;
layout(location = 2) flat in uint v_ao;
layout(location = 3) in vec2 v_uv;
layout(location = 4) in vec3 v_worldPos;
layout(location = 5) in vec3 v_normal;

layout(location = 0) out vec4 outColor;

// Block table SSBO: mirror of src/block_table.rs BLOCK_DEFS, indexed by block id.
struct BlockInfoSsbo {
    uint top;
    uint bottom;
    uint side;
    uint flags;
};
layout(set = 0, binding = 5, scalar) readonly buffer BlockTableSSBO {
    BlockInfoSsbo entries[];
} blockTable;

uint tileForFace(uint blockId, uint face) {
    BlockInfoSsbo info = blockTable.entries[blockId];
    if (face == 2u) return info.top;       // +Y
    if (face == 3u) return info.bottom;    // -Y
    return info.side;                       // ±X, ±Z
}

vec2 atlasUV(vec2 localUV, uint tileIndex) {
    const float ATLAS_DIM_F = float(ATLAS_DIM_TILES);
    vec2 tilePos = vec2(float(tileIndex % ATLAS_DIM_TILES),
                        float(tileIndex / ATLAS_DIM_TILES));
    return (tilePos + localUV) / ATLAS_DIM_F;
}

void main() {
    uint tile = tileForFace(v_blockId, v_face);
    vec2 uv = atlasUV(v_uv, tile);
    vec4 albedo = texture(atlasSampler, uv);

    // Simple per-face shading: top faces brightest, sides mid, bottom darkest.
    // Mimics Minecraft's directional shading.
    float faceLight;
    switch (v_face) {
        case 0u: case 1u: faceLight = 0.6; break;  // ±X
        case 2u:          faceLight = 1.0; break;  // +Y top
        case 3u:          faceLight = 0.5; break;  // -Y bottom
        case 4u: case 5u: faceLight = 0.8; break;  // ±Z
        default:          faceLight = 1.0; break;
    }

    // Baked ambient occlusion (0..3 -> 0.4..1.0 brightness).
    float aoFactor = 0.4 + (float(v_ao) / 3.0) * 0.6;

    // Directional sun diffuse.
    vec3 N = normalize(v_normal);
    float sunDiffuse = max(dot(N, normalize(frame.sunDir.xyz)), 0.0);
    float sunTerm = 0.4 + 0.6 * sunDiffuse * frame.sunDir.w;

    float shading = faceLight * aoFactor * sunTerm;

    vec3 color = albedo.rgb * shading;

    // Exponential fog: blend to fog color with distance from camera.
    float dist = length(v_worldPos - frame.camPos.xyz);
    float fogFactor = 1.0 - exp(-0.0015 * dist * dist * 0.0005);
    fogFactor = clamp(fogFactor, 0.0, 1.0);
    color = mix(color, frame.fogColorSunDir.xyz, fogFactor);

    // Discard transparent fragments (cutout for leaves, glass edges, etc.)
    if (albedo.a < 0.5) discard;

    outColor = vec4(color, 1.0);
}
