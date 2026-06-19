// shaders/passthrough.frag.glsl
// Fragment shader: samples atlas tile (block_id+face -> tile index -> atlas UV),
// applies per-face shading, baked AO, skylight (cave darkness), bijective tint
// (e.g. grass top green), exponential fog, and basic directional sun.

#version 460
#extension GL_GOOGLE_include_directive : enable
#include "common.glsl"

layout(location = 0) flat in uint v_face;
layout(location = 1) flat in uint v_blockId;
layout(location = 2) flat in uint v_ao;
layout(location = 3) in vec2 v_uv;
layout(location = 4) in vec3 v_worldPos;
layout(location = 5) in vec3 v_normal;
layout(location = 6) flat in uint v_light;

layout(location = 0) out vec4 outColor;

// Block table SSBO: mirror of src/block_table.rs BLOCK_DEFS + tint slots,
// indexed by block id. Scalar layout, 32 bytes per entry.
struct BlockInfoSsbo {
    uint top;
    uint bottom;
    uint side;
    uint flags;
    uint emissive;
    uint tint_top;     // packed RGB888 (0xRRGGBB). 0 = no tint.
    uint tint_side;
    uint tint_bottom;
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

// Per-face tint selector. 0 = no tint -> multiplier 1.0.
vec3 tintForFace(uint blockId, uint face) {
    BlockInfoSsbo info = blockTable.entries[blockId];
    uint packed = 0u;
    if (face == 2u)        packed = info.tint_top;
    else if (face == 3u)   packed = info.tint_bottom;
    else                   packed = info.tint_side;
    if (packed == 0u) return vec3(1.0);
    float r = float((packed >> 16) & 0xFFu) / 255.0;
    float g = float((packed >> 8)  & 0xFFu) / 255.0;
    float b = float( packed        & 0xFFu) / 255.0;
    return vec3(r, g, b);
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

    // Per-face shading: top faces brightest, sides mid, bottom darkest.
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

    // Skylight (bit 0 of v_light): voxels under solid cover (caves, overhangs)
    // have sky=0 and should be dark. Surface-exposed voxels sky=1 -> full light.
    // Minecraft collapse to ~0.05 floor so silhouettes remain faintly visible.
    uint sky = v_light & 0x1u;
    float skyFactor = (sky == 1u) ? 1.0 : 0.05;
    shading *= skyFactor;

    // Biome tint multiplier (e.g. grass_block_top is a grayscale mask in Bare
    // Bones and Minecraft multiplies it by plains green #79C05A).
    vec3 tint = tintForFace(v_blockId, v_face);

    vec3 color = albedo.rgb * shading * tint;

    // Linear fog (Minecraft-style): clear until ~70% of render distance, then
    // ramps to fully fogged at the render boundary so newly-loaded chunks
    // pop in hidden by fog. Tuned for RENDER_RADIUS_HORIZ=24 -> 384 block view.
    const float FOG_START = 256.0;  // blocks
    const float FOG_END   = 384.0;
    float dist = length(v_worldPos - frame.camPos.xyz);
    float fogFactor = clamp((dist - FOG_START) / (FOG_END - FOG_START), 0.0, 1.0);
    color = mix(color, frame.fogColorSunDir.xyz, fogFactor);

    // Discard transparent fragments (cutout for leaves, glass edges, etc.)
    if (albedo.a < 0.5) discard;

    outColor = vec4(color, 1.0);
}
