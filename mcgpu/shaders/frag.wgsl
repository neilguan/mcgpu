// shaders/frag.wgsl
// Fragment shader: atlas tile (block_id+face -> tile -> atlas UV), per-face
// shading, baked AO, skylight, biome tint, exponential fog, directional sun.
// Ported from /mnt/c/stuff/mcgpu/shaders/passthrough.frag.glsl.
//
// All bindings (atlasSampler binding 4, atlasTexture binding 11, blockTable
// binding 5, frame group 1) are declared in common.wgsl — concatenated before
// this file by gpu.ts:buildShader().

fn tileForFace(blockId: u32, face: u32) -> u32 {
    let info = blockTable[blockId];
    if (face == 2u) { return info.top; }
    if (face == 3u) { return info.bottom; }
    return info.side;
}

fn tintForFace(blockId: u32, face: u32) -> vec3<f32> {
    let info = blockTable[blockId];
    var packed: u32 = 0u;
    if (face == 2u)        { packed = info.tint_top; }
    else if (face == 3u)   { packed = info.tint_bottom; }
    else                   { packed = info.tint_side; }
    if (packed == 0u) { return vec3<f32>(1.0); }
    let r = f32((packed >> 16u) & 0xFFu) / 255.0;
    let g = f32((packed >> 8u)  & 0xFFu) / 255.0;
    let b = f32( packed         & 0xFFu) / 255.0;
    return vec3<f32>(r, g, b);
}

fn atlasUV(localUV: vec2<f32>, tileIndex: u32) -> vec2<f32> {
    let ATLAS_DIM_F = f32(ATLAS_DIM_TILES);
    let tilePos = vec2<f32>(
        f32(tileIndex % ATLAS_DIM_TILES),
        f32(tileIndex / ATLAS_DIM_TILES)
    );
    return (tilePos + localUV) / vec2<f32>(ATLAS_DIM_F, ATLAS_DIM_F);
}

@fragment
fn main(in: VsOut) -> @location(0) vec4<f32> {
    let tile = tileForFace(in.blockId, in.face);
    // bug_hunt_49: fract() per-block tiling. Mesher emits UV scaled by rect
    // (w,h); fract wraps to [0,1] so each block within a merged rect samples
    // the atlas tile exactly once (no stretch across the whole rect).
    let uv = atlasUV(fract(in.uv), tile);
    let albedo = textureSample(atlasTexture, atlasSampler, uv);

    // Per-face shading
    var faceLight: f32;
    if (in.face == 0u || in.face == 1u) { faceLight = 0.6; }
    else if (in.face == 2u)             { faceLight = 1.0; }
    else if (in.face == 3u)             { faceLight = 0.5; }
    else                                { faceLight = 0.8; }

    // Baked AO: 0..3 -> 0.4..1.0
    let aoFactor = 0.4 + (f32(in.ao) / 3.0) * 0.6;

    let N = normalize(in.normal);
    let sunDiffuse = max(dot(N, normalize(frame.sunDir.xyz)), 0.0);
    let sunTerm = 0.4 + 0.6 * sunDiffuse * frame.sunDir.w;

    var shading = faceLight * aoFactor * sunTerm;

    let skyLevel = in.light & 0xFu;
    let skyFactor = 0.05 + (f32(skyLevel) / 15.0) * 0.95;
    shading = shading * skyFactor;

    let tint = tintForFace(in.blockId, in.face);
    var color = albedo.rgb * shading * tint;

    // Linear fog, MC-style: clear until FOG_START, fogged at FOG_END.
    let FOG_START = 1200.0;
    let FOG_END   = 4000.0;
    let dist = length(in.worldPos - frame.camPos.xyz);
    let fogFactor = clamp((dist - FOG_START) / (FOG_END - FOG_START), 0.0, 1.0);
    color = mix(color, frame.fogColor_frame.xyz, fogFactor);

    if (albedo.a < 0.5) { discard; }
    return vec4<f32>(color, 1.0);
}
