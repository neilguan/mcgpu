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

// bug_hunt_53: per-frag AO. Sample 3 occluder cubes per corner via voxelArenaRO
// (looked up by chunkIdx), then bilinear interp along face tangent axes.
// bug_hunt_53b: (1) bias floor(worldPos) by FACE_DIR*0.5 to fix float drift on
// negative-direction faces (frag worldPos is exactly integer on face plane;
// tiny perspective-correction drift flipped floor() to wrong cell → shimmer).
// (2) use readVoxelNeighborRO so chunk-boundary frags don't return AIR.
// Phase 3 LOD: divide biased worldPos by worldScale so cellXYZ indexes the
// 16³ chunk-local voxel array (each LOD1 voxel spans 2³ world blocks).
fn perFragAO(worldPos: vec3<f32>, face: u32, chunkIdx: u32) -> f32 {
    let fd = FACE_DIR[face];
    let ci = chunkTableRO.chunks[chunkIdx];
    let worldScale = f32(1u << ci.detailLevel);
    // Bias worldPos toward owning voxel by 0.5 along face axis before floor.
    // Then divide by worldScale so each cell = 1 LOD-voxel (covers worldScale world blocks).
    let biased = (worldPos + vec3<f32>(fd) * 0.5) / vec3<f32>(worldScale);
    let cellXYZ_world = vec3<i32>(floor(biased)) - fd;
    let worldBase = vec3<i32>(ci.coordX, ci.coordY, ci.coordZ) * i32(CHUNK_DIM) * i32(worldScale);
    let cellXYZ = cellXYZ_world - worldBase / vec3<i32>(i32(worldScale));  // chunk-local voxel index

    var ao: array<f32, 4>;
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let base = face * 12u + c * 3u;
        let s1 = readVoxelNeighborRO(chunkIdx, cellXYZ, AO_OFFSETS[base + 0u]);
        let s2 = readVoxelNeighborRO(chunkIdx, cellXYZ, AO_OFFSETS[base + 1u]);
        let cc = readVoxelNeighborRO(chunkIdx, cellXYZ, AO_OFFSETS[base + 2u]);
        ao[c] = f32(cornerAO(s1, s2, cc));
    }

    // Bilinear along tangent axes. FACE_CORNERS[face*4+0..3] are CCW with
    // c0=(low,low), c1=(high,low), c2=(high,high), c3=(low,high). Each corner
    // offset increments by +1 along one tangent axis going c0→c1 and c0→c3.
    // bug_hunt_74: LOD1 voxel spans `worldScale` world blocks; fract() must
    // be in voxel units (worldPos / worldScale) not world units. Old fract
    // (worldPos) gave 0.0/0.5 for LOD1 cells (2 world blocks wide) → AO
    // changed once per 2-block stride instead of per-cell → "strange with LOD".
    // Per-face (u,v) = fract(worldPos / worldScale) components:
    //   0=+X(uy,vz) 1=-X(uz,vy) 2=+Y(uz,vx) 3=-Y(ux,vz) 4=+Z(ux,vy) 5=-Z(uy,vx)
    let f = fract(worldPos / vec3<f32>(worldScale));
    var u: f32;
    var v: f32;
    if (face == 0u)      { u = f.y; v = f.z; }
    else if (face == 1u) { u = f.z; v = f.y; }
    else if (face == 2u) { u = f.z; v = f.x; }
    else if (face == 3u) { u = f.x; v = f.z; }
    else if (face == 4u) { u = f.x; v = f.y; }
    else                  { u = f.y; v = f.x; }

    let top = mix(ao[0], ao[1], u);
    let bot = mix(ao[3], ao[2], u);
    let bilerp = mix(top, bot, v);
    return 0.4 + (bilerp / 3.0) * 0.6;
}

@fragment
fn main(in: VsOut) -> @location(0) vec4<f32> {
    let ci = chunkTableRO.chunks[in.chunkIdx];

    // bug_hunt_67: LOD1 chunk frag — discard if its LOD0 overlap chunk is
    // meshed (LOD0 geometry covers this world voxel; simpler LOD1 surface
    // wouldn't match it). Closes the "geometry divergence at boundary"
    // symptom: LOD1 chunk's coarser surface is no longer visible through
    // LOD0 detailed air pockets at the LOD0/LOD1 boundary.
    if (ci.detailLevel == 1u && lod0MeshedAt(in.worldPos, frame.playerChunkY)) {
        discard;
    }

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

    // bug_hunt_53: per-fragment AO (was: in.ao baked per-vertex).
    // 0..3 → 0.4..1.0 brightness. Cross-chunk neighbor samples fall back to AIR.
    let aoFactor = perFragAO(in.worldPos, in.face, in.chunkIdx);

    let N = normalize(in.normal);
    let sunDiffuse = max(dot(N, normalize(frame.sunDir.xyz)), 0.0);
    let sunTerm = 0.4 + 0.6 * sunDiffuse * frame.sunDir.w;

    var shading = faceLight * aoFactor * sunTerm;

    let skyLevel = in.light & 0xFu;
    let skyFactor = 0.05 + (f32(skyLevel) / 15.0) * 0.95;
    shading = shading * skyFactor;

    let tint = tintForFace(in.blockId, in.face);
    var color = albedo.rgb * shading * tint;

    // Linear fog, MC-style. Distance metric = Chebyshev (max-axis |dx,dy,dz|)
    // not Euclidean length — fog shell is a CUBE expanding from the player,
    // matching cube-allocated LOD1 boundary, so forward and diagonal both
    // start fogging at the same axis-distance (no circular silhouette).
    let FOG_START = 1200.0;
    let FOG_END   = 4000.0;
    let d = in.worldPos - frame.camPos.xyz;
    let dist = max(abs(d.x), max(abs(d.y), abs(d.z)));
    let fogFactor = clamp((dist - FOG_START) / (FOG_END - FOG_START), 0.0, 1.0);
    color = mix(color, frame.fogColor_frame.xyz, fogFactor);

    if (albedo.a < 0.5) { discard; }
    return vec4<f32>(color, 1.0);
}
