// shaders/mesh.wgsl
// Greedy mesher. bug_hunt_47: rewrite of old per-face mesher (6 verts/face).
// Classic 0fps algorithm: build per-slice mask of exposed faces, greedily
// merge coplanar adjacent same-block faces into single quads.
//
// Reduction: plains/ocean floor 256 faces → 1 quad (256x). Dense terrain ~10x.
// Allowed MAX_VERTS_PER_CHUNK drop 16384 → 4096 (4x pool headroom).
//
// Dispatch: one workgroup per chunk, lid.x=face (0..5), lid.y=slice (0..15).
// lid.x=6..15 idle (10/16 threads). Single-thread merge per (face,slice):
// 96 active threads × ~256 ops = 24K ops/chunk ≈ 25μs.
//
// AO preserved via per-corner reads from AO_OFFSETS table, indexed by the
// cell that owns each corner (adjusted for merged rect extent).
//
// Ported from /mnt/c/stuff/mcgpu/shaders/mesh.comp.glsl. Adapted to greedy
// pattern from 0fps greedy-meshing article (mikeryan / Roblox).

const FACE_DIR : array<vec3<i32>, 6> = array<vec3<i32>, 6>(
    vec3<i32>(1,0,0),  vec3<i32>(-1,0,0),
    vec3<i32>(0,1,0),  vec3<i32>(0,-1,0),
    vec3<i32>(0,0,1),  vec3<i32>(0,0,-1),
);

// FACE_CORNERS[f*4+c]: 4 corner offsets (CCW from outside) for face f.
// Voxel at lp occupies [lp, lp+1]^3. Face-axis: +face→1, -face→0.
// Winding: cross(c1-c0, c2-c0) points outward.
const FACE_CORNERS : array<vec3<i32>, 24> = array<vec3<i32>, 24>(
    vec3<i32>(1,0,0), vec3<i32>(1,1,0), vec3<i32>(1,1,1), vec3<i32>(1,0,1),
    vec3<i32>(0,0,0), vec3<i32>(0,0,1), vec3<i32>(0,1,1), vec3<i32>(0,1,0),
    vec3<i32>(0,1,0), vec3<i32>(0,1,1), vec3<i32>(1,1,1), vec3<i32>(1,1,0),
    vec3<i32>(0,0,0), vec3<i32>(1,0,0), vec3<i32>(1,0,1), vec3<i32>(0,0,1),
    vec3<i32>(0,0,1), vec3<i32>(1,0,1), vec3<i32>(1,1,1), vec3<i32>(0,1,1),
    vec3<i32>(0,0,0), vec3<i32>(0,1,0), vec3<i32>(1,1,0), vec3<i32>(1,0,0),
);

// AO_OFFSETS[f*12 + c*3 + k]: 6 faces × 4 corners × 3 occluder offsets.
// Same as old mesher — preserved for per-corner AO on merged quads.
const AO_OFFSETS : array<vec3<i32>, 72> = array<vec3<i32>, 72>(
    vec3<i32>(1,-1,-1), vec3<i32>(1,-1,0), vec3<i32>(1,0,-1),
    vec3<i32>(1,0,-1),  vec3<i32>(1,1,-1), vec3<i32>(1,1,0),
    vec3<i32>(1,0,1),   vec3<i32>(1,1,0),  vec3<i32>(1,1,1),
    vec3<i32>(1,-1,0),  vec3<i32>(1,-1,1), vec3<i32>(1,0,1),
    vec3<i32>(-1,-1,-1), vec3<i32>(-1,-1,0), vec3<i32>(-1,0,-1),
    vec3<i32>(-1,-1,0), vec3<i32>(-1,-1,1), vec3<i32>(-1,0,1),
    vec3<i32>(-1,0,1),  vec3<i32>(-1,1,0),  vec3<i32>(-1,1,1),
    vec3<i32>(-1,0,-1), vec3<i32>(-1,1,-1), vec3<i32>(-1,1,0),
    vec3<i32>(-1,1,-1), vec3<i32>(-1,1,0),  vec3<i32>(0,1,-1),
    vec3<i32>(-1,1,0),  vec3<i32>(-1,1,1),  vec3<i32>(0,1,1),
    vec3<i32>(0,1,1),   vec3<i32>(1,1,0),   vec3<i32>(1,1,1),
    vec3<i32>(0,1,-1),  vec3<i32>(1,1,-1),  vec3<i32>(1,1,0),
    vec3<i32>(-1,-1,-1), vec3<i32>(-1,-1,0), vec3<i32>(0,-1,-1),
    vec3<i32>(0,-1,-1), vec3<i32>(1,-1,-1), vec3<i32>(1,-1,0),
    vec3<i32>(0,-1,1),  vec3<i32>(1,-1,0),  vec3<i32>(1,-1,1),
    vec3<i32>(-1,-1,0), vec3<i32>(-1,-1,1), vec3<i32>(0,-1,1),
    vec3<i32>(-1,-1,1), vec3<i32>(-1,0,1),  vec3<i32>(0,-1,1),
    vec3<i32>(0,-1,1),  vec3<i32>(1,-1,1), vec3<i32>(1,0,1),
    vec3<i32>(0,1,1),   vec3<i32>(1,0,1),   vec3<i32>(1,1,1),
    vec3<i32>(-1,0,1),  vec3<i32>(-1,1,1),  vec3<i32>(0,1,1),
    vec3<i32>(-1,-1,-1), vec3<i32>(-1,0,-1), vec3<i32>(0,-1,-1),
    vec3<i32>(-1,0,-1), vec3<i32>(-1,1,-1), vec3<i32>(0,1,-1),
    vec3<i32>(0,1,-1),  vec3<i32>(1,0,-1),  vec3<i32>(1,1,-1),
    vec3<i32>(0,-1,-1), vec3<i32>(1,-1,-1), vec3<i32>(1,0,-1),
);

// Per-face UV: 6 faces × 4 corners = 24 entries.
const FACE_UV : array<vec2<f32>, 24> = array<vec2<f32>, 24>(
    // +X
    vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0),
    // -X
    vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 0.0),
    // +Y
    vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.0, 0.0),
    // -Y
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    // +Z
    vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 0.0),
    // -Z
    vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0)
);

// Axis 0=X, 1=Y, 2=Z. For face f: axis = f/2, dir_sign = +1 if f even else -1.
// Map (slice ly, plane u, plane v) → voxel coord, considering axis alignment:
//   axis=0: voxel = (ly, u, v)        // Y=u, Z=v
//   axis=1: voxel = (u, ly, v)        // X=u, Z=v
//   axis=2: voxel = (u, v, ly)        // X=u, Y=v
fn axisVoxelCoord(axis: u32, ly: u32, u: u32, v: u32) -> vec3<u32> {
    if (axis == 0u) { return vec3<u32>(ly, u, v); }
    if (axis == 1u) { return vec3<u32>(u, ly, v); }
    return vec3<u32>(u, v, ly);
}

// Projection of FACE_CORNERS[f*4+c] onto (u_along, v_along, face_along).
// For axis=0: (u_along=Y, v_along=Z, face_along=X=offset.x).
// For axis=1: (u_along=X, v_along=Z, face_along=Y=offset.y).
// For axis=2: (u_along=X, v_along=Y, face_along=Z=offset.z).
// Returns vec3: (face_along, u_along, v_along).
fn projectCorner(axis: u32, c: vec3<i32>) -> vec3<i32> {
    if (axis == 0u) { return vec3<i32>(c.x, c.y, c.z); }
    if (axis == 1u) { return vec3<i32>(c.y, c.x, c.z); }
    return vec3<i32>(c.z, c.x, c.y);
}

// Same projection for AO_OFFSETS (which were authored in (x, y, z) but
// need to be re-projected to the face's (u, v) plane for sampling).
fn projectOffset(axis: u32, c: vec3<i32>) -> vec3<i32> {
    if (axis == 0u) { return vec3<i32>(c.x, c.y, c.z); }
    if (axis == 1u) { return vec3<i32>(c.y, c.x, c.z); }
    return vec3<i32>(c.z, c.x, c.y);
}

fn sampleVoxelOrNeighbor(ci: ChunkInfo, lp: vec3<i32>, offset: vec3<i32>) -> u32 {
    let q = lp + offset;
    let x_oob = q.x < 0 || q.x >= i32(CHUNK_DIM);
    let y_oob = q.y < 0 || q.y >= i32(CHUNK_DIM);
    let z_oob = q.z < 0 || q.z >= i32(CHUNK_DIM);
    var num_oob: i32 = 0;
    if (x_oob) { num_oob = num_oob + 1; }
    if (y_oob) { num_oob = num_oob + 1; }
    if (z_oob) { num_oob = num_oob + 1; }

    if (num_oob == 0) {
        return readVoxel(ci.slot, vec3<u32>(q));
    }
    if (num_oob > 1) {
        return BLOCK_AIR;
    }

    var face: u32 = 6u;
    var local = q;
    if (x_oob) {
        if (q.x >= i32(CHUNK_DIM)) { face = 0u; local.x = 0; }
        else                       { face = 1u; local.x = i32(CHUNK_DIM) - 1; }
    } else if (y_oob) {
        if (q.y >= i32(CHUNK_DIM)) { face = 2u; local.y = 0; }
        else                       { face = 3u; local.y = i32(CHUNK_DIM) - 1; }
    } else {
        if (q.z >= i32(CHUNK_DIM)) { face = 4u; local.z = 0; }
        else                       { face = 5u; local.z = i32(CHUNK_DIM) - 1; }
    }

    var neighborHandle: u32;
    if (face == 0u)       { neighborHandle = ci.neighbors_posX; }
    else if (face == 1u)   { neighborHandle = ci.neighbors_negX; }
    else if (face == 2u)   { neighborHandle = ci.neighbors_posY; }
    else if (face == 3u)   { neighborHandle = ci.neighbors_negY; }
    else if (face == 4u)   { neighborHandle = ci.neighbors_posZ; }
    else                  { neighborHandle = ci.neighbors_negZ; }
    if (neighborHandle == 0xFFFFFFFFu) { return BLOCK_AIR; }

    let nc = chunkTable.chunks[neighborHandle];
    if (nc.state < CS_GENERATED) { return BLOCK_AIR; }

    let cx = clamp(local.x, 0, i32(CHUNK_DIM) - 1);
    let cy = clamp(local.y, 0, i32(CHUNK_DIM) - 1);
    let cz = clamp(local.z, 0, i32(CHUNK_DIM) - 1);
    return readVoxel(nc.slot, vec3<u32>(u32(cx), u32(cy), u32(cz)));
}

fn cornerAO(s1: u32, s2: u32, corner: u32) -> u32 {
    let s1b = s1 != BLOCK_AIR;
    let s2b = s2 != BLOCK_AIR;
    let cb  = corner != BLOCK_AIR;
    if (s1b && s2b) { return 0u; }
    return 3u - (u32(s1b) + u32(s2b) + u32(cb));
}

fn packVertex(world_pos: vec3<i32>, uv: vec2<f32>, face: u32, ao: u32, blockId: u32) -> ChunkVertex {
    var v: ChunkVertex;
    v.x = world_pos.x;
    v.y = world_pos.y;
    v.z = world_pos.z;
    // bug_hunt_50: UV was u8 (max 1.0) — wraps greedy-mesh UV>1 via &0xFF
    // → all corners stored ~1.0 → atlas sample stretched one tile across whole
    // merged rect (the "textures stretched along faces" symptom).
    // Fix: bump to u16 (max 256.0). Greedy rects span 0..CHUNK_DIM=16 cells
    // → uv <= 16 ≤ 256 fits with 12 bits precision per axis. Scale by 256
    // (one atlas tile per UV-unit); step = 1/256. Frag fract() wraps per-block.
    v.packed_uv_face =
        (u32(uv.x * 256.0) & 0xFFFFu)
      | ((u32(uv.y * 256.0) & 0xFFFFu) << 16u);
    // bug_hunt_50: face/ao/blockId moved out of packed_uv_face into `light`
    // field's upper bits. Skylight uses low 4 bits only — 28 bits free.
    // Layout: sky:4 | face:3 | ao:4 | blockId:8 | reserved:13.
    v.light =
        (15u)                            // skylight 0..15 (full bright until sky pass)
      | ((face    & 0x7u)  << 4u)
      | ((ao      & 0xFu)  << 7u)
      | ((blockId & 0xFFu) << 11u);
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    // bug_hunt_47: lid.x = face direction (0..5), lid.y = slice along face
    // axis (0..15). lid.x = 6..15 idle (10/16 threads underuse). 96 threads
    // active per workgroup; each handles one (face, slice) pair end-to-end.
    if (local.x >= 6u) { return; }
    if (local.z != 0u) { return; }  // workgroup_size is 16x16x1; never get z!=0, but be safe

    let f = local.x;
    let ly = local.y;

    let chunkIdx = chunkJobs.chunkHandles[group.x];
    if (chunkIdx >= MAX_CHUNKS) { return; }
    let ci = chunkTable.chunks[chunkIdx];
    if (ci.state != CS_GENERATED && ci.state != CS_DIRTY && ci.state != CS_MESHING) { return; }

    let slot = ci.slot;
    let chunkCoord = vec3<i32>(ci.coordX, ci.coordY, ci.coordZ);
    let worldBase = chunkCoord * vec3<i32>(i32(CHUNK_DIM));
    let worldScale: i32 = 1;  // ponytail: detailLevel not read on GPU, always 1
    let cornerScale = worldScale;

    let axis = f / 2u;
    let face_dir = FACE_DIR[f];

    // Per-thread mask: 16x16 cells. mask[idx] = blockId if exposed, 0 if hidden.
    // merged[idx] = 1 if cell consumed by a previous merge (kill scan).
    var mask: array<u32, 256>;
    var merged: array<bool, 256>;
    for (var i: u32 = 0u; i < 256u; i = i + 1u) {
        mask[i] = 0u;
        merged[i] = false;
    }

    // ---- Phase 1: build mask ----
    // For each (u, v) in the 16x16 plane perpendicular to face axis:
    //   voxel at (axis=ly, u_axis=u, v_axis=v) ← here
    //   neighbor at +face_dir from here ← neighbor
    //   mask cell = here if here!=AIR and neighbor==AIR, else 0.
    for (var u: u32 = 0u; u < CHUNK_DIM; u = u + 1u) {
        for (var v: u32 = 0u; v < CHUNK_DIM; v = v + 1u) {
            let idx = v * CHUNK_DIM + u;
            let voxelCoord = axisVoxelCoord(axis, ly, u, v);
            let lp = vec3<i32>(i32(voxelCoord.x), i32(voxelCoord.y), i32(voxelCoord.z));
            let here = readVoxel(slot, voxelCoord);
            let neighbor = sampleVoxelOrNeighbor(ci, lp, face_dir);
            if (here != BLOCK_AIR && neighbor == BLOCK_AIR) {
                mask[idx] = here;
            }
        }
    }

    // ---- Phase 2: greedy merge ----
    // Scan 16x16 mask in row-major (v then u). For each unmerged cell:
    //   expand horizontally (along u) as far as neighbors match,
    //   then vertically (along v) as far as full row matches,
    //   mark all consumed cells, emit one quad (6 verts = 2 tris).
    for (var v0: u32 = 0u; v0 < CHUNK_DIM; v0 = v0 + 1u) {
        var u0: u32 = 0u;
        while (u0 < CHUNK_DIM) {
            let startIdx = v0 * CHUNK_DIM + u0;
            if (merged[startIdx] || mask[startIdx] == 0u) {
                u0 = u0 + 1u;
                continue;
            }
            let blockId = mask[startIdx];

            // Expand along u (width).
            var w: u32 = 1u;
            while (u0 + w < CHUNK_DIM) {
                let idx = v0 * CHUNK_DIM + (u0 + w);
                if (mask[idx] != blockId || merged[idx]) { break; }
                w = w + 1u;
            }

            // Expand along v (height): entire u0..u0+w-1 strip must match.
            var h: u32 = 1u;
            var ok: bool = true;
            while (v0 + h < CHUNK_DIM && ok) {
                for (var ww: u32 = 0u; ww < w; ww = ww + 1u) {
                    let idx = (v0 + h) * CHUNK_DIM + (u0 + ww);
                    if (mask[idx] != blockId || merged[idx]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) { h = h + 1u; }
            }

            // Mark consumed.
            for (var hh: u32 = 0u; hh < h; hh = hh + 1u) {
                for (var ww: u32 = 0u; ww < w; ww = ww + 1u) {
                    let idx = (v0 + hh) * CHUNK_DIM + (u0 + ww);
                    merged[idx] = true;
                }
            }

            // ---- Emit quad (6 verts) ----
            // 4 corners of merged rect in (u, v)-plane:
            //   corner 0: (u0,     v0)
            //   corner 1: (u0 + w, v0)
            //   corner 2: (u0 + w, v0 + h)
            //   corner 3: (u0,     v0 + h)
            // FACE_CORNERS offsets are voxel-relative: lp + offset gives world
            // corner position (in voxel units, scaled by worldScale).
            // For merged rect: pick the cell whose FACE_CORNERS yield the
            // correct corner positions.
            //   - corner 0 uses cell (u0, v0) with FACE_CORNERS[c]
            //   - corner 1 uses cell (u0+w-1, v0) (so +1 u offset reaches u0+w)
            //   - corner 2 uses cell (u0+w-1, v0+h-1)
            //   - corner 3 uses cell (u0, v0+h-1)
            //
            // bug_hunt_48: FACE_CORNERS table assigns c1 to +v-direction
            // (axisVoxelCoord's v-axis) instead of +u on faces {1, 2, 5}
            // (-X, +Y, -Z). Without swap: cell_u[c1]=u0+w-1 advances mask's
            // u-axis, but FACE_CORNERS adds +1 to v-axis → corners escape the
            // rect bounds, faces render with skewed vertices.
            // Fix: on swap faces, swap cell_u/cell_v roles so rect's w-extent
            // (in mask u-direction) is assigned to the face corner index that
            // actually steps in mask's u-direction (which is c3, not c1, on
            // these faces).
            // Verified by tools/verify_greedy_rect.py + tests/mesh.test.ts.
            let swap_uv = (f == 1u || f == 2u || f == 5u);
            var cell_u: array<u32, 4> = array<u32, 4>(u0, u0 + w - 1u, u0 + w - 1u, u0);
            var cell_v: array<u32, 4> = array<u32, 4>(v0, v0, v0 + h - 1u, v0 + h - 1u);
            if (swap_uv) {
                cell_u = array<u32, 4>(u0, u0, u0 + w - 1u, u0 + w - 1u);
                cell_v = array<u32, 4>(v0, v0 + h - 1u, v0 + h - 1u, v0);
            }

            let ao_base = (f * 4u) * 3u;
            var corners: array<ChunkVertex, 4>;
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let cu = cell_u[c];
                let cv = cell_v[c];
                // Cell that owns this corner.
                let cellVoxelCoord = axisVoxelCoord(axis, ly, cu, cv);
                let lp_corner = vec3<i32>(i32(cellVoxelCoord.x), i32(cellVoxelCoord.y), i32(cellVoxelCoord.z));

                // bug_hunt_49: AO_OFFSETS are cube offsets in (x,y,z) space,
                // same as lp_corner. Old mesher added them directly. Greedy
                // refactor mistakenly wrapped with projectOffset() → shuffled
                // components → sampled wrong cubes → garbage AO. Drop projection.
                let ao_off0 = AO_OFFSETS[ao_base + c * 3u + 0u];
                let ao_off1 = AO_OFFSETS[ao_base + c * 3u + 1u];
                let ao_off2 = AO_OFFSETS[ao_base + c * 3u + 2u];
                let s1 = sampleVoxelOrNeighbor(ci, lp_corner, ao_off0);
                let s2 = sampleVoxelOrNeighbor(ci, lp_corner, ao_off1);
                let ccv = sampleVoxelOrNeighbor(ci, lp_corner, ao_off2);
                let ao = cornerAO(s1, s2, ccv);

                // World position: lp_corner + FACE_CORNERS offset, in world.
                let corner_off = FACE_CORNERS[f * 4u + c];
                let wpos = worldBase + lp_corner * vec3<i32>(worldScale)
                         + vec3<i32>(cornerScale) * corner_off;

                // bug_hunt_49: UV scaled by rect (w, h) so fract() in frag
                // shader gives per-block tiling. FACE_UV table indexed to pick
                // which corner gets uv=(0,0) vs (w,0) etc — same CCW convention
                // as FACE_CORNERS so UVs align with geometry (no mirrored tex).
                // For non-swap faces: c1,c2 step +u (w-extent), c2,c3 step +v.
                // For swap faces {1,2,5}: c1,c2 step +v (h-extent), c2,c3 step +u.
                let base_uv = FACE_UV[f * 4u + c];
                var su: f32 = 1.0;  // scalar on u-component of UV
                var sv: f32 = 1.0;  // scalar on v-component of UV
                if (swap_uv) {
                    // c1 moves in v-axis of mask (h), c3 moves in u-axis (w).
                    // UV u-component tied to c3-direction (w), v to c1 (h).
                    su = f32(w);
                    sv = f32(h);
                } else {
                    su = f32(w);
                    sv = f32(h);
                }
                let uv = vec2<f32>(base_uv.x * su, base_uv.y * sv);
                corners[c] = packVertex(wpos, uv, f, ao, blockId);
            }

            // AtomicAdd 6 verts (2 tris).
            let prevVerts = atomicAdd(&chunkVertexCounts[chunkIdx], 6u);
            if (prevVerts + 6u > MAX_VERTS_PER_CHUNK) {
                // Budget exceeded — silently skip remaining quads in this rect.
                // Worst-case chunks (dense cliffs) may have visible holes —
                // acceptable trade for 4x pool headroom. Upgrade path: dynamic
                // vertex compaction (scan + scatter into SSBO) eliminates cap.
                u0 = u0 + w;
                continue;
            }
            let baseVertIdx = ci.vertexOffset + prevVerts;
            vertexSSBO[baseVertIdx + 0u] = corners[0];
            vertexSSBO[baseVertIdx + 1u] = corners[1];
            vertexSSBO[baseVertIdx + 2u] = corners[2];
            vertexSSBO[baseVertIdx + 3u] = corners[0];
            vertexSSBO[baseVertIdx + 4u] = corners[2];
            vertexSSBO[baseVertIdx + 5u] = corners[3];

            u0 = u0 + w;
        }
    }

    // Set state CS_MESHED — only thread for (face=0, slice=0) writes it.
    // End of compute pass = implicit barrier before finalize pass runs.
    if (local.x == 0u && local.y == 0u) {
        chunkTable.chunks[chunkIdx].state = CS_MESHED;
    }
}
