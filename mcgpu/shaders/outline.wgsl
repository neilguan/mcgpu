// shaders/outline.wgsl
// Block-selection wireframe (MC-vanilla "this is the block you're looking at"
// outline). 12 cube edges drawn as line-list = 24 verts. Vertex shader emits
// cube corners procedurally from `@builtin(vertex_index)`; no vertex buffer.
//
// Position source: frame.selX/selY/selZ in FrameUbo (engine writes the integer
// floor of the raycast hit each frame). NaN in selX means "no selection" — all
// verts are clipped offscreen so nothing is drawn. Inflates the cube by
// INFLATE on every axis so the edges sit just outside the targeted block
// surface, sidestepping z-fighting against the world geometry.
//
// Bound pipelines reuse pipelineLayoutRender (bgLayout0Render + bgLayout1) so
// the same bgRender-bindgroup1 binding used by the world render pass also
// satisfies the outline pipeline. Outline only reads FrameUbo (group 1).

// 12 edges of unit cube. Each consecutive pair is one line segment's
// start/end corner. 24 entries == 12 edges * 2 end-points.
// Corner index bit layout: bit0 = x (0/1), bit1 = y (0/1), bit2 = z (0/1).
const EDGE_TABLE = array<u32, 24>(
    // bottom rim  (y=0 plane, 4 edges along +z and +x alternately)
    0u, 1u,  1u, 3u,  3u, 2u,  2u, 0u,
    // top rim     (y=1 plane, 4 edges)
    4u, 5u,  5u, 7u,  7u, 6u,  6u, 4u,
    // verticals   (4 edges connecting bottom and top)
    0u, 4u,  1u, 5u,  2u, 6u,  3u, 7u,
);

fn cornerOf(i: u32) -> vec3<f32> {
    let x = f32(i & 1u);
    let y = f32((i >> 1u) & 1u);
    let z = f32((i >> 2u) & 1u);
    return vec3<f32>(x, y, z);
}

struct OutlineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> OutlineVsOut {
    var out: OutlineVsOut;
    // No selection → sentinel sentinel pushes verts to 1e9 on every axis,
    // far outside clip volume (far=4000) → NDC z > 1 → rasterizer clips.
    // ponytail: WGSL has no isnan() builtin, so use a finite sentinel value
    // selected to be unreachable by any valid world coord.
    if (frame.selX >= 1.0e8) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 1.0e9, 1.0);
        return out;
    }
    let cornerIdx = EDGE_TABLE[vi];
    let c = cornerOf(cornerIdx);
    // Inflation: edges <= INFLATE inside the cube shell to remain visible
    // against the matching block face; or push them outside. Vanilla MC pushes
    // ~0.002 outside. We pick 0.002 outward by sign(c - 0.5) — equivalent to a
    // cube scale of (1 + 2*INFLATE) anchored at block center.
    const INFLATE: f32 = 0.002;
    let dir = sign(c - vec3<f32>(0.5));
    let p = vec3<f32>(frame.selX, frame.selY, frame.selZ)
          + c + dir * vec3<f32>(INFLATE);
    out.clip_pos = frame.viewProj * vec4<f32>(p, 1.0);
    return out;
}

@fragment
fn fs(_in: OutlineVsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);  // MC vanilla: pure black wireframe.
}
