// shaders/noise.wgsl
// GPU noise primitives used by gen.wgsl + biome.wgsl. All on-GPU — CPU never
// touches noise. Ported from /mnt/c/stuff/mcgpu/shaders/gen_common.glsl +
// augmented with simplex3d + domain_warp.
//
// go-crazy feature #1: 3D simplex + ridged fbm + domain-warp noise.

// bug_hunt_28: hash3 had weak mixing. Three componentwise xor-shifts and a
// final `p.x ^ p.y*1973u ^ p.z*9277u` left visible period at noise lattice
// cell boundaries (chunks at world positions divisible by noise period
// showed identical terrain). Replaced with PCG-style hash: mix all 3
// components into a single u32 early, then run PCGHash32 for full avalanche.
fn hash3(p_in: vec3<u32>) -> u32 {
    // Mix each axis with distinct prime, rotate-fold so (x,0,0) ≠ nearby values.
    var x = p_in.x * 374761393u;
    var y = p_in.y * 668265263u;
    var z = p_in.z * 2147483647u;
    let yr = (y << 17u) | (y >> 15u);
    let zr = (z << 11u) | (z >> 21u);
    var h = x ^ yr ^ zr;
    // PCG output function: xor-shift-mul-xor for full avalanche.
    h = h ^ (h >> 16u);
    h = h * 2246822519u;
    h = h ^ (h >> 13u);
    h = h * 3266489917u;
    h = h ^ (h >> 16u);
    return h;
}

fn hash01(p: vec3<u32>) -> f32 {
    return f32(hash3(p) & 0x00ffffffu) / 16777215.0;
}

// bug_hunt_28: replaced 6 axis-aligned gradients with Perlin's canonical
// 16-direction gradient table (12 cube-edge midpoints + 4 duplicates so
// `h & 15u` maps uniformly). Old 6-grad set + h&15 produced axis-aligned
// bias visible as repeating lattice pattern on 2D slices (Y=0).
// Constants verified by tools/verify_noise_table.py (AGENTS.md mandate).
const GRAD3_PERLIN : array<vec3<f32>, 16> = array<vec3<f32>, 16>(
    vec3<f32>( 1.0,  1.0,  0.0),
    vec3<f32>(-1.0,  1.0,  0.0),
    vec3<f32>( 1.0, -1.0,  0.0),
    vec3<f32>(-1.0, -1.0,  0.0),
    vec3<f32>( 1.0,  0.0,  1.0),
    vec3<f32>(-1.0,  0.0,  1.0),
    vec3<f32>( 1.0,  0.0, -1.0),
    vec3<f32>(-1.0,  0.0, -1.0),
    vec3<f32>( 0.0,  1.0,  1.0),
    vec3<f32>( 0.0, -1.0,  1.0),
    vec3<f32>( 0.0,  1.0, -1.0),
    vec3<f32>( 0.0, -1.0, -1.0),
    // 4 duplicates (Perlin canonical fill for `h & 15u` uniformity).
    vec3<f32>( 1.0,  1.0,  0.0),
    vec3<f32>(-1.0,  1.0,  0.0),
    vec3<f32>( 0.0, -1.0,  1.0),
    vec3<f32>( 0.0, -1.0, -1.0),
);

fn grad3(i: vec3<u32>) -> vec3<f32> {
    let h = hash3(i) & 15u;
    return GRAD3_PERLIN[h];
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Perlin3 — ported verbatim from old impl's gen_common.glsl:32.
// bug_hunt_29: f32→u32 cast of negative floats is implementation-defined per
// WGSL spec (clamps to 0 on most backends). floor(p) at negative world coord
// produces negative f32 lattice cell origins; direct cast `vec3<u32>(i)`
// degenerated all negative-quadrant lattice points to (0,0,0), giving one
// constant gradient = visible chunk-period terrain repetition when player
// walked into (-x,-z) territory. Fix: stage through i32 (well-defined
// round-to-nearest, fits i32 for all realistic world coords) then i32→u32
// (well-defined modulo 2^32 wraparound). Hash stays unique per lattice cell.
fn perlin3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = vec3<f32>(fade(f.x), fade(f.y), fade(f.z));
    // Corner lattice indices as u32 — well-defined via i32 staging.
    let c000 = vec3<u32>(i + vec3<i32>(0,0,0));
    let c100 = vec3<u32>(i + vec3<i32>(1,0,0));
    let c010 = vec3<u32>(i + vec3<i32>(0,1,0));
    let c110 = vec3<u32>(i + vec3<i32>(1,1,0));
    let c001 = vec3<u32>(i + vec3<i32>(0,0,1));
    let c101 = vec3<u32>(i + vec3<i32>(1,0,1));
    let c011 = vec3<u32>(i + vec3<i32>(0,1,1));
    let c111 = vec3<u32>(i + vec3<i32>(1,1,1));
    let n000 = dot(grad3(c000), f - vec3<f32>(0.0,0.0,0.0));
    let n100 = dot(grad3(c100), f - vec3<f32>(1.0,0.0,0.0));
    let n010 = dot(grad3(c010), f - vec3<f32>(0.0,1.0,0.0));
    let n110 = dot(grad3(c110), f - vec3<f32>(1.0,1.0,0.0));
    let n001 = dot(grad3(c001), f - vec3<f32>(0.0,0.0,1.0));
    let n101 = dot(grad3(c101), f - vec3<f32>(1.0,0.0,1.0));
    let n011 = dot(grad3(c011), f - vec3<f32>(0.0,1.0,1.0));
    let n111 = dot(grad3(c111), f - vec3<f32>(1.0,1.0,1.0));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

// fBm with octave-by-octave frequency + amplitude decay.
fn fbm(p: vec3<f32>, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i: i32 = 0; i < octaves; i = i + 1) {
        sum += amp * perlin3(p * vec3<f32>(freq));
        freq *= lacunarity;
        amp  *= gain;
    }
    return sum;
}

fn ridgedFbm(p: vec3<f32>, octaves: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i: i32 = 0; i < octaves; i = i + 1) {
        let n = 1.0 - abs(perlin3(p * vec3<f32>(freq)));
        sum += amp * n * n;
        freq *= 2.0;
        amp  *= 0.5;
    }
    return sum;
}

// Simplex3D — Ashima/Gustavson reference impl ported to WGSL.
// Returns roughly [-1,1], same range as perlin3 (so callers can swap).
// Reference: Ashima Arts / Stefan Gustavson, "Simplex noise demystified".
// bug_hunt_29: lattice corner indices staged through i32 before u32 cast
// (see perlin3 comment) — fixes negative-coord terrain degeneration.
fn simplex3(v: vec3<f32>) -> f32 {
    let F3 = 0.333333333333f;  // 1/3
    let G3 = 0.166666666667f;  // 1/6
    let sF = vec3<f32>(
        floor(v.x + (v.x + v.y + v.z) / 3.0),
        floor(v.y + (v.x + v.y + v.z) / 3.0),
        floor(v.z + (v.x + v.y + v.z) / 3.0)
    );
    let s = vec3<i32>(sF);
    let x = v.x - (f32(s.x) + (f32(s.x) + f32(s.y) + f32(s.z)) / 3.0);
    let y = v.y - (f32(s.y) + (f32(s.x) + f32(s.y) + f32(s.z)) / 3.0);
    let z = v.z - (f32(s.z) + (f32(s.x) + f32(s.y) + f32(s.z)) / 3.0);
    let e = vec3<f32>(
        step(0.0, x - y),
        step(0.0, y - z),
        step(0.0, z - x)
    );
    let i1f = e.x * (1.0 - e.z);
    let i2f = (1.0 - e.x) * e.y;
    let i1 = vec3<i32>(vec3<f32>(i1f));
    let i2 = vec3<i32>(vec3<f32>(i2f));
    let x1 = x + i1f - 1.0 / 3.0;
    let y1 = y + i1f - 1.0 / 3.0;
    let z1 = z + i1f - 1.0 / 3.0;
    let x2 = x + i2f - 2.0 / 3.0;
    let y2 = y + i2f - 2.0 / 3.0;
    let z2 = z + i2f - 2.0 / 3.0;
    let x3 = x - 1.0;
    let y3 = y - 1.0;
    let z3 = z - 1.0;
    // Corner gradients via i32→u32 cast (well-defined for negative lattice).
    let grad0 = grad3(vec3<u32>(s));
    let grad1 = grad3(vec3<u32>(s + i1));
    let grad2 = grad3(vec3<u32>(s + i2));
    let grad3v = grad3(vec3<u32>(s + vec3<i32>(1,1,1)));
    let t0 = 0.6 - dot(vec3<f32>(x, y, z), vec3<f32>(x, y, z));
    let t1 = 0.6 - dot(vec3<f32>(x1, y1, z1), vec3<f32>(x1, y1, z1));
    let t2 = 0.6 - dot(vec3<f32>(x2, y2, z2), vec3<f32>(x2, y2, z2));
    let t3 = 0.6 - dot(vec3<f32>(x3, y3, z3), vec3<f32>(x3, y3, z3));
    let n0 = mix(
        0.0,
        dot(grad0, vec3<f32>(x, y, z)),
        clamp(select(t0, 0.0, t0 < 0.0), 0.0, 1.0)
    );
    let n1 = mix(
        0.0,
        dot(grad1, vec3<f32>(x1, y1, z1)),
        clamp(select(t1, 0.0, t1 < 0.0), 0.0, 1.0)
    );
    let n2 = mix(
        0.0,
        dot(grad2, vec3<f32>(x2, y2, z2)),
        clamp(select(t2, 0.0, t2 < 0.0), 0.0, 1.0)
    );
    let n3 = mix(
        0.0,
        dot(grad3v, vec3<f32>(x3, y3, z3)),
        clamp(select(t3, 0.0, t3 < 0.0), 0.0, 1.0)
    );
    return 32.0 * (n0 + n1 + n2 + n3);
}

// API selector: simplex if GEN_FLAG_USE_SIMPLEX set, else perlin.
fn noise3(p: vec3<f32>, octaves: i32) -> f32 {
    if ((frame.genFlags & GEN_FLAG_USE_SIMPLEX) != 0u) {
        // fBm built from simplex. since simplex_loops not factored in noise.wgsl
        // (would duplicate fBm's octave loop), inline here.
        var sum = 0.0;
        var amp = 0.5;
        var freq = 1.0;
        for (var i: i32 = 0; i < octaves; i = i + 1) {
            sum += amp * simplex3(p * vec3<f32>(freq));
            freq *= 2.0;
            amp  *= 0.5;
        }
        return sum;
    }
    return fbm(p, octaves, 2.0, 0.5);
}

// tectonic: Invert density function — ported from tectonic/.../Invert.java
// (transform(v) = 1.0 / v). The mod guards via numeric min/max projected to
// ±infinity when the input range straddles zero; here we instead bound input
// via abs() to stay WGSL-safe (no infinities on GPU, no div-by-zero UB).
// Returns [0,1]: peaks at 1 where v crosses zero, decays monotonically to 0
// as |v| grows. Use case: derive a "valley" channel from the SAME underlying
// noise source as ridges, with valleys forming along zero-crossings of the
// raw noise = the transition zone between "ridge" and "anti-ridge" regions.
// ponytail: bounded-inverse form, not literal 1/v — keeps WGSL finite + the
// valley-from-ridge split still works (which is the structural pattern from
// the mod). Upgrade: real 1/v with NaN/Inf passthrough if a future use case
// needs the mod's exact unbounded behavior.
fn tectonicInvert(v: f32) -> f32 {
    return 1.0 / (1.0 + abs(v) * 10.0);
}

// tectonic terrain shaping: domain-warp (multi-source noise tilted by height-limit
// modifiers). warp returns noise sampled at warped coords.
// ponytail: warp_amp + warp_freq hardcoded constants. Upgrade: parametrize
// via FrameUbo if it affects visible terrain under visual diff.
fn domainWarp(p: vec3<f32>, octaves: i32, warp_amp: f32, warp_freq: f32) -> f32 {
    let warp = vec3<f32>(
        noise3(p * vec3<f32>(warp_freq) + vec3<f32>(0.0, 0.0, 0.0), 2),
        noise3(p * vec3<f32>(warp_freq) + vec3<f32>(31.0, 17.0, 0.0), 2),
        noise3(p * vec3<f32>(warp_freq) + vec3<f32>(0.0, 0.0, 113.0), 2)
    );
    return noise3(p + warp_amp * warp, octaves);
}
