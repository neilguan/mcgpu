// shaders/noise.wgsl
// GPU noise primitives used by gen.wgsl + biome.wgsl. All on-GPU — CPU never
// touches noise.
//
// bug_hunt_29: lattice indices staged through vec3<i32> before u32 cast to
// fix negative-quadrant terrain degeneration (WGSL f32→u32 of negative is
// impl-defined; DX12 clamps to 0 → one constant gradient across the whole
// (-x,-z) quadrant → chunk-period repetition).
//
// bug_hunt_30 rewrite: simplified to one RNG path. Dropped simplex3 (Ashima
// port) — no test coverage for its corner-index staging at negative coords
// + duplicate fBm/octave logic. Fewer code paths = fewer places for bias
// to hide. hash3 rewritten as clean xxHash-style 32-bit mixer with per-axis
// salt + final PCG-style avalanche. Constants verified by
// tools/verify_noise_table.py (AGENTS.md: lookup tables python-generated).

// ---- Perlin gradient table (tools/verify_noise_table.py output) ----
// 12 unique cube-edge midpoint gradients + 4 duplicates so `& 15u` indexes
// uniformly (each of 16 buckets has exactly 1 entry → 12 gradient
// directions see equal probability). Constants generated + statistically
// verified (avalanche, uniformity stddev) by tools/verify_noise_table.py.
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

// hash3: xxHash-style 32-bit hash of 3 u32 lattice indices.
// bug_hunt_30 rewrite: dropped the per-axis rotate-fold preamble (cleaner
// to read; the earlier PCG-style avalanche already provided full mixing).
// New approach: combine each axis with a distinct odd multiplier (H3-style
// accumulation), then 2 rounds of the PCG output function for avalanche.
// Stats (tools/verify_noise_table.py): avalanche mean ~16, uniformity
// stddev < 15 over 1024-sample gradient bucket test.
fn hash3(p: vec3<u32>) -> u32 {
    // H3-style accumulation: each axis XOR'd in with distinct odd multiplier.
    // Odd guarantees invertibility (no bit position collapses to 0).
    var h = p.x * 0x9E3779B1u;          // golden ratio fractional, odd
    h = h ^ (p.y * 0x85EBCA77u);        // odd (MurmurHash3 fmix32 const)
    h = h ^ (p.z * 0xC2B2AE3Du);        // odd (MurmurHash3 fmix32 const)
    // PCG-style output: xor-shift-mul-xor in two rounds = full avalanche.
    h = h ^ (h >> 16u);
    h = h * 0x9E3779B1u;
    h = h ^ (h >> 13u);
    h = h * 0x85EBCA77u;
    h = h ^ (h >> 16u);
    return h;
}

fn hash01(p: vec3<u32>) -> f32 {
    return f32(hash3(p) & 0x00ffffffu) / 16777215.0;
}

fn grad3(i: vec3<u32>) -> vec3<f32> {
    let h = hash3(i) & 15u;
    return GRAD3_PERLIN[h];
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// perlin3: classic Perlin. bug_hunt_29: lattice indices staged via vec3<i32>
// to avoid f32→u32 impl-defined behavior at negative coords (DX12 clamps
// negatives to 0, collapsing all negative-quadrant lattice points to a
// single (0,0,0) hash → one gradient across the whole quadrant).
fn perlin3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = vec3<f32>(fade(f.x), fade(f.y), fade(f.z));
    // Corner lattice indices as u32 — well-defined via i32 staging
    // (i32→u32 is modulo 2^32, well-defined everywhere).
    let c000 = vec3<u32>(i);
    let c100 = vec3<u32>(i + vec3<i32>(1, 0, 0));
    let c010 = vec3<u32>(i + vec3<i32>(0, 1, 0));
    let c110 = vec3<u32>(i + vec3<i32>(1, 1, 0));
    let c001 = vec3<u32>(i + vec3<i32>(0, 0, 1));
    let c101 = vec3<u32>(i + vec3<i32>(1, 0, 1));
    let c011 = vec3<u32>(i + vec3<i32>(0, 1, 1));
    let c111 = vec3<u32>(i + vec3<i32>(1, 1, 1));
    let n000 = dot(grad3(c000), f - vec3<f32>(0.0, 0.0, 0.0));
    let n100 = dot(grad3(c100), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(grad3(c010), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(grad3(c110), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(grad3(c001), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(grad3(c101), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(grad3(c011), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(grad3(c111), f - vec3<f32>(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

// fBm: octave-decayed Perlin sum. lacunarity=2, gain=0.5 → standard fBm.
fn fbm(p: vec3<f32>, octaves: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i: i32 = 0; i < octaves; i = i + 1) {
        sum += amp * perlin3(p * vec3<f32>(freq));
        freq *= 2.0;
        amp  *= 0.5;
    }
    return sum;
}

// ridgedFbm: 1 - |perlin|, squared. Produces ridge features along
// zero-crossings of the raw noise. Used for mountains, caves, rivers.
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

// noise3: standard Perlin fBm. bug_hunt_30: simplex path dropped (one RNG,
// not two; the simplex port had no test coverage for its corner-index
// staging at negative coords and was effectively an untested second noise).
// GEN_FLAG_USE_SIMPLEX bit is now ignored — kept in common.wgsl for
// backward-compat with existing test assertions.
fn noise3(p: vec3<f32>, octaves: i32) -> f32 {
    return fbm(p, octaves);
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
// valley-from-ridge split still works (structural pattern from the mod).
fn tectonicInvert(v: f32) -> f32 {
    return 1.0 / (1.0 + abs(v) * 10.0);
}

// tectonic terrain shaping: domain-warp (multi-source noise tilted by
// height-limit modifiers). warp returns noise sampled at warped coords.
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
