#!/usr/bin/env python3
"""verify_continent_bands.py

Derive continent-band classification + cave cheese constants for gen.wgsl.

Per AGENTS.md mandate: numeric tables Python-generated + cross-language tested.

Borrowed structural patterns from tectonic mod:
  - raw_continents.json: continent noise clamped + offset → classification value
    in [-1, 2]. We use raw perlin3 in [-1, 1] and split into 4 bands.
  - terrain_spline/offset/continents.json: per-band surface offset (deep_ocean
    floor, ocean floor, land base, mountain multiplier). We pin
    surfaceHeight to fixed offsets per band rather than encoding the full
    500-line spline tree.
  - cave/cheese.json: 3D cave_cheese noise threshold. xz_scale=1, y_scale=2/3.
    cheese_additive=0.27 shifts baseline so cave region = noise < -0.18.
  - mountain_ridges/weathering.json: weathering only applies in mountain band
    (continent noise > land threshold). Spline shape 0..1 from |weathering_noise|.

Run: python3 tools/verify_continent_bands.py
"""
import numpy as np


# ---- continent banding ----
# 4-band classification from one perlin3 sample. Sample at half the CONT_FREQ
# so the band boundaries are smoother than the surfaceHeight-cont source.
CONTINENT_FREQ = 0.00500 * 0.5  # = 0.0025; half CONT_FREQ → 400-block cycle

# Band thresholds on raw perlin3 output (-1 .. +1).
# vanilla tectonic raw_continents clamps to [-1, 2]; we use [-1, +1] per perlin3.
# Bands map to:
#   < -0.5          → DEEP_OCEAN  (surface = SEA_LEVEL + DEEP_OCEAN_FLOOR)
#   -0.5 .. +0.2   → OCEAN       (surface = SEA_LEVEL + OCEAN_FLOOR)
#   +0.2 .. +0.7   → LAND        (surface = 6-source sum)
#   >= +0.7         → MOUNTAIN   (surface = 6-source sum * MOUNT_MULT)
CONTINENT_DEEP_OCEAN_T = -0.5
CONTINENT_OCEAN_T      = 0.2
CONTINENT_LAND_T       = 0.7

SEA_LEVEL = 62
# Ocean floors pin below sea level. Negative offset = surface sits below water.
CONTINENT_OCEAN_FLOOR       = -8    # depth of ocean floor below sea level
CONTINENT_DEEP_OCEAN_FLOOR  = -32   # depth of deep-ocean floor below sea level
CONTINENT_MOUNT_MULT        = 1.5   # mountain band scales surface sources up

# Band enum (must match gen.wgsl comments).
BAND_DEEP_OCEAN = 0
BAND_OCEAN      = 1
BAND_LAND       = 2
BAND_MOUNTAIN   = 3

# Width (in continent-noise units) of the transition zone between adjacent
# bands. Smoothstep blends band surfaces across [T-W, T+W] → no hard cliff at
# boundary. Keep W << |band gap| so blend is local; 0.05 → 5% of noise range.
BAND_BLEND_WIDTH = 0.05


def continent_band(c: float) -> int:
    if c < CONTINENT_DEEP_OCEAN_T:
        return BAND_DEEP_OCEAN
    if c < CONTINENT_OCEAN_T:
        return BAND_OCEAN
    if c < CONTINENT_LAND_T:
        return BAND_LAND
    return BAND_MOUNTAIN


def band_blend_weights(c: float, W: float = BAND_BLEND_WIDTH) -> tuple[float, float, float, float]:
    """Smoothstep weights for each band based on continent noise value.

    Returns (w_deep_ocean, w_ocean, w_land, w_mountain). Sum to 1. Each transition
    zone [T-W, T+W] uses smoothstep — no hard cliff at band boundary.
    """
    t1, t2, t3 = CONTINENT_DEEP_OCEAN_T, CONTINENT_OCEAN_T, CONTINENT_LAND_T
    s1 = np.clip((c - (t1 - W)) / (2 * W), 0.0, 1.0)
    s1 = s1 * s1 * (3.0 - 2.0 * s1)  # smoothstep
    s2 = np.clip((c - (t2 - W)) / (2 * W), 0.0, 1.0)
    s2 = s2 * s2 * (3.0 - 2.0 * s2)
    s3 = np.clip((c - (t3 - W)) / (2 * W), 0.0, 1.0)
    s3 = s3 * s3 * (3.0 - 2.0 * s3)
    w_deep  = 1.0 - s1
    w_ocean = s1 - s2
    w_land  = s2 - s3
    w_mount = s3
    # Clamp negatives (smoothstep doesn't go negative but FP drift guard).
    w_deep, w_ocean, w_land, w_mount = (max(0.0, w) for w in (w_deep, w_ocean, w_land, w_mount))
    return w_deep, w_ocean, w_land, w_mount


def blended_surface(c: float, source_sum: float) -> float:
    """Weighted blend of all 4 band surfaces. Smoothstep avoids cliff edges."""
    wd, wo, wl, wm = band_blend_weights(c)
    s_deep  = SEA_LEVEL + CONTINENT_DEEP_OCEAN_FLOOR
    s_ocean = SEA_LEVEL + CONTINENT_OCEAN_FLOOR
    s_land  = source_sum  # TECTONIC_BASE_SURFACE = 0
    s_mount = source_sum * CONTINENT_MOUNT_MULT
    return wd * s_deep + wo * s_ocean + wl * s_land + wm * s_mount


# ---- 3D cheese cave carve ----
# tectonic: cave/cheese.json. noise(carve_cheese, xz=1, y=0.666) + 0.27
# (cheese_additive), clamped to [-1, 1]. Cave region = noise + additive < 0
# in vanilla density terms. For our heightmap path, carve when
# noise + additive < CHEESE_THRESH.
# bug_hunt_40: was CHEESE_THRESH=-0.18 → perlin3 < -0.45 = 25% of voxels carve
# → underground Swiss cheese. Tightened to -0.55 (perlin3 < -0.82 = ~5% of
# voxels) so caves are concentrated pockets, not pervasive. Also bumped
# CHEESE_MIN_DEPTH 24→32 so surface crust is a proper 33-block deep solid
# layer (grass + 3 dirt + 29 stone) before any cheese carve fires.
CHEESE_FREQ    = 0.025   # 40-block cycle; same family as worm-tunnel
CHEESE_Y_SCALE = 0.666   # tectonic cave/cheese.json y_scale=2/3 (squash vertical)
CHEESE_ADDITIVE = 0.27   # tectonic __constants/cave/cheese_additive.json
CHEESE_THRESH  = -0.55   # carve thresh (post-additive); tightened from -0.18

# Cave cheese carve only below surface-stable depth (avoid Swiss-cheese plains).
CHEESE_MIN_DEPTH = 32    # blocks below surface before cheese carve applies


# ---- mountain weathering ----
# tectonic: mountain_ridges/weathering.json. spline(|weathering_noise|) clamped
# [0,1]; result subtracted from mountain ridge amplitude (1 - weathering).
# We apply post-band: only in MOUNTAIN band, subtract (weathering * MULT) from
# surfaceHeight to cut peaks into rolling highlands.
WEATHERING_FREQ  = 0.025   # tectonic mountain_ridges/weathering xz_scale=2.5/100
WEATHERING_MULT  = 20.0   # max subtract from surfaceHeight when |n| → 1
WEATHERING_THRESH = 0.025  # spline threshold below which weathering = 0


def weathering_offset(c: float, mountain_band: bool) -> float:
    """Return -surfaceHeight delta (negative = subtract from surface)."""
    if not mountain_band:
        return 0.0
    # spline(|c|): 0 at 0.025 → 1 at 1.0 (clamp).
    n = abs(c)
    if n < WEATHERING_THRESH:
        return 0.0
    # Linear ramp [0.025, 1.0] → [0, 1]. Mirrors tectonic spline point shape.
    spline = np.clip((n - WEATHERING_THRESH) / (1.0 - WEATHERING_THRESH), 0.0, 1.0)
    return -spline * WEATHERING_MULT


def render_wgsl() -> str:
    lines = [
        "// Auto-generated by tools/verify_continent_bands.py — do NOT hand-edit.",
        "// tectonic: continent-band classification + 3D cheese cave carve +",
        "// mountain weathering. Structural pattern borrowed from tectonic mod",
        "// (raw_continents.json, terrain_spline/offset/continents.json,",
        "// cave/cheese.json, mountain_ridges/weathering.json).",
        f"const CONTINENT_FREQ           : f32 = {CONTINENT_FREQ:.6f};",
        f"const CONTINENT_DEEP_OCEAN_T   : f32 = {CONTINENT_DEEP_OCEAN_T:.3f};",
        f"const CONTINENT_OCEAN_T        : f32 = {CONTINENT_OCEAN_T:.3f};",
        f"const CONTINENT_LAND_T         : f32 = {CONTINENT_LAND_T:.3f};",
        f"const CONTINENT_OCEAN_FLOOR    : i32 = {CONTINENT_OCEAN_FLOOR};",
        f"const CONTINENT_DEEP_OCEAN_FLOOR: i32 = {CONTINENT_DEEP_OCEAN_FLOOR};",
        f"const CONTINENT_MOUNT_MULT     : f32 = {CONTINENT_MOUNT_MULT:.3f};",
        f"const BAND_BLEND_WIDTH         : f32 = {BAND_BLEND_WIDTH:.3f};",
        "",
        f"const CHEESE_FREQ              : f32 = {CHEESE_FREQ:.6f};",
        f"const CHEESE_Y_SCALE           : f32 = {CHEESE_Y_SCALE:.3f};",
        f"const CHEESE_ADDITIVE          : f32 = {CHEESE_ADDITIVE:.3f};",
        f"const CHEESE_THRESH            : f32 = {CHEESE_THRESH:.3f};",
        f"const CHEESE_MIN_DEPTH         : i32 = {CHEESE_MIN_DEPTH};",
        "",
        f"const WEATHERING_FREQ          : f32 = {WEATHERING_FREQ:.6f};",
        f"const WEATHERING_MULT          : f32 = {WEATHERING_MULT:.3f};",
        f"const WEATHERING_THRESH        : f32 = {WEATHERING_THRESH:.3f};",
        "",
        "const BAND_DEEP_OCEAN : i32 = 0;",
        "const BAND_OCEAN      : i32 = 1;",
        "const BAND_LAND       : i32 = 2;",
        "const BAND_MOUNTAIN   : i32 = 3;",
        "",
        "fn continentBand(c: f32) -> i32 {",
        "    if (c < CONTINENT_DEEP_OCEAN_T) { return BAND_DEEP_OCEAN; }",
        "    if (c < CONTINENT_OCEAN_T)      { return BAND_OCEAN; }",
        "    if (c < CONTINENT_LAND_T)       { return BAND_LAND; }",
        "    return BAND_MOUNTAIN;",
        "}",
        "",
        "// tectonic: bandBlendWeights — smoothstep weights per band based on",
        "// continent noise. Sum to 1. Replaces hard if/else cliff at boundaries.",
        "fn bandBlendWeights(c: f32) -> vec4<f32> {",
        "    let W = BAND_BLEND_WIDTH;",
        "    let s1 = smoothstep(CONTINENT_DEEP_OCEAN_T - W, CONTINENT_DEEP_OCEAN_T + W, c);",
        "    let s2 = smoothstep(CONTINENT_OCEAN_T      - W, CONTINENT_OCEAN_T      + W, c);",
        "    let s3 = smoothstep(CONTINENT_LAND_T       - W, CONTINENT_LAND_T       + W, c);",
        "    let wDeep  = 1.0 - s1;",
        "    let wOcean = s1 - s2;",
        "    let wLand  = s2 - s3;",
        "    let wMount = s3;",
        "    return vec4<f32>(max(0.0, wDeep), max(0.0, wOcean), max(0.0, wLand), max(0.0, wMount));",
        "}",
        "",
        "fn weatheringOffset(c: f32, band: i32) -> f32 {",
        "    if (band != BAND_MOUNTAIN) { return 0.0; }",
        "    let n = abs(c);",
        "    if (n < WEATHERING_THRESH) { return 0.0; }",
        "    let s = clamp((n - WEATHERING_THRESH) / (1.0 - WEATHERING_THRESH), 0.0, 1.0);",
        "    return -s * WEATHERING_MULT;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def verify() -> None:
    # Bounds sanity: each band's pinned surface must keep terrain inside world.
    deep = SEA_LEVEL + CONTINENT_DEEP_OCEAN_FLOOR  # 30
    oc   = SEA_LEVEL + CONTINENT_OCEAN_FLOOR       # 54
    assert -512 <= deep < SEA_LEVEL, f"deep ocean floor {deep} not below sea"
    assert -512 <= oc   < SEA_LEVEL, f"ocean floor {oc} not below sea"
    assert CONTINENT_MOUNT_MULT >= 1.0, "mount mult < 1 means mountains shrink"
    # Cheese: thresh below additive means cave region is plausible band of noise
    assert CHEESE_THRESH < CHEESE_ADDITIVE, "cheese thresh above additive"
    # Weathering: positive mult, threshold ≥ 0
    assert WEATHERING_MULT > 0
    assert 0 <= WEATHERING_THRESH < 1

    # BAND_BLEND_WIDTH: must be smaller than half the gap between any two
    # adjacent thresholds so blend zones don't overlap.
    for lo, hi in [
        (CONTINENT_DEEP_OCEAN_T, CONTINENT_OCEAN_T),
        (CONTINENT_OCEAN_T,      CONTINENT_LAND_T),
    ]:
        assert 2 * BAND_BLEND_WIDTH < hi - lo, f"blend width {BAND_BLEND_WIDTH} overlaps gap {lo}..{hi}"

    # Verify band weights sum to 1 at various c values.
    for c in [-1.5, -0.8, -0.55, -0.5, -0.45, -0.2, 0.2, 0.25, 0.5, 0.7, 0.75, 1.5]:
        weights = band_blend_weights(c)
        wsum = sum(weights)
        assert abs(wsum - 1.0) < 1e-5, f"c={c}: weights sum {wsum} != 1 ({weights})"
        # All non-negative (smoothstep guarantee + max() floor).
        for w in weights:
            assert w >= 0.0
    print(f"  blend width       = {BAND_BLEND_WIDTH}")
    print(f"  band weight sum    = 1.0 verified at 12 sample c-values")

    # Band classification monotonic (lower c → deeper band id semantics).
    assert continent_band(-0.9) == BAND_DEEP_OCEAN
    assert continent_band(-0.4) == BAND_OCEAN
    assert continent_band( 0.5) == BAND_LAND
    assert continent_band( 0.9) == BAND_MOUNTAIN
    # Edge cases.
    assert continent_band(CONTINENT_DEEP_OCEAN_T) != BAND_DEEP_OCEAN
    assert continent_band(CONTINENT_OCEAN_T) != BAND_OCEAN
    assert continent_band(CONTINENT_LAND_T) == BAND_MOUNTAIN

    # Weathering only fires in mountain band.
    assert weathering_offset(0.9, False) == 0.0
    assert weathering_offset(0.9, True) < 0.0
    assert weathering_offset(0.0, True) == 0.0  # below threshold

    print("verify_continent_bands OK")
    print(f"  deep ocean floor = {deep}")
    print(f"  ocean floor      = {oc}")
    print(f"  cheese thresh    = {CHEESE_THRESH} (additive {CHEESE_ADDITIVE})")


if __name__ == "__main__":
    verify()
    print()
    print(render_wgsl())
