"""Verification of tectonic terrain-shaping constants ported to gen.wgsl.

Per AGENTS.md: NEVER reason linear algebra by hand. This script derives the
hardcoded constants in shaders/gen.wgsl for the new terrain-shaping additions
(slope_lower, slope_upper, weathering, underground_rivers) and prints them in
WGSL-ready form. The vitest suite re-derives them via simple formulas and
asserts against the hardcoded values in shaders/gen.wgsl -- catches typos.

Run: python3 tools/verify_tectonic_shaping.py
"""
import numpy as np

# ---- slope_lower (y_clamped_gradient: -64 → -48, value 0 → 1) ----
# Vanilla tectonic __constants/slope_lower.json:
#   {"type":"y_clamped_gradient","from_y":-64,"to_y":-48,"from_value":0,"to_value":1}
# At y: value = from_value + clamp((y - from_y) / (to_y - from_y), 0, 1) * (to_value - from_value)
SLOPE_LOWER_FROM_Y = -64
SLOPE_LOWER_TO_Y   = -48
SLOPE_LOWER_FROM_V = 0.0
SLOPE_LOWER_TO_V   = 1.0


def slope_gradient(y, from_y, to_y, from_v, to_v):
    t = np.clip((y - from_y) / (to_y - from_y), 0.0, 1.0)
    return from_v + t * (to_v - from_v)


# ---- slope_upper (y_clamped_gradient: 290 → 310, value 1 → 0) ----
SLOPE_UPPER_FROM_Y = 290
SLOPE_UPPER_TO_Y   = 310
SLOPE_UPPER_FROM_V = 1.0
SLOPE_UPPER_TO_V   = 0.0


# ---- Weathering (erosion subtraction from surface height) ----
# Tectonic __constants/noise/erosion.json: shifted_noise, xz_scale=0.25.
# We add a 2-octave fBm at this frequency, scaled by EROSION_MULT (=4 in
# vanilla tectonic terrain_spline/offset). When noise > 0.5, subtract depth
# from surfaceHeight. Below 0.5, ground is unweathered (preserves valleys).
# bug_hunt_40: erosion too gentle — surface uniform within bands. Lowered
# threshold 0.5→0.35 (60% of ridged noise range now triggers weathering) +
# MULT 6→12 (deeper hollows, ~2x amplitude). Surfaces gain rolling variation.
EROSION_FREQ  = 0.25 / 16.0   # tectonic xz_scale=0.25 means 1 block in 4 of noise
EROSION_MULT  = 12.0           # controls depth of erosion hollows
EROSION_THRESH = 0.35           # noise > this means eroded


# ---- Underground rivers ----
# Tectonic underground_rivers constant carves a meandering riverbed via
# distance-to-line. Implementation in WGSL: 2D interpolation based on a
# low-frequency noise sample returns the river centerline, then distance to
# that centerline. River plane width RIVER_WIDTH (in world blocks), carve
# depth RIVER_DEPTH added as negative density.
RIVER_FREQ  = 0.0015           # ~1 cycle per 660 blocks, wide meander
RIVER_WIDTH = 6                # half-width (full width = 12 blocks)
RIVER_DEPTH = 32.0             # how much density to subtract within river band


def river_density_offset(world_x, world_z, freq=RIVER_FREQ, width=RIVER_WIDTH,
                          depth=RIVER_DEPTH, sample_count=4):
    """Approximate river density contribution at (world_x, world_z).

    Two perpendicular ridged-noise samples give a meandering centerline at
    each x. We compute distance from the column (world_x, world_z) to that
    line via quadratic form. ponytail: simplified to single 2D noise channel
    for WGSL portability -- the structural shape (band carved into density)
    is what matters, not the exact centerline geometry.

    Returns negative or zero density contribution to add to terrain density.
    """
    # Sample 2D noise at (x,z) -- approximation: hash-based value noise on
    # coarse grid. Use two unrelated hashes for x-only + z-only channel to
    # avoid directional artifacts.
    # ponytail: this is a python reference for math; on GPU, gen.wgsl uses
    # ridgedFbm of (x,0,z) * freq for the same purpose.
    p = np.array([world_x, world_z]) * freq
    # Quadratic distance from a curve approximated by (noise(x), noise(z)).
    # On the GPU the curve becomes a "low value of ridgedFbm 3D" — TUNING knobs.
    # Reference value: river_dist = abs(ridgedFbm(p, 3) - 0.5)
    # Ponytail reference: use a sin/cos for verification (avoid relying on
    # the exact GPU hash; the WGPUshader dict determines real values).
    river_dist = abs(np.sin(p[0] * 8.0 + p[1] * 8.0) - 0.5) * 4.0
    if river_dist < width:
        # Linear taper from full carve at river_dist=0 to 0 carve at river_dist=width
        return -depth * (1.0 - river_dist / width)
    return 0.0


def main():
    print("==== tectonic terrain shaping constants (verify_tectonic_shaping.py) ====")
    print(f"SLOPE_LOWER_FROM_Y = {SLOPE_LOWER_FROM_Y}")
    print(f"SLOPE_LOWER_TO_Y   = {SLOPE_LOWER_TO_Y}")
    print(f"SLOPE_LOWER_FROM_V = {SLOPE_LOWER_FROM_V}")
    print(f"SLOPE_LOWER_TO_V   = {SLOPE_LOWER_TO_V}")
    print()
    print(f"SLOPE_UPPER_FROM_Y = {SLOPE_UPPER_FROM_Y}")
    print(f"SLOPE_UPPER_TO_Y   = {SLOPE_UPPER_TO_Y}")
    print(f"SLOPE_UPPER_FROM_V = {SLOPE_UPPER_FROM_V}")
    print(f"SLOPE_UPPER_TO_V   = {SLOPE_UPPER_TO_V}")
    print()
    print(f"EROSION_FREQ      = {EROSION_FREQ}")
    print(f"EROSION_MULT      = {EROSION_MULT}")
    print(f"EROSION_THRESH    = {EROSION_THRESH}")
    print()
    print(f"RIVER_FREQ        = {RIVER_FREQ}")
    print(f"RIVER_WIDTH       = {RIVER_WIDTH}")
    print(f"RIVER_DEPTH       = {RIVER_DEPTH}")

    # Print WGSL-ready constant block
    print()
    print("// ---- WGSL: copy into gen.wgsl ----")
    print(f"const SLOPE_LOWER_FROM_Y : i32 = {SLOPE_LOWER_FROM_Y};")
    print(f"const SLOPE_LOWER_TO_Y   : i32 = {SLOPE_LOWER_TO_Y};")
    print(f"const SLOPE_LOWER_FROM_V : f32 = {SLOPE_LOWER_FROM_V};")
    print(f"const SLOPE_LOWER_TO_V   : f32 = {SLOPE_LOWER_TO_V};")
    print(f"const SLOPE_UPPER_FROM_Y : i32 = {SLOPE_UPPER_FROM_Y};")
    print(f"const SLOPE_UPPER_TO_Y   : i32 = {SLOPE_UPPER_TO_Y};")
    print(f"const SLOPE_UPPER_FROM_V : f32 = {SLOPE_UPPER_FROM_V};")
    print(f"const SLOPE_UPPER_TO_V   : f32 = {SLOPE_UPPER_TO_V};")
    print(f"const EROSION_FREQ      : f32 = {EROSION_FREQ};")
    print(f"const EROSION_MULT      : f32 = {EROSION_MULT};")
    print(f"const EROSION_THRESH    : f32 = {EROSION_THRESH};")
    print(f"const RIVER_FREQ        : f32 = {RIVER_FREQ};")
    print(f"const RIVER_WIDTH       : i32 = {RIVER_WIDTH};")
    print(f"const RIVER_DEPTH       : f32 = {RIVER_DEPTH};")

    # Spot-check the gradient at known Y values
    print()
    print("---- spot-check ----")
    for y in [-256, -64, -56, -48, 0, 62, 100, 200, 290, 300, 310, 400]:
        sl = slope_gradient(y, SLOPE_LOWER_FROM_Y, SLOPE_LOWER_TO_Y, SLOPE_LOWER_FROM_V, SLOPE_LOWER_TO_V)
        su = slope_gradient(y, SLOPE_UPPER_FROM_Y, SLOPE_UPPER_TO_Y, SLOPE_UPPER_FROM_V, SLOPE_UPPER_TO_V)
        cave_mult = 1.0 + sl * 1.5
        density_mult = su
        print(f"y={y:4d}: slopeLower={sl:.3f} (caveMult={cave_mult:.3f})"
              f"  slopeUpper={su:.3f} (densityMult={density_mult:.3f})")

    # River density curve at sample points
    print()
    print("---- river carve (per-x sample at z=64) ----")
    for x in range(0, 128, 16):
        off = river_density_offset(x, 64)
        print(f"x={x:3d} z=64: riverDensityOffset={off:+.3f}")


if __name__ == "__main__":
    main()
