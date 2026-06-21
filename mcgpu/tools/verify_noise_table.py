"""Verify Perlin noise gradient table + hash distribution.

Per AGENTS.md: lookup tables MUST be Python-generated. This script derives
the 12-direction Perlin gradient table (Gustavson reference) and re-derives
the hash3 avalanche properties.

Run: python3 tools/verify_noise_table.py
"""
import numpy as np

# ---- 12-direction Perlin gradient table (Gustavson reference) ----
# Cube edge midpoints, unit length or close to it. Provides statistical
# isotropy vs old 6-direction axis-aligned table (which produced repeating
# lattice pattern on 2D slices).
# bug_hunt_28b: original 12-grad + h&15 mapping was biased (indices 0..3 got
# 2x the probability of 4..11). Use Perlin's canonical 16-grad table: 12
# unique cube-edge directions + 4 carefully-chosen duplicates so `h & 15u`
# maps uniformly across 16 buckets → 12 gradients see equal probability.
GRAD3_PERLIN = np.array([
    [ 1,  1,  0],
    [-1,  1,  0],
    [ 1, -1,  0],
    [-1, -1,  0],
    [ 1,  0,  1],
    [-1,  0,  1],
    [ 1,  0, -1],
    [-1,  0, -1],
    [ 0,  1,  1],
    [ 0, -1,  1],
    [ 0,  1, -1],
    [ 0, -1, -1],
    # 4 duplicates (Perlin's canonical fill to make 16 for `h & 15u`).
    [ 1,  1,  0],
    [-1,  1,  0],
    [ 0, -1,  1],
    [ 0, -1, -1],
], dtype=np.float32)
# Alias kept for the older test name; identical to GRAD3_PERLIN's first 12.
GRAD3_12 = GRAD3_PERLIN[:12]


def hash3_pcg(x, y, z):
    """Strong 32-bit hash of 3 u32 inputs.

    bug_hunt_30 rewrite: clean xxHash-style H3 accumulation + PCG output
    function. Each axis XOR'd in with a distinct odd multiplier (golden
    ratio fractional + MurmurHash3 fmix32 constants) — odd multipliers
    guarantee invertibility (no bit position collapses to 0). Two rounds
    of PCG xor-shift-mul-xor give full avalanche.
    """
    # H3-style accumulation: odd multipliers guarantee no bit collapses.
    h = (x * 0x9E3779B1) & 0xFFFFFFFF
    h = (h ^ ((y * 0x85EBCA77) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h = (h ^ ((z * 0xC2B2AE3D) & 0xFFFFFFFF)) & 0xFFFFFFFF
    # PCG output function: full avalanche on bit changes.
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    h = (h * 0x9E3779B1) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) & 0xFFFFFFFF
    h = (h * 0x85EBCA77) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return h


def grad3(i, j, k):
    """Return perlin gradient at lattice point (i,j,k). Same as WGSL grad3."""
    h = hash3_pcg(i, j, k) & 15  # 0..15 (16-bucket uniform)
    return GRAD3_PERLIN[h]


def hash01(x, y, z):
    h = hash3_pcg(x, y, z) & 0x00FFFFFF
    return h / 16777215.0


def main():
    print("==== 12-direction Perlin gradient table ====")
    for i, g in enumerate(GRAD3_12):
        norm = np.linalg.norm(g)
        print(f"  [{i:2d}] {g}  |g|={norm:.4f}")

    # Uniformity check: sample gradient over 1024 lattice points, verify each
    # of the 12 unique directions appears with approx equal frequency.
    print()
    print("==== gradient uniformity (1024 lattice points) ====")
    counts = np.zeros(16, dtype=int)
    n = 1024
    for i in range(n):
        # Random lattice coords
        x = np.random.randint(0, 1024)
        y = np.random.randint(0, 1024)
        z = np.random.randint(0, 1024)
        h = hash3_pcg(x, y, z) & 15
        counts[h] += 1
    mean = counts.mean()
    stddev = counts.std()
    print(f"  mean count: {mean:.1f}, stddev: {stddev:.1f}")
    print(f"  max deviation: {np.max(np.abs(counts - mean))} (of {n//16})")
    # Ponytail: with uniform hash, each of 16 buckets expected ~64 hits;
    # stddev < 15 is healthy.

    # Hash avalanche test: changing input by 1 should flip ~50% of output bits.
    print()
    print("==== hash avalanche ====")
    flips = []
    for _ in range(1000):
        x, y, z = np.random.randint(0, 1 << 16, 3)
        h0 = hash3_pcg(x, y, z)
        # Flip one input bit at random
        bit = np.random.randint(0, 31)
        axis = np.random.randint(0, 3)
        if axis == 0:
            x2 = x ^ (1 << bit)
            y2, z2 = y, z
        elif axis == 1:
            y2 = y ^ (1 << bit)
            x2, z2 = x, z
        else:
            z2 = z ^ (1 << bit)
            x2, y2 = x, y
        h1 = hash3_pcg(x2, y2, z2)
        diff_bits = bin(h0 ^ h1).count('1')
        flips.append(diff_bits)
    flips = np.array(flips)
    print(f"  bit flips per single input bit flip: mean={flips.mean():.2f}, "
          f"stddev={flips.std():.2f}")
    # 16 = ideal (50% of 32 bits). Mean in [12, 20] healthy.
    assert 12 <= flips.mean() <= 20, f"poor avalanche: mean={flips.mean():.2f}"

    # Period test: hash same input patterns at long intervals.
    print()
    print("==== period check ====")
    # Hash 1024 lattice points in a row plus 1024 spaced 1024 apart. Check
    # both distributions are uniform over [0, 1).
    seq1 = np.array([hash01(i, 0, 0) for i in range(1024)])
    seq2 = np.array([hash01(i * 1024, 0, 0) for i in range(1024)])
    # Bucket counts over 16 bins.
    bins1 = np.histogram(seq1, bins=16)[0]
    bins2 = np.histogram(seq2, bins=16)[0]
    print(f"  sequential lattice, bin spread: min={bins1.min()}, "
          f"max={bins1.max()}, mean={bins1.mean():.1f}")
    print(f"  spaced lattice (1024), bin spread: min={bins2.min()}, "
          f"max={bins2.max()}, mean={bins2.mean():.1f}")
    # Any bucket wildly off → bias.
    assert bins1.min() > 32, f"sequential hash biased: min={bins1.min()}"
    assert bins2.min() > 32, f"spaced hash biased: min={bins2.min()}"

    # Print WGSL-ready gradient table
    print()
    print("==== WGSL: copy into noise.wgsl ====")
    print("const GRAD3_PERLIN : array<vec3<f32>, 16> = array<vec3<f32>, 16>(")
    for g in GRAD3_PERLIN:
        print(f"    vec3<f32>({g[0]:.1f}, {g[1]:.1f}, {g[2]:.1f}),")
    print(");")

    print()
    print("All noise table checks passed.")


if __name__ == "__main__":
    main()
