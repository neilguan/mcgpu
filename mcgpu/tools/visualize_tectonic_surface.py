#!/usr/bin/env python3
"""
visualize_tectonic_surface.py
Numerical sanity check of the tectonic-gen surface height shaping.

Per AGENTS.md mandate: NEVER reason out linear algebra / noise ranges by
hand. Port the WGSL noise funcs to numpy, sample surfaceHeight over a fine
grid, print stats, save a 2D heatmap + 1D profile to /tmp so we can SEE
whether the math produces "terrain" or "static".

Run:
    python3 tools/visualize_tectonic_surface.py
    # opens /tmp/tectonic_surface.png

Output intended to catch:
  - Variance too high (visible columns vs invisible chunk = "random blocks")
  - Surface too high/low vs player spawn (player buried or floating)
  - High-freq noise dominating low-freq (no coherent terrain shape)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---- Port of noise.wgsl primitives (faithful, not bit-exact) ----

def hash3(p):
    """WGSL hash3 uses vec3<u32> component-wise xorshiftmul. Numpy port."""
    p = p.astype(np.uint32)
    p = ((p >> np.uint32(16)) ^ p) * np.uint32(0x45d9f3b)
    p = ((p >> np.uint32(16)) ^ p) * np.uint32(0x45d9f3b)
    p = (p >> np.uint32(16)) ^ p
    return p[..., 0] ^ (p[..., 1] * np.uint32(1973)) ^ (p[..., 2] * np.uint32(9277))


def hash01(p):
    return (hash3(p) & np.uint32(0x00ffffff)).astype(np.float32) / 16777215.0


def grad3(i):
    """Per-WGSL port: 16-entry gradient table → 3 axial gradients only."""
    h = hash3(i) & np.uint32(15)
    f = (h & np.uint32(1)).astype(np.float32) * 2.0 - 1.0
    g = np.zeros(i.shape, dtype=np.float32)
    mask_x = h < np.uint32(4)
    mask_y = (h >= np.uint32(4)) & (h < np.uint32(8))
    mask_z = h >= np.uint32(8)
    g[..., 0] = np.where(mask_x, f, 0.0)
    g[..., 1] = np.where(mask_y, f, 0.0)
    g[..., 2] = np.where(mask_z, f, 0.0)
    return g


def fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin3(p):
    """Vectorized port of WGSL perlin3 (assumes p shape (...,3))."""
    i = np.floor(p).astype(np.int64).astype(np.uint32)
    f = np.mod(p - np.floor(p), 1.0).astype(np.float32)
    u = fade(f).astype(np.float32)
    # 8 corner gradients
    def grad(corner):
        offset = np.array(corner, dtype=np.uint32)
        return grad3(i + offset)
    def dist(corner):
        return f - np.array(corner, dtype=np.float32)
    n000 = (grad((0,0,0)) * dist((0,0,0))).sum(axis=-1)
    n100 = (grad((1,0,0)) * dist((1,0,0))).sum(axis=-1)
    n010 = (grad((0,1,0)) * dist((0,1,0))).sum(axis=-1)
    n110 = (grad((1,1,0)) * dist((1,1,0))).sum(axis=-1)
    n001 = (grad((0,0,1)) * dist((0,0,1))).sum(axis=-1)
    n101 = (grad((1,0,1)) * dist((1,0,1))).sum(axis=-1)
    n011 = (grad((0,1,1)) * dist((0,1,1))).sum(axis=-1)
    n111 = (grad((1,1,1)) * dist((1,1,1))).sum(axis=-1)
    nx00 = n000 * (1 - u[..., 0]) + n100 * u[..., 0]
    nx10 = n010 * (1 - u[..., 0]) + n110 * u[..., 0]
    nx01 = n001 * (1 - u[..., 0]) + n101 * u[..., 0]
    nx11 = n011 * (1 - u[..., 0]) + n111 * u[..., 0]
    nxy0 = nx00 * (1 - u[..., 1]) + nx10 * u[..., 1]
    nxy1 = nx01 * (1 - u[..., 1]) + nx11 * u[..., 1]
    return nxy0 * (1 - u[..., 2]) + nxy1 * u[..., 2]


def fbm(p, octaves, lacunarity=2.0, gain=0.5):
    """Matches WGSL fbm: amp=0.5 start, gain=0.5."""
    s = np.zeros(p.shape[:-1], dtype=np.float32)
    a = 0.5
    fr = 1.0
    for _ in range(octaves):
        s += a * perlin3(p * fr)
        fr *= lacunarity
        a *= gain
    return s


def ridged_fbm(p, octaves):
    s = np.zeros(p.shape[:-1], dtype=np.float32)
    a = 0.5
    fr = 1.0
    for _ in range(octaves):
        n = 1.0 - np.abs(perlin3(p * fr))
        s += a * n * n
        fr *= 2.0
        a *= 0.5
    return s


def simplex3(p):
    """Vectorized Ashima/Gustavson simplex. Faithful port from WGSL."""
    F3 = 1.0 / 3.0
    G3 = 1.0 / 6.0
    s = np.floor(p + p.sum(axis=-1, keepdims=True) / 3.0)
    x = p[..., 0] - (s[..., 0] + (s.sum(axis=-1)) / 3.0)
    y = p[..., 1] - (s[..., 1] + (s.sum(axis=-1)) / 3.0)
    z = p[..., 2] - (s[..., 2] + (s.sum(axis=-1)) / 3.0)
    e = np.stack([
        (x >= y).astype(np.float32),
        (y >= z).astype(np.float32),
        (z >= x).astype(np.float32),
    ], axis=-1)
    i1 = e[..., 0] * (1.0 - e[..., 2])
    i2 = (1.0 - e[..., 0]) * e[..., 1]
    x1 = x + i1 - 1.0 / 3.0
    y1 = y + i1 - 1.0 / 3.0
    z1 = z + i1 - 1.0 / 3.0
    x2 = x + i2 - 2.0 / 3.0
    y2 = y + i2 - 2.0 / 3.0
    z2 = z + i2 - 2.0 / 3.0
    x3 = x - 1.0
    y3 = y - 1.0
    z3 = z - 1.0
    # Convert s to u32 for gradient hashing
    s_u32 = s.astype(np.int64).astype(np.uint32)
    s1_u32 = (s + np.stack([i1, i1, i1], axis=-1)).astype(np.int64).astype(np.uint32)
    s2_u32 = (s + np.stack([i2, i2, i2], axis=-1)).astype(np.int64).astype(np.uint32)
    s3_u32 = (s + 1.0).astype(np.int64).astype(np.uint32)
    g0 = grad3(s_u32)
    g1 = grad3(s1_u32)
    g2 = grad3(s2_u32)
    g3 = grad3(s3_u32)
    v0 = np.stack([x, y, z], axis=-1)
    v1 = np.stack([x1, y1, z1], axis=-1)
    v2 = np.stack([x2, y2, z2], axis=-1)
    v3 = np.stack([x3, y3, z3], axis=-1)
    t0 = 0.6 - (v0 * v0).sum(axis=-1)
    t1 = 0.6 - (v1 * v1).sum(axis=-1)
    t2 = 0.6 - (v2 * v2).sum(axis=-1)
    t3 = 0.6 - (v3 * v3).sum(axis=-1)
    t0 = np.where(t0 < 0, 0.0, t0)
    t1 = np.where(t1 < 0, 0.0, t1)
    t2 = np.where(t2 < 0, 0.0, t2)
    t3 = np.where(t3 < 0, 0.0, t3)
    n0 = (g0 * v0).sum(axis=-1) * t0 * t0 * t0 * t0
    n1 = (g1 * v1).sum(axis=-1) * t1 * t1 * t1 * t1
    n2 = (g2 * v2).sum(axis=-1) * t2 * t2 * t2 * t2
    n3 = (g3 * v3).sum(axis=-1) * t3 * t3 * t3 * t3
    return 32.0 * (n0 + n1 + n2 + n3)


def noise3(p, octaves):
    """Matches WGSL noise3 (simplex fbm)."""
    s = np.zeros(p.shape[:-1], dtype=np.float32)
    a = 0.5
    fr = 1.0
    for _ in range(octaves):
        s += a * simplex3(p * fr)
        fr *= 2.0
        a *= 0.5
    return s


def domain_warp(p, octaves, warp_amp, warp_freq):
    warp_x = noise3(p * warp_freq + np.array([0.0, 0.0, 0.0]), 2)
    warp_y = noise3(p * warp_freq + np.array([31.0, 17.0, 0.0]), 2)
    warp_z = noise3(p * warp_freq + np.array([0.0, 0.0, 113.0]), 2)
    warp = np.stack([warp_x, warp_y, warp_z], axis=-1)
    return noise3(p + warp_amp * warp, octaves)


def tectonic_invert(v):
    return 1.0 / (1.0 + np.abs(v) * 10.0)


# ---- SurfaceHeight function (port of gen.wgsl) ----
# BASE_SURFACE imported from verify_tectonic_sources.py output. Mirrors the
# shader const that was Python-generated through that script.
BASE = 0
CONT_FREQ = 0.00125; CONT_OCT = 4; CONT_MULT = 32.0; CONT_OFF = 0.0
ELEV_FREQ = 0.006;   ELEV_OCT = 5; ELEV_MULT = 14.0; ELEV_OFF = 0.0
HILL_FREQ = 0.020;   HILL_OCT = 3; HILL_MULT = 6.0;  HILL_OFF = 0.0
RIDGE_FREQ = 0.003;  RIDGE_OCT = 4; RIDGE_MULT = 70.0; RIDGE_OFF = 0.0
VALLEY_FREQ = 0.003; VALLEY_OCT = 4; VALLEY_MULT = -18.0; VALLEY_OFF = -8.0
MOUNT_FREQ = 0.0025; MOUNT_OCT = 2; MOUNT_MULT = 80.0; MOUNT_OFF = 0.0


def surface_height(xy):
    """xy shape (N,N,2) of world xz positions → surface height (N,N)."""
    p = np.stack([xy[..., 0], np.zeros_like(xy[..., 0]), xy[..., 1]], axis=-1).astype(np.float32)
    cont = domain_warp(p * CONT_FREQ, CONT_OCT, 4.0, CONT_FREQ * 2.0) * CONT_MULT + CONT_OFF
    elev = noise3(p * ELEV_FREQ, ELEV_OCT) * ELEV_MULT + ELEV_OFF
    hill = noise3(p * HILL_FREQ, HILL_OCT) * HILL_MULT + HILL_OFF
    ridge = ridged_fbm(p * RIDGE_FREQ, RIDGE_OCT) * RIDGE_MULT + RIDGE_OFF
    valley = tectonic_invert(simplex3(p * VALLEY_FREQ)) * VALLEY_MULT + VALLEY_OFF
    mount_raw = ridged_fbm(p * MOUNT_FREQ, MOUNT_OCT)
    mount = mount_raw * mount_raw * MOUNT_MULT + MOUNT_OFF
    return BASE + cont + elev + hill + ridge + valley + mount


# ---- Visualization ----

if __name__ == "__main__":
    # Sample 256x256 grid spanning ~1024 blocks (player view distance scale)
    N = 256
    xs = np.linspace(0, 1024, N, dtype=np.float32)
    zs = np.linspace(0, 1024, N, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    xy = np.stack([X, Z], axis=-1)

    h = surface_height(xy)

    print(f"Surface Height Stats over {N}x{N} grid:")
    print(f"  min:   {h.min():.2f}")
    print(f"  max:   {h.max():.2f}")
    print(f"  mean:  {h.mean():.2f}")
    print(f"  std:   {h.std():.2f}")
    print(f"  p10:   {np.percentile(h, 10):.2f}")
    print(f"  p50:   {np.percentile(h, 50):.2f}")
    print(f"  p90:   {np.percentile(h, 90):.2f}")
    print(f"  Player spawn y=70, chunkY range 2..6 = worldY 32..111")
    print(f"  Visible chunk range: worldY = 32..111")
    in_visible = ((h >= 32) & (h <= 111)).mean()
    print(f"  %% of columns with surface INSIDE visible chunk range: {in_visible*100:.1f}%")
    # Adjacent-column delta — high means spiky noise dominating shape.
    dx = np.abs(np.diff(h, axis=0))
    dz = np.abs(np.diff(h, axis=1))
    print(f"  Adjacent-column delta: mean dx={dx.mean():.2f}, dz={dz.mean():.2f}, max={max(dx.max(), dz.max()):.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im = axes[0].imshow(h, origin="lower", extent=[0, 1024, 0, 1024], cmap="terrain")
    axes[0].set_title("Surface height heatmap (xz)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("z")
    fig.colorbar(im, ax=axes[0], label="surface height (y)")
    # Player view band overlay — what player actually sees at their Y window.
    axes[0].axhline(0, color="cyan", alpha=0.3)
    axes[0].axhline(1024, color="cyan", alpha=0.3)

    axes[1].hist(h.flatten(), bins=60, color="steelblue")
    axes[1].axvline(32, color="orange", linestyle="--", label="player chunk worldY min (32)")
    axes[1].axvline(111, color="red", linestyle="--", label="player chunk worldY max (111)")
    axes[1].axvline(70, color="magenta", linestyle="--", label="player spawn y=70")
    axes[1].set_title("Surface height distribution")
    axes[1].set_xlabel("surface height")
    axes[1].set_ylabel("column count")
    axes[1].legend()

    plt.tight_layout()
    out = "/tmp/tectonic_surface.png"
    plt.savefig(out, dpi=110)
    print(f"\nSaved: {out}")
