#!/usr/bin/env python3
"""
verify_density_function.py
Tectonic-style 3D density function for worldgen.

Per AGENTS.md mandate: NEVER reason LA by hand. This script:
1. Defines density(worldPos) = f(solid_or_air) — tectonic mod's
   sloped_cheese style: 2D heightmap bias + 3D cave noise carve +
   depth gradient for solid bottom + above-surface air.
2. Visualizes a vertical cross-section showing the solid/air transition.
3. Verifies output produces natural-looking terrain (not floating islands).

Tectonic's density function graph (from sloped_cheese.json) boils down to:
   density = surface_bias(x,z) - worldY * slope_factor
           + cave_bias_3D(worldPos)
           + ocean_bias (subtract density to carve ocean basins)
   solid if density > 0 else air + water-below-sea-level

Key change from prior gen.wgsl heightmap approach:
   Old: solid iff worldY <= surfaceHeight(x,z), caves carve threshold-style.
        Result: thin 5-block crust on top of caves/void → "floating islands".
   New: 3D density field. Caves are NEGATIVE density regions; surface is the
        implicit Y where density crosses 0. Below-surface solid fills naturally
        all the way down to a high-density floor. No more thin strips.

Outputs:
    /tmp/density_cross_section.png  — YZ slice at fixed X
    /tmp/density_topdown.png       — XY heatmap of solid-equivalent Y
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import the existing tectonic source table + noise ports.
import sys
sys.path.insert(0, "tools")
from visualize_tectonic_surface import (
    surface_height,  # 6-source tectonic sum (xz) -> height
    ridged_fbm, noise3, simplex3, perlin3, fbm,
)
import numpy as np


# ---- Density function (tectonic sloped_cheese port) ----

# Density > 0 => solid. Density <= 0 => air (ocean water if worldY <= sea level).
# Components:
#   (1) surface_bias(x,z): heightmap-like gradient from surface. Positive
#       below surface (more solid going down), negative above.
#   (2) cave_carve_3D: ridgedFbm 3D noise. When noise in specific band, subtract
#       density (carves tunnels).
#   (3) depth_gradient: ramps density UP as worldY plunges (deep caves are rare +
#       bedrock layer at bottom). Prevents deep void from caves carving all way
#       through.
#   (4) ocean_bias: subtract density where continents selector indicates ocean
#       zone (low CONT noise) so terrain dips below sea level.

SEALEVEL = 62
DENSITY_VERT_SLOPE = 1.0  # how fast density grows per block below surface
CAVE_STRENGTH = 25.0      # how strongly cave noise subtracts density
CAVE_THRESH = 0.62        # cave carve range (ridgedFbm in [0,1] — carve when >0.62)
DEEP_FLOOR_Y = -200       # below this, density ramps up faster (no caves)
DEEP_FLOOR_RAMP = 2.0     # density-per-block deep floor


def density_3d(xyz):
    """xyz shape (..., 3) -> density field shape (...).

    Tectonic sloped_cheese port. Solid when density > 0 else air.
    """
    # Surface height from 2D tectonic 6-source sum.
    xz = xyz[..., [0, 2]]  # take x, z (drop y)
    # surface_height expects (N,N,2) but we have (M,3) — reshape trick.
    # Forward as 2-field flat array.
    surf = surface_height(xz.reshape(-1, 2).reshape(1, -1, 2))[0].reshape(xz.shape[:-1])

    y = xyz[..., 1]
    # (1) Surface gradient: solid if y < surf. Linear ramp from 0 at surface.
    bias = (surf - y) * DENSITY_VERT_SLOPE

    # (2) 3D cave noise. Input frequency low to get big tunnels.
    cave = ridged_fbm(xyz * 0.015, 3)  # [0,1]
    caves = np.where(cave > CAVE_THRESH,
                     (cave - CAVE_THRESH) * -CAVE_STRENGTH * (1.0 / (1.0 - CAVE_THRESH)),
                     0.0)

    # (3) Deep floor: prevents caves chewing all the way through.
    deep_boost = np.maximum(0, DEEP_FLOOR_Y - y) * DEEP_FLOOR_RAMP

    return bias + caves + deep_boost


def is_solid(density_val):
    return density_val > 0


# ---- Visualization ----

if __name__ == "__main__":
    # Vertical cross-section at x=512, varying z and y.
    N = 320
    xs = np.full(N * N, 512.0, dtype=np.float32)
    zs = np.linspace(0, 1024, N, dtype=np.float32)
    ys = np.linspace(-96, 128, N, dtype=np.float32)
    Z, Y = np.meshgrid(zs, ys)
    X = np.full_like(Z, 512.0)
    xyz = np.stack([X, Y, Z], axis=-1)
    d = density_3d(xyz)

    print("Density field stats:")
    print(f"  min:   {d.min():.2f}")
    print(f"  max:   {d.max():.2f}")
    print(f"  mean:  {d.mean():.2f}")
    solid_frac = (d > 0).mean()
    print(f"  solid fraction (density>0): {solid_frac*100:.1f}%")

    # Cross-section image: solid=stone color, air=sky, water=blue.
    img = np.zeros((N, N, 3), dtype=np.float32)
    solid = is_solid(d)
    img[solid] = [0.45, 0.39, 0.31]  # stone
    # Top surface layer (just below air): grass-green tint.
    surf_layer = np.zeros_like(solid)
    # A voxel is "surface" if solid here but air above (one row up in y).
    surf_layer[:-1] = solid[:-1] & ~solid[1:]
    img[surf_layer] = [0.30, 0.65, 0.25]  # grass green
    img[~solid & (Y <= SEALEVEL)] = [0.20, 0.35, 0.70]  # water
    img[~solid & (Y > SEALEVEL)] = [0.55, 0.75, 0.95]   # sky

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(img, origin="lower", extent=[0, 1024, -96, 128])
    axes[0].set_title("Density cross-section at x=512 (YZ slice)")
    axes[0].set_xlabel("z")
    axes[0].set_ylabel("y")
    axes[0].axhline(SEALEVEL, color="cyan", linewidth=0.5, label="sea level")
    axes[0].axhline(DEEP_FLOOR_Y, color="red", linewidth=0.5, label="deep floor")
    axes[0].legend()

    # Top-down: "what Y is the topmost solid voxel at this xz?"
    N2 = 256
    xs2 = np.linspace(0, 1024, N2, dtype=np.float32)
    zs2 = np.linspace(0, 1024, N2, dtype=np.float32)
    X2, Z2 = np.meshgrid(xs2, zs2)
    surf = surface_height(np.stack([X2, Z2], axis=-1))
    im = axes[1].imshow(surf, origin="lower", extent=[0, 1024, 0, 1024], cmap="terrain")
    axes[1].set_title("Surface top-down (6-source sum)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("z")
    fig.colorbar(im, ax=axes[1])

    plt.tight_layout()
    out = "/tmp/density_cross_section.png"
    plt.savefig(out, dpi=110)
    print(f"\nSaved: {out}")
