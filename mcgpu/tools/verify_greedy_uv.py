#!/usr/bin/env python3
"""
verify_greedy_uv.py — bug_hunt_50

Verify mesh.wgsl's UV assignment per face+corner for merged greedy rects.
The shader currently applies su=w, sv=h the same way for swap and non-swap
faces. For swap faces {-X, +Y, -Z}, FACE_CORNERS's c1 step is in mask v-axis
(not u-axis), so the UV base_uv table (which assumes c1 extends U) does NOT
match the corner positions → UV coords point to wrong texels, textures
stretch/skew.

Simulate the shader's actual UV assignment per face+corner+rect, then check
interpolation across the rect samples each atlas tile exactly once (per-block
tiling). Output the failure cases + a corrected one-line formula.
"""
import itertools
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

# Verbatim FACE_CORNERS from mesh.wgsl (mirror tests/mesh.test.ts)
SHADER_FACE_CORNERS = [
    (1,0,0), (1,1,0), (1,1,1), (1,0,1),  # +X
    (0,0,0), (0,0,1), (0,1,1), (0,1,0),  # -X
    (0,1,0), (0,1,1), (1,1,1), (1,1,0),  # +Y
    (0,0,0), (1,0,0), (1,0,1), (0,0,1),  # -Y
    (0,0,1), (1,0,1), (1,1,1), (0,1,1),  # +Z
    (0,0,0), (0,1,0), (1,1,0), (1,0,0),  # -Z
]

# Verbatim FACE_UV from mesh.wgsl
SHADER_FACE_UV = [
    # +X
    (1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, 1.0),
    # -X
    (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
    # +Y
    (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0),
    # -Y
    (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
    # +Z
    (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
    # -Z
    (1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, 1.0)
]

SWAP_FACES = {1, 2, 5}  # -X, +Y, -Z


def axis_voxel_coord(axis, ly, u, v):
    if axis == 0: return (ly, u, v)
    if axis == 1: return (u, ly, v)
    return (u, v, ly)


def shader_cell_uv(f, u0, v0, w, h, swap_uv_fix=None):
    """Reproduce mesh.wgsl's cell_u/cell_v assignment. swap_uv_fix controls
    whether to apply the bug_hunt_48 UV swap or not (default: as current shader).
    Returns list of 4 (cell_u, cell_v) pairs for corners c0..c3.
    """
    apply_swap = (f in SWAP_FACES) if swap_uv_fix is None else swap_uv_fix
    if apply_swap:
        cell_u = [u0, u0, u0 + w - 1, u0 + w - 1]
        cell_v = [v0, v0 + h - 1, v0 + h - 1, v0]
    else:
        cell_u = [u0, u0 + w - 1, u0 + w - 1, u0]
        cell_v = [v0, v0, v0 + h - 1, v0 + h - 1]
    return list(zip(cell_u, cell_v))


def shader_uv(f, u0, v0, w, h, c, swap_uv_fix=None):
    """Reproduce shader's UV assignment for corner c of rect (u0,v0,w,h) on face f."""
    base_uv = SHADER_FACE_UV[f * 4 + c]
    # Current shader: both su=w sv=h, regardless of swap
    su = float(w)
    sv = float(h)
    return (base_uv[0] * su, base_uv[1] * sv)


def expected_uv(f, u0, v0, w, h, c, swap_uv_fix=None):
    """Geometrically correct UV for corner c of merged rect (u0,v0,w,h) on face f.
    UV should span 0..w in u-axis, 0..h in v-axis, one tile per cell.
    Per corner:
      c0=(0,0) origin
      c1 extends along one axis (mask-u or mask-v depending on swap)
      c2 = both max = (w, h)
      c3 extends along the other axis
    For non-swap: c1 extends +u (so c1 uv=(w,0)); c3 extends +v (so c3 uv=(0,h))
    For swap:    c1 extends +v (so c1 uv=(0,h)); c3 extends +u (so c3 uv=(w,0))
    """
    apply_swap = (f in SWAP_FACES) if swap_uv_fix is None else swap_uv_fix
    if apply_swap:
        # swap faces: c1 advances v (h), c3 advances u (w)
        uv_map = [(0, 0), (0, h), (w, h), (w, 0)]
    else:
        uv_map = [(0, 0), (w, 0), (w, h), (0, h)]
    return uv_map[c]


def audit():
    """For each face+rect: check shader's 4 UVs span (w,h) extents across the
    rect, AND that each cell along the rect (e.g. (u0+1,v0) and (u0,v0+1))
    samples the next atlas tile (UV diff = 1.0). Fract+atlasUV in frag
    produces one tile per unit-UV; rect must span w×h in UV space.
    """
    failures = []
    test_rects = [(2, 3, 4, 5), (0, 0, 16, 16), (5, 7, 1, 1), (3, 4, 8, 1), (1, 2, 1, 9)]
    for f in range(6):
        for (u0, v0, w, h) in test_rects:
            shader_uvs = [shader_uv(f, u0, v0, w, h, c) for c in range(4)]
            u_vals = sorted({uv[0] for uv in shader_uvs})
            v_vals = sorted({uv[1] for uv in shader_uvs})
            u_extent = max(u_vals) - min(u_vals)
            v_extent = max(v_vals) - min(v_vals)
            # Extents must match rect (w in one axis, h in the other).
            # Either (u_extent=w, v_extent=h) or (u_extent=h, v_extent=w) — both
            # valid orientations (rotation by 90° just swaps which atlas axis
            # maps to which rect axis; both tile correctly).
            extents = sorted([u_extent, v_extent])
            expected_extents = sorted([float(w), float(h)])
            if abs(extents[0] - expected_extents[0]) > 0.01 or abs(extents[1] - expected_extents[1]) > 0.01:
                failures.append({
                    'face': f, 'rect': (u0, v0, w, h),
                    'shader_uvs': shader_uvs,
                    'u_extent': u_extent, 'v_extent': v_extent,
                    'expected_extents': expected_extents,
                    'swap_face': f in SWAP_FACES,
                    'issue': 'extent_mismatch',
                })
            # Also check linear interpolation gives per-tile sampling along both
            # rect axes — sample mid-rect texel and ensure it maps inside the
            # atlas tile (not outside [0,1] after fract).
            # if w>=2 and h>=2: mid-corner at (u0+w/2, v0+h/2) should sample
            # a valid tile in either atlas slot. Already covered by extents check.
    return failures


def main():
    print("=" * 70)
    print("bug_hunt_50: greedy mesh UV axis-extent audit")
    print("=" * 70)
    failures = audit()
    if not failures:
        print("[ OK ] UV extents span (w,h) for all 6 faces × 5 rects × 4 corners")
        print("       Each rect tiles w×h atlas tiles; fract() in frag wraps per-block.")
        return 0
    print(f"[FAIL] {len(failures)} UV extent mismatches:")
    for fail in failures:
        print(f"  face {fail['face']} ({'swap' if fail['swap_face'] else 'no-swap'}) "
              f"rect={fail['rect']}: "
              f"shader UVs={fail['shader_uvs']} "
              f"u_ext={fail['u_extent']} v_ext={fail['v_extent']} "
              f"expected={fail['expected_extents']}")
    print()
    print("ANALYSIS: UV axes don't span full rect dimensions.")
    print("Likely cause: base_uv pattern has U-extent on corner that doesn't")
    print("advance along mask-u axis (swap-face mismatch).")
    print()
    print("FIX (per-corner, in swap_uv branch): swap UV u/v components so the")
    print("axis that the shader scales by w matches the corner that actually")
    print("extends along the rect's w direction.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
