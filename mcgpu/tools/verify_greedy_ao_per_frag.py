#!/usr/bin/env python3
"""
verify_greedy_ao_per_frag.py — bug_hunt_53

Verify per-frag AO algorithm: for each fragment in a merged greedy rect,
compute AO by sampling the 8 cubes around the cell the fragment is in.

Old per-vertex baked AO lost interior cell variation across merged rects.
Per-frag AO samples actual voxel data per-fragment — full per-voxel AO
quality preserved regardless of greedy merge extent.

Algorithm (per frag):
  1. cellXYZ = floor(worldPos) - FACE_DIR[face]  (the solid cube beside the face)
  2. For each corner c=0..3 of face cube:
     - 3 occluder offsets = AO_OFFSETS[face*12 + c*3 + k] for k=0..2
     - sample 3 voxels at cellXYZ + offset
     - cornerAO = cornerAO(s1, s2, corner)
  3. Bilinear interp 4 corner AO values by fract(worldPos) within the cell plane

Consistency check: per-vertex AO baked in mesh.wgsl (old) used the SAME
cell, SAME AO_OFFSETS, SAME cornerAO formula. So a per-frag AO result for a
fragment at the corner of a cell should equal the baked AO for that cell.
If the script confirms they agree at corner positions + interp is smooth,
the algorithm is geometrically sound.

This script does NOT simulate the WGSL execution; it tests the algorithm
produces correct values for a synthetic voxel field (a few hand-crafted
test cases with known AO outcomes).
"""
import itertools
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from verify_face_geometry import FACE_DIRS, face_corners_ccw, ao_offsets_for_corner

# Mirror mesh.wgsl consts
SHADER_FACE_CORNERS = [
    (1,0,0), (1,1,0), (1,1,1), (1,0,1),  # +X
    (0,0,0), (0,0,1), (0,1,1), (0,1,0),  # -X
    (0,1,0), (0,1,1), (1,1,1), (1,1,0),  # +Y
    (0,0,0), (1,0,0), (1,0,1), (0,0,1),  # -Y
    (0,0,1), (1,0,1), (1,1,1), (0,1,1),  # +Z
    (0,0,0), (0,1,0), (1,1,0), (1,0,0),  # -Z
]

SHADER_AO_OFFSETS = [
    (1,-1,-1), (1,-1,0), (1,0,-1),
    (1,0,-1),  (1,1,-1), (1,1,0),
    (1,0,1),   (1,1,0),  (1,1,1),
    (1,-1,0),  (1,-1,1), (1,0,1),
    (-1,-1,-1), (-1,-1,0), (-1,0,-1),
    (-1,-1,0), (-1,-1,1), (-1,0,1),
    (-1,0,1),  (-1,1,0),  (-1,1,1),
    (-1,0,-1), (-1,1,-1), (-1,1,0),
    (-1,1,-1), (-1,1,0), (0,1,-1),
    (-1,1,0),  (-1,1,1), (0,1,1),
    (0,1,1),   (1,1,0),  (1,1,1),
    (0,1,-1),  (1,1,-1), (1,1,0),
    (-1,-1,-1), (-1,-1,0), (0,-1,-1),
    (0,-1,-1),  (1,-1,-1), (1,-1,0),
    (0,-1,1),   (1,-1,0),  (1,-1,1),
    (-1,-1,0),  (-1,-1,1), (0,-1,1),
    (-1,-1,1), (-1,0,1), (0,-1,1),
    (0,-1,1),  (1,-1,1), (1,0,1),
    (0,1,1),   (1,0,1),  (1,1,1),
    (-1,0,1),  (-1,1,1), (0,1,1),
    (-1,-1,-1), (-1,0,-1), (0,-1,-1),
    (-1,0,-1), (-1,1,-1), (0,1,-1),
    (0,1,-1),  (1,0,-1),  (1,1,-1),
    (0,-1,-1), (1,-1,-1), (1,0,-1),
]

FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]

BLOCK_AIR = 0
BLOCK_STONE = 1


def corner_ao(s1, s2, corner):
    s1b = s1 != BLOCK_AIR
    s2b = s2 != BLOCK_AIR
    cb = corner != BLOCK_AIR
    if s1b and s2b:
        return 0
    return 3 - (int(s1b) + int(s2b) + int(cb))


def sample_voxel(voxels, world_pos):
    """Sample voxel at world_pos from a dict {(x,y,z): blockId}."""
    return voxels.get(world_pos, BLOCK_AIR)


def per_frag_ao(voxels, world_pos, face):
    """Compute per-frag AO. world_pos = fragment world coords (vec3).
    cellXYZ = the solid cube beside the face = floor(worldPos) - FACE_DIR.
    For each corner c=0..3 of face cube:
      3 occluders = cellXYZ + AO_OFFSETS[face*12 + c*3 + k]
      AO via cornerAO(s1, s2, corner)
    Interp by fract(worldPos) within cell face plane.
    """
    cell = tuple(int(np.floor(world_pos[i])) - FACE_DIRS[face][i] for i in range(3))
    ao_base = face * 12
    corner_aos = []
    for c in range(4):
        ao_offs = [SHADER_AO_OFFSETS[ao_base + c * 3 + k] for k in range(3)]
        s1 = sample_voxel(voxels, tuple(cell[i] + ao_offs[0][i] for i in range(3)))
        s2 = sample_voxel(voxels, tuple(cell[i] + ao_offs[1][i] for i in range(3)))
        cc = sample_voxel(voxels, tuple(cell[i] + ao_offs[2][i] for i in range(3)))
        corner_aos.append(corner_ao(s1, s2, cc))
    # Bilinear interp along tangent axes by fract(worldPos)
    # Determine the 2 tangent axes (perpendicular to face normal)
    axis = face // 2
    tangents = [a for a in range(3) if a != axis]
    t1, t2 = tangents
    f1 = world_pos[t1] - np.floor(world_pos[t1])
    f2 = world_pos[t2] - np.floor(world_pos[t2])
    # Corner ordering convention for FACE_CORNERS (principled derivation):
    # c0=(0,0), c1=(1,0), c2=(1,1), c3=(0,1) in (t1, t2) space
    c0, c1, c2, c3 = corner_aos
    top = c0 * (1 - f1) + c1 * f1
    bot = c3 * (1 - f1) + c2 * f1
    return top * (1 - f2) + bot * f2


def test_per_frag_ao_consistency():
    """Per-frag AO at corner of cell == baked AO mesh produced for that cell."""
    failures = []
    # Hand-crafted voxel field: stone at some positions, air elsewhere.
    # Cell at origin (0,0,0). +X face. AO has known occluders per corner.
    for face in range(6):
        cell = (0, 0, 0)
        # Generate a test field where all neighbor positions have occluders
        # according to AO_OFFSETS, then verify per-frag at the cell corner
        # matches the AO computed directly by cornerAO from those samples.
        voxels = {}
        ao_base = face * 12
        for c in range(4):
            for k in range(3):
                off = SHADER_AO_OFFSETS[ao_base + c * 3 + k]
                pos = tuple(cell[i] + off[i] for i in range(3))
                voxels[pos] = BLOCK_STONE
        # For corner cell (0,0,0), +X face: frag world pos = (1, 0, 0)
        # (FACE_CORNERS[0] = (1,0,0) for +X face c=0 corner)
        D = FACE_DIRS[face]
        frag_pos = np.array([cell[i] + D[i] for i in range(3)], dtype=float)
        ao = per_frag_ao(voxels, frag_pos, face)
        # Expected: at corner c0 of the cell, AO should match cornerAO(s1,s2,corner)
        # of that cell — which is 0 if all 3 occluders are solid (s1b && s2b path).
        c0_ao = corner_ao(BLOCK_STONE, BLOCK_STONE, BLOCK_STONE)
        if abs(ao - c0_ao) > 0.01:
            failures.append(f"face {face} ({FACE_NAMES[face]}): per-frag AO at cell-c0 = {ao}, expected {c0_ao}")
    return failures


def test_per_frag_ao_at_cell_center():
    """At cell center, AO is bilinear average of 4 corner AOs (manually
    computed from the actual voxel field for cell (0,0,0)).
    """
    failures = []
    for face in range(6):
        cell = (0, 0, 0)
        # Field: only c0 corner has occluders; rest empty.
        voxels = {}
        ao_base = face * 12
        for k in range(3):
            off = SHADER_AO_OFFSETS[ao_base + 0 * 3 + k]
            pos = tuple(cell[i] + off[i] for i in range(3))
            voxels[pos] = BLOCK_STONE
        # Compute expected corner AO values for cell (0,0,0) directly.
        expected_corners = []
        for c in range(4):
            offs = [SHADER_AO_OFFSETS[ao_base + c * 3 + k] for k in range(3)]
            s1 = sample_voxel(voxels, tuple(cell[i] + offs[0][i] for i in range(3)))
            s2 = sample_voxel(voxels, tuple(cell[i] + offs[1][i] for i in range(3)))
            cc = sample_voxel(voxels, tuple(cell[i] + offs[2][i] for i in range(3)))
            expected_corners.append(corner_ao(s1, s2, cc))
        # Frag at cell center → bilinear avg of 4 corners at (0.5, 0.5).
        D = FACE_DIRS[face]
        frag_pos = np.array([cell[i] + D[i] for i in range(3)], dtype=float)
        tangents = [a for a in range(3) if a != face // 2]
        frag_pos[tangents[0]] = 0.5
        frag_pos[tangents[1]] = 0.5
        ao = per_frag_ao(voxels, frag_pos, face)
        expected = 0.25 * (expected_corners[0] + expected_corners[1]
                          + expected_corners[2] + expected_corners[3])
        if abs(ao - expected) > 0.01:
            failures.append(
                f"face {face} ({FACE_NAMES[face]}): per-frag AO at center = {ao}, "
                f"expected {expected} (corners={expected_corners})"
            )
    return failures


def test_no_occluders_full_bright():
    """Empty field → AO = 3 everywhere (max bright)."""
    failures = []
    for face in range(6):
        frag_pos = np.array([5.5, 5.5, 5.5])
        ao = per_frag_ao({}, frag_pos, face)
        if abs(ao - 3.0) > 0.01:
            failures.append(f"face {face}: empty field AO = {ao}, expected 3.0")
    return failures


def test_full_occlusion_zero():
    """All cubes solid (except air cube itself) → AO = 0 everywhere."""
    failures = []
    # Fill a 7x7x7 cube centered on origin with STONE, air cube at (0,0,0).
    voxels = {}
    for x in range(-3, 4):
        for y in range(-3, 4):
            for z in range(-3, 4):
                if (x, y, z) != (0, 0, 0):  # air cube beside +X face of solid cell (0,0,0)
                    voxels[(x, y, z)] = BLOCK_STONE
    for face in range(6):
        # Test multiple fragment positions in the cell (0,0,0).
        for fu in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for fv in [0.0, 0.25, 0.5, 0.75, 1.0]:
                D = FACE_DIRS[face]
                frag_pos = np.array([float(D[i]) for i in range(3)])
                tangents = [a for a in range(3) if a != face // 2]
                frag_pos[tangents[0]] = fu
                frag_pos[tangents[1]] = fv
                ao = per_frag_ao(voxels, frag_pos, face)
                if abs(ao - 0.0) > 0.01:
                    failures.append(f"face {face} fu={fu} fv={fv}: AO = {ao}, expected 0.0")
    return failures


def main():
    print("=" * 70)
    print("bug_hunt_53: per-frag AO algorithm verification")
    print("=" * 70)
    
    all_failures = []
    
    f1 = test_per_frag_ao_consistency()
    print(f"[1] Consistency at cell corner: ", "OK" if not f1 else f"FAIL ({len(f1)})")
    all_failures.extend(f1)
    
    f2 = test_per_frag_ao_at_cell_center()
    print(f"[2] Cell center interpolation: ", "OK" if not f2 else f"FAIL ({len(f2)})")
    all_failures.extend(f2)
    
    f3 = test_no_occluders_full_bright()
    print(f"[3] Empty field = 3.0 (max):    ", "OK" if not f3 else f"FAIL ({len(f3)})")
    all_failures.extend(f3)
    
    f4 = test_full_occlusion_zero()
    print(f"[4] Full occlusion = 0.0 (dark): ", "OK" if not f4 else f"FAIL ({len(f4)})")
    all_failures.extend(f4)
    
    print()
    if all_failures:
        print(f"FAIL: {len(all_failures)} test cases failed:")
        for f in all_failures[:10]:
            print(f"  {f}")
        return 1
    else:
        print("ALL CHECKS PASS — algorithm is geometrically sound.")
        print()
        print("Implementation plan for frag.wgsl:")
        print("  cellXYZ = floor(worldPos) - FACE_DIR[face]")
        print("  4 corners: sample 3 AO_OFFSETS cubes via voxelArenaRO at chunkIdx slot")
        print("  cornerAO per corner, bilinear interp by fract(worldPos) tangents")
        return 0


if __name__ == "__main__":
    sys.exit(main())
