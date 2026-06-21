#!/usr/bin/env python3
"""
verify_greedy_ao.py — bug_hunt_52

Verify AO sampling is geometrically correct for merged greedy rect corners.

AO_OFFSETS are authored relative to the voxel that "owns" the face (lp).
For a single-voxel face, lp is the voxel, and AO_OFFSETS sample 3 occluder
cubes that share the corner vertex at lp + FACE_CORNERS[c].

For a merged rect, the mesher uses lp_corner = cell at (cell_u[c], cell_v[c])
which is a CORNER of the rect, not the face-owning voxel. AO_OFFSETS are
still applied as lp_corner + AO_OFFSETS[...].

Question: does lp_corner + AO_OFFSETS[...] still sample the 3 occluder cubes
that share the corner vertex at lp_corner + FACE_CORNERS[c]?

Answer should be YES — AO_OFFSETS are relative offsets, so they work from
any base cell that contains the corner vertex. But let's verify.

Also check: are there any faces where the AO_OFFSETS convention differs
from what the greedy mesher assumes?
"""
import itertools
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from verify_face_geometry import FACE_DIRS, face_corners_ccw, ao_offsets_for_corner, tangent_axes

# Verbatim from mesh.wgsl
SHADER_FACE_CORNERS = [
    (1,0,0), (1,1,0), (1,1,1), (1,0,1),  # +X
    (0,0,0), (0,0,1), (0,1,1), (0,1,0),  # -X
    (0,1,0), (0,1,1), (1,1,1), (1,1,0),  # +Y
    (0,0,0), (1,0,0), (1,0,1), (0,0,1),  # -Y
    (0,0,1), (1,0,1), (1,1,1), (0,1,1),  # +Z
    (0,0,0), (0,1,0), (1,1,0), (1,0,0),  # -Z
]

SHADER_AO_OFFSETS = [
    # +X face (f=0): 4 corners × 3 offsets
    (1,-1,-1), (1,-1,0), (1,0,-1),
    (1,0,-1),  (1,1,-1), (1,1,0),
    (1,0,1),   (1,1,0),  (1,1,1),
    (1,-1,0),  (1,-1,1), (1,0,1),
    # -X (f=1)
    (-1,-1,-1), (-1,-1,0), (-1,0,-1),
    (-1,-1,0), (-1,-1,1), (-1,0,1),
    (-1,0,1),  (-1,1,0),  (-1,1,1),
    (-1,0,-1), (-1,1,-1), (-1,1,0),
    # +Y (f=2)
    (-1,1,-1), (-1,1,0), (0,1,-1),
    (-1,1,0),  (-1,1,1), (0,1,1),
    (0,1,1),   (1,1,0),  (1,1,1),
    (0,1,-1),  (1,1,-1), (1,1,0),
    # -Y (f=3)
    (-1,-1,-1), (-1,-1,0), (0,-1,-1),
    (0,-1,-1),  (1,-1,-1), (1,-1,0),
    (0,-1,1),   (1,-1,0),  (1,-1,1),
    (-1,-1,0),  (-1,-1,1), (0,-1,1),
    # +Z (f=4)
    (-1,-1,1), (-1,0,1), (0,-1,1),
    (0,-1,1),  (1,-1,1), (1,0,1),
    (0,1,1),   (1,0,1),  (1,1,1),
    (-1,0,1),  (-1,1,1), (0,1,1),
    # -Z (f=5)
    (-1,-1,-1), (-1,0,-1), (0,-1,-1),
    (-1,0,-1), (-1,1,-1), (0,1,-1),
    (0,1,-1),  (1,0,-1),  (1,1,-1),
    (0,-1,-1), (1,-1,-1), (1,0,-1),
]

SWAP_FACES = {1, 2, 5}
FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]


def verify_ao_for_merged_rect(f, u0, v0, w, h, ly):
    """For a merged rect on face f, verify that AO_OFFSETS applied to lp_corner
    sample the 3 occluder cubes that actually share the corner vertex.

    The corner vertex is at: lp_corner + FACE_CORNERS[f*4+c]
    The 3 occluder cubes should be the 3 cubes (not the face-neighbor) that
    share that vertex and are on the outside-face side.

    AO_OFFSETS[ao_base + c*3 + k] gives 3 cube offsets relative to lp_corner.
    So the occluder cube positions are: lp_corner + AO_OFFSETS[...]
    """
    axis = f // 2
    D = FACE_DIRS[f]
    failures = []
    
    # cell assignment (with swap_uv fix)
    if f in SWAP_FACES:
        cell_u = [u0, u0, u0 + w - 1, u0 + w - 1]
        cell_v = [v0, v0 + h - 1, v0 + h - 1, v0]
    else:
        cell_u = [u0, u0 + w - 1, u0 + w - 1, u0]
        cell_v = [v0, v0, v0 + h - 1, v0 + h - 1]
    
    def axis_voxel_coord(axis, ly, u, v):
        if axis == 0: return np.array([ly, u, v])
        if axis == 1: return np.array([u, ly, v])
        return np.array([u, v, ly])
    
    ao_base = (f * 4) * 3
    for c in range(4):
        cu = cell_u[c]
        cv = cell_v[c]
        cell_coord = axis_voxel_coord(axis, ly, cu, cv)
        lp_corner = cell_coord  # in voxel space
        
        corner_off = np.array(SHADER_FACE_CORNERS[f * 4 + c])
        corner_vertex = lp_corner + corner_off
        
        # The 3 AO offsets for this corner
        ao_offs = [np.array(SHADER_AO_OFFSETS[ao_base + c * 3 + k]) for k in range(3)]
        occluder_positions = [lp_corner + off for off in ao_offs]
        
        # Verify: each occluder cube shares the corner vertex
        for k, occ in enumerate(occluder_positions):
            # Cube at position p spans [p, p+1]^3. It contains vertex v if
            # v[i] >= p[i] and v[i] <= p[i]+1 for all i.
            contains = all(
                corner_vertex[i] >= occ[i] and corner_vertex[i] <= occ[i] + 1
                for i in range(3)
            )
            if not contains:
                failures.append({
                    'face': f, 'corner': c, 'k': k,
                    'lp_corner': lp_corner.tolist(),
                    'corner_vertex': corner_vertex.tolist(),
                    'occluder': occ.tolist(),
                    'issue': 'occluder does not share corner vertex',
                })
        
        # Verify: occluders are on the outside-face side.
        # For +face (D[axis]=+1): occluder x = lp_corner.x + 1 (FACE_CORNERS.x=1, so vertex x=lp+1, occ same)
        # For -face (D[axis]=-1): occluder x = lp_corner.x - 1 (FACE_CORNERS.x=0, so vertex x=lp+0, occ at lp-1)
        # Rule: occluder D-axis = lp_corner[D-axis] + D[axis]
        axis_idx = next(i for i, d in enumerate(D) if d != 0)
        s = D[axis_idx]
        expected_occ_axis = lp_corner[axis_idx] + s
        for k, occ in enumerate(occluder_positions):
            if occ[axis_idx] != expected_occ_axis:
                failures.append({
                    'face': f, 'corner': c, 'k': k,
                    'occluder': occ.tolist(),
                    'expected_axis_val': expected_occ_axis,
                    'issue': f'occluder D-axis={occ[axis_idx]}, expected {expected_occ_axis} (outside face side)',
                })
        
        # Verify: occluder is NOT the face-neighbor (lp_corner + D)
        face_neighbor = lp_corner + np.array(D)
        for k, occ in enumerate(occluder_positions):
            if np.array_equal(occ, face_neighbor):
                failures.append({
                    'face': f, 'corner': c, 'k': k,
                    'occluder': occ.tolist(),
                    'issue': 'occluder IS the face-neighbor (should be excluded)',
                })
    
    return failures


def main():
    print("=" * 70)
    print("bug_hunt_52: AO sampling correctness for merged greedy rect corners")
    print("=" * 70)
    
    all_failures = []
    test_rects = [(2, 3, 4, 5), (0, 0, 16, 16), (5, 7, 1, 1), (3, 4, 8, 1), (1, 2, 1, 9)]
    
    for f in range(6):
        for (u0, v0, w, h) in test_rects:
            for ly in [0, 5, 15]:
                fails = verify_ao_for_merged_rect(f, u0, v0, w, h, ly)
                all_failures.extend(fails)
    
    if all_failures:
        print(f"[FAIL] {len(all_failures)} AO sampling errors:")
        for fail in all_failures[:15]:
            print(f"  face {fail['face']} ({FACE_NAMES[fail['face']]}) c{fail['corner']} k{fail['k']}: {fail['issue']}")
            if 'occluder' in fail:
                print(f"    occluder={fail['occluder']}, lp_corner={fail.get('lp_corner','?')}, vertex={fail.get('corner_vertex','?')}")
        if len(all_failures) > 15:
            print(f"  ... and {len(all_failures) - 15} more")
    else:
        print("[ OK ] AO_OFFSETS correctly sample 3 occluder cubes at all merged rect corners")
        print("       for all 6 faces × 5 rect shapes × 3 slices.")
        print()
        print("CONCLUSION: AO sampling is geometrically correct for merged rects.")
        print("Lighting issue is NOT AO sampling — likely AO interpolation loss")
        print("(greedy merge: 4 corner AO values across entire rect, interior")
        print("per-cell AO variation is lost in linear interpolation).")
        print()
        print("This is a fundamental greedy meshing tradeoff, not a bug.")
        print("Fix options:")
        print("  a) Accept — standard greedy mesh behavior (0fps, Minecraft itself)")
        print("  b) Don't merge cells with different AO → reduces merge effectiveness")
        print("  c) Per-edge AO breakpoints — emit extra verts where AO changes")
        print("     along rect edges (complex, partially defeats greedy mesh purpose)")
    
    return 1 if all_failures else 0


if __name__ == "__main__":
    sys.exit(main())
