#!/usr/bin/env python3
"""
verify_face_geometry.py
Generates the FACE_CORNERS (24 vec3) and AO_OFFSETS (72 vec3) lookup tables
for mesh.wgsl from geometric first principles.

Per AGENTS.md mandate: linear algebra / lookup tables MUST be Python-generated,
not hand-reasoned. Output is WGSL syntax ready to paste into mesh.wgsl.

Algorithm:
- FACE_DIR[6] = 6 unit-axis normals.
- For each face F with direction D:
    - The 2 axes perpendicular to D are the *tangent* axes.
    - FACE_CORNERS = 4 corner vertices of the face quad, CCW from outside.
      'Outside' = looking back along -D axis. Corner=(D_axis=±1, tangents∈{0,1}).
    - For each corner vertex V, the 3 AO occluder cubes are the 3 cubes that:
        (a) share the corner vertex V,
        (b) are on the outside-face side (have component == D on D's axis, i.e.
            they are at +1 along D from the source voxel lp),
        (c) are NOT the face-neighbor cube directly across the face
            (which is known AIR after the mesher's cull test).
      The 3 surviving cubes = 2 edge-neighbors + 1 diagonal.

Conventions:
- Cube center at integer (x,y,z) spans [x,x+1]×[y,y+1]×[z,z+1]. So vertex (1,1,0)
  is shared by the 8 cubes at positions (0..1, 0..1, 0..-1) etc.
- AO_OFFSETS give cube positions *relative to lp* (the source voxel).

Run:
    python3 tools/verify_face_geometry.py
"""
import itertools
import numpy as np

# Face enum (must match common.wgsl faceNormal):
#   0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
FACE_DIRS = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
]
FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]


def tangent_axes(D):
    """Return the 2 axis indices perpendicular to D."""
    axis = next(i for i, c in enumerate(D) if c != 0)
    return [a for a in range(3) if a != axis]


def face_corners_ccw(D):
    """4 corner vertices of the face quad with normal D, CCW viewed from outside.

    Outside = looking back along -D. For a +X face, +Y is up, +Z is to the LEFT
    when looking from +X back (right-handed coord system).

    Returns 4 vertices of form: D's axis = sign(D), other 2 axes ∈ {0,1}.
    """
    axis = next(i for i, c in enumerate(D) if c != 0)
    t1, t2 = tangent_axes(D)
    s = D[axis]  # +1 or -1

    # Build corner vertex: component on D-axis = sign(D); tangents ∈ {0,1}
    # Ordering: CCW from outside (looking back along -D).
    # Right-handed: outside view has +t1 up, +t2 to the LEFT.
    # CCW from outside: top-right, top-left, bottom-left, bottom-right
    # = (t1=1, t2=0), (t1=1, t2=1), (t1=0, t2=1), (t1=0, t2=0)
    order = [(1, 0), (1, 1), (0, 1), (0, 0)]

    corners = []
    for c1, c2 in order:
        v = [0, 0, 0]
        v[axis] = s
        v[t1] = c1
        v[t2] = c2
        corners.append(tuple(v))
    return corners


def ao_offsets_for_corner(D, corner):
    """3 AO occluder cubes for a face with normal D at a given corner vertex.

    Args:
        D: face direction (unit axis vector with one ±1 component).
        corner: 3-tuple, the corner vertex position relative to lp.
            Has D's axis set to sign(D), other 2 ∈ {0,1}.

    Returns: list of 3 cube positions relative to lp.
    """
    axis = next(i for i, c in enumerate(D) if c != 0)
    t1, t2 = tangent_axes(D)

    # The 8 cubes that share vertex `corner` are at positions
    # corner + delta where delta components ∈ {-1, 0}.
    # (Because cube at integer p spans [p, p+1]; vertex at corner is its
    #  low corner. Cubes containing it are at corner - {0 or 1} per axis.)
    deltas = list(itertools.product({0, -1}, repeat=3))

    # The face-neighbor cube = the cube at delta[axis] = -1 along D's axis
    # (so its center is one step in the +D direction from lp).
    # Wait — actually the face-neighbor cube is at corner + delta where
    # delta[axis] = -1 (so delta = (-1 or 0, ...), and the cube position
    # is corner + delta which has D-axis component = s + (-1) = s-1 = 0 if s=1,
    # i.e. the cube center is at axis component 0 = the FACE_NEIGHBOR cube (lp
    # itself)! No that's the source voxel cube.
    #
    # Let me rethink: cube at integer p spans [p, p+1]. Vertex at corner is
    # shared by cubes at p = corner + delta where delta ∈ {-1, 0}^3 (so the
    # cube spans [corner+delta, corner+delta+1] which contains vertex `corner`).
    #
    # For +X face (D=+X, axis=0, s=+1), corner = (1, 1, 0) (say). Cubes sharing
    # this vertex are at p = (1,1,0)+delta where delta ∈ {-1,0}^3:
    #   (0,0,-1), (1,0,-1), (0,1,-1), (1,1,-1), (0,0,0), (1,0,0), (0,1,0), (1,1,0)
    # Face-neighbor cube = lp + D = (0,0,0)+(1,0,0) = (1,0,0). Yes!
    # Outside-face cubes (D-axis component of p == s, i.e. p[axis] = 1):
    #   (1,0,-1), (1,1,-1), (1,0,0), (1,1,0)
    # Exclude face-neighbor (1,0,0):
    #   (1,0,-1), (1,1,-1), (1,1,0)  ← 3 occluder cubes for corner (1,1,0). ✓

    neighbor = list(D)  # face-neighbor at (D-axis=s, others=0): equal to D itself
    face_neighbor = tuple(neighbor)  # = (D_x, D_y, D_z)

    edges = []      # occluder cubes differing from face-neighbor on exactly 1 tangent axis
    diagonal = None  # occluder differing on both tangent axes
    for delta in deltas:
        p = tuple(corner[i] + delta[i] for i in range(3))
        # must share vertex (assumed by construction)
        # Outside-face side: p[axis] == s
        if p[axis] != corner[axis]:
            continue
        # exclude the face-neighbor cube itself
        if p == face_neighbor:
            continue
        # compare to face-neighbor on the 2 tangent axes
        d_t1 = p[t1] - face_neighbor[t1]
        d_t2 = p[t2] - face_neighbor[t2]
        nonzero_t = (1 if d_t1 != 0 else 0) + (1 if d_t2 != 0 else 0)
        if nonzero_t == 1:
            edges.append(p)
        elif nonzero_t == 2:
            diagonal = p
        else:
            raise AssertionError(
                f"occluder {p} has zero tangent delta from face-neighbor {face_neighbor}"
            )

    if len(edges) != 2:
        raise AssertionError(
            f"Expected 2 edge occluders for D={D} corner={corner}, got {len(edges)}: {edges}"
        )
    if diagonal is None:
        raise AssertionError(f"No diagonal occluder for D={D} corner={corner}")
    # cornerAO(s1, s2, corner): s1=side1=edge1, s2=side2=edge2, corner=diagonal.
    return [edges[0], edges[1], diagonal]


def emit_wgsl():
    lines = []
    lines.append("// AUTO-GENERATED by tools/verify_face_geometry.py — do not hand-edit.")
    lines.append("// FACE_DIR[6] (also defined in mesh.wgsl as inline fn):")
    lines.append("const FACE_DIR : array<vec3<i32>, 6> = array<vec3<i32>, 6>(")
    for D in FACE_DIRS:
        lines.append(f"    vec3<i32>({D[0]:+d},{D[1]:+d},{D[2]:+d}),")
    lines.append(");")
    lines.append("")

    lines.append("// FACE_CORNERS[24]: per-face, 4 corner offsets (CCW from outside).")
    lines.append("// Index by face * 4 + corner_idx (0..3).")
    lines.append("const FACE_CORNERS : array<vec3<i32>, 24> = array<vec3<i32>, 24>(")
    for fi, D in enumerate(FACE_DIRS):
        corners = face_corners_ccw(D)
        for c in corners:
            lines.append(f"    vec3<i32>({c[0]:+d},{c[1]:+d},{c[2]:+d}),")
    lines.append(");")
    lines.append("")

    lines.append("// AO_OFFSETS[72]: per-face, per-corner, 3 occluder cube offsets.")
    lines.append("// Index by (face * 4 + corner_idx) * 3 + (0=s1, 1=s2, 2=corner).")
    lines.append("const AO_OFFSETS : array<vec3<i32>, 72> = array<vec3<i32>, 72>(")
    for fi, D in enumerate(FACE_DIRS):
        corners = face_corners_ccw(D)
        for ci, corner in enumerate(corners):
            offs = ao_offsets_for_corner(D, corner)
            # Each occluder is a cube position relative to lp, i.e. an AO_OFFSET.
            for o in offs:
                lines.append(f"    vec3<i32>({o[0]:+d},{o[1]:+d},{o[2]:+d}),")
    lines.append(");")

    return "\n".join(lines)


def emit_json():
    """JSON dump for the re-derivation test in tests/mesh.test.ts to compare against."""
    import json
    out = {"FACE_DIRS": FACE_DIRS, "FACE_CORNERS": [], "AO_OFFSETS": []}
    for D in FACE_DIRS:
        for c in face_corners_ccw(D):
            out["FACE_CORNERS"].append(list(c))
    for D in FACE_DIRS:
        for corner in face_corners_ccw(D):
            for o in ao_offsets_for_corner(D, corner):
                out["AO_OFFSETS"].append(list(o))
    return json.dumps(out, indent=2)


if __name__ == "__main__":
    wgsl = emit_wgsl()
    print(wgsl)
    print()
    print("// --- JSON dump for tests/mesh.test.ts ---")
    print(emit_json())
