#!/usr/bin/env python3
"""
verify_ao_offsets.py — bug_hunt_73

Re-derive AO_OFFSETS table to match the shader's existing FACE_CORNERS
convention (vertex at lp + face_corner, offsets in {0,1}^3 per axis:
+face→1, -face→0). Outputs uniform [edge1, edge2, diagonal] order per
corner so the frag.wgsl cornerAO(s1, s2, cc) call receives the two EDGE
occluders as s1/s2 (the "if both sides solid → fully occluded" early-
return), and the diagonal as cc.

The old AO_OFFSETS table had non-uniform intra-corner ordering — diagonal
cell at varying k index per corner → cornerAO's early-return fired on
(diag, edge) pairs instead of (edge, edge) → wrong-position dark spots.

Algorithm per face f, corner c:
  1. corner vertex V = SHADER_FACE_CORNERS[f*4+c]  (offset from lp, ∈ {0,1}^3)
  2. face direction D = FACE_DIRS[f]
  3. The 8 cubes that share V are at V + delta, delta ∈ {-1, 0}^3
     (each cube spans [V+delta, V+delta+1] and contains vertex V).
     But V itself lies on the boundary of lp; cubes relative to lp are at
     offset (V + delta) - 0 = V + delta (since both V and delta are in lp's
     local frame already).
  4. Filter to "outside-face" cubes: those whose center-axis component along
     the face axis is on the face-neighbor side (i.e., cube center is further
     along D than lp's center).
     - For +X face: lp axis-x center = 0 (lp is at origin in this offset
       frame). Face-neighbor cube = (1, 0, 0). Outside-face cubes have
       offset.x = 1 (= sign(+1) = +1).
     - For -X face: face-neighbor cube = (-1, 0, 0). Outside-face cubes have
       offset.x = -1.
     Generalize: outside-face ⇔ offset[axis] == D[axis].
     (D[axis] = ±1 for the signed face direction.)
  5. Exclude the face-neighbor cube itself (D, 0, 0).
  6. Among remaining 3 cubes:
       - Edges (2): differ from face-neighbor on exactly 1 tangent axis.
       - Diagonal (1): differs from face-neighbor on both tangent axes.
  7. Emit in order [edge1, edge2, diagonal] — uniform across all corners.

Run: python3 tools/verify_ao_offsets.py
"""
import itertools

# Mirror common.wgsl's FACE_CORNERS exactly (24 entries, 4 per face).
# Convention: cube at integer lp spans [lp, lp+1]^3. Face-axis component:
# +face → 1 (high side), -face → 0 (low side). Tangent components ∈ {0, 1}.
SHADER_FACE_CORNERS = [
    # +X (f=0): face plane at x = lp.x + 1; corner.x = 1, tangents 0..1.
    (1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1),
    # -X (f=1): face plane at x = lp.x; corner.x = 0, tangents 0..1.
    (0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
    # +Y (f=2): face plane at y = lp.y + 1; corner.y = 1.
    (0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0),
    # -Y (f=3): face plane at y = lp.y; corner.y = 0.
    (0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1),
    # +Z (f=4): face plane at z = lp.z + 1; corner.z = 1.
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    # -Z (f=5): face plane at z = lp.z; corner.z = 0.
    (0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0),
]

FACE_DIRS = [
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
]
FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]


def ao_offsets_for_corner(face: int, corner):
    """Compute 3 occluder cube offsets for given face and corner vertex.

    Args:
        face: face index 0..5.
        corner: 3-tuple, the corner vertex position relative to lp (in
               SHADER convention: offsets in {0,1}^3).

    Returns: list of 3 offsets [edge1, edge2, diagonal], each a 3-tuple
             relative to lp.
    """
    D = FACE_DIRS[face]
    axis = next(i for i, c in enumerate(D) if c != 0)  # face axis index
    tangents = [a for a in range(3) if a != axis]
    t1, t2 = tangents
    s = D[axis]  # +1 or -1

    # The 8 cubes sharing vertex `corner` are at corner + delta where delta
    # components ∈ {-1, 0} (because cube at integer p spans [p, p+1], so
    # vertex at corner is the LOW corner of cube at `corner` and the HIGH
    # corner of cube at `corner - 1` along each axis).
    deltas = list(itertools.product({0, -1}, repeat=3))

    # Face-neighbor cube (the AIR voxel across the face from lp) is at
    # lp + D, which in lp-relative offset = D itself.
    face_neighbor_offset = D  # = (D_x, D_y, D_z) = (±1, 0, 0) or similar

    edges = []
    diagonal = None
    for delta in deltas:
        # Cube position relative to lp = corner + delta (since corner was in
        # lp-relative offset frame, and delta is the offset to move from the
        # vertex to the cube's low corner).
        cube_offset = tuple(corner[i] + delta[i] for i in range(3))
        # Outside-face filter: cube must be on the side of the face plane
        # that's outside lp (i.e., its center is at face-neighbor level).
        # face-neighbor's axis component = D[axis] = ±1. So:
        if cube_offset[axis] != D[axis]:
            continue
        # Skip the face-neighbor cube itself.
        if cube_offset == face_neighbor_offset:
            continue
        # Compare to face-neighbor on tangent axes to classify edge vs diag.
        d_t1 = cube_offset[t1] - face_neighbor_offset[t1]
        d_t2 = cube_offset[t2] - face_neighbor_offset[t2]
        nonzero_t = (1 if d_t1 != 0 else 0) + (1 if d_t2 != 0 else 0)
        if nonzero_t == 1:
            edges.append(cube_offset)
        elif nonzero_t == 2:
            diagonal = cube_offset
        else:
            raise AssertionError(
                f"face {face} corner {corner}: occluder {cube_offset} has zero "
                f"tangent delta from face-neighbor {face_neighbor_offset}"
            )

    if len(edges) != 2:
        raise AssertionError(
            f"Expected 2 edge occluders for face={face} ({FACE_NAMES[face]}) "
            f"corner={corner}, got {len(edges)}: {edges}"
        )
    if diagonal is None:
        raise AssertionError(
            f"No diagonal occluder for face={face} ({FACE_NAMES[face]}) corner={corner}"
        )

    # Uniform order: [edge1, edge2, diagonal].
    return [edges[0], edges[1], diagonal]


def emit_wgsl():
    lines = []
    lines.append("// AO_OFFSETS[72]: per-face, per-corner, 3 occluder cube offsets.")
    lines.append("// Index by (face * 4 + corner_idx) * 3 + (0=edge1, 1=edge2, 2=diagonal).")
    lines.append("// bug_hunt_73: uniform [edge, edge, diag] order so frag.wgsl's")
    lines.append("// cornerAO(s1, s2, cc) receives edges as s1/s2 (the 'both sides solid")
    lines.append("// → fully occluded' early-return) and diagonal as cc — regardless")
    lines.append("// of which corner is being shaded.")
    lines.append("const AO_OFFSETS : array<vec3<i32>, 72> = array<vec3<i32>, 72>(")
    for fi in range(6):
        for ci in range(4):
            corner = SHADER_FACE_CORNERS[fi * 4 + ci]
            offs = ao_offsets_for_corner(fi, corner)
            for o in offs:
                lines.append(f"    vec3<i32>({o[0]},{o[1]},{o[2]}),")
    lines.append(");")
    return "\n".join(lines)


def main():
    print(emit_wgsl())
    # Sanity: every face f has exactly 3 occluders per corner, no overlap
    # between face-neighbor and occluders.
    for fi in range(6):
        for ci in range(4):
            corner = SHADER_FACE_CORNERS[fi * 4 + ci]
            offs = ao_offsets_for_corner(fi, corner)
            D = FACE_DIRS[fi]
            for o in offs:
                if o == D:
                    raise AssertionError(
                        f"face {fi} corner {ci}: occluder {o} == face-neighbor!"
                    )
    print("// Sanity check passed: 6 faces × 4 corners × 3 occluders, none == face-neighbor.")


if __name__ == "__main__":
    main()
