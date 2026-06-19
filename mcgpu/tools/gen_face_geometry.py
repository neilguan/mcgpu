#!/usr/bin/env python3
"""Linear-algebra face geometry generator.

For each of the 6 cube faces:
  - Derive u_axis and v_axis so that:
    1. u x v = face normal (right-handed winding, CCW from outside).
    2. For SIDE faces (+/-X, +/-Z): v_axis points along world -Y direction
       (so texture image-V axis, which goes image-top=0 -> image-bottom=1,
       aligns with world bottom direction = -Y). That puts grass at the
       top of the block in world. (uses anchor=Y=1 for that side.)
    3. For TOP and BOTTOM faces: v_axis along world -Z (arbitrary).
  - Clamp/rotate anchor so all 4 corners stay within [0,1]^3.
  - Generate FACE_CORNERS (CCW order), FACE_UV per-face (image-V axis aligned),
    and AO_OFFSETS (face-plane neighbors of each corner).

The output replaces the auto-generated section of shaders/mesh.comp.glsl.

Run with `--diff` to print coincidences with existing constants without writing.
"""

import numpy as np
import sys

# Face spec: name, normal, axis_hint = preferred u_axis (we may pick another if needed).
# For side faces we will rotate to align v_axis with world -Y.
FACES_SPEC = [
    ("+X", np.array([1, 0, 0]), "side"),
    ("-X", np.array([-1, 0, 0]), "side"),
    ("+Y", np.array([0, 1, 0]), "topb"),
    ("-Y", np.array([0, -1, 0]), "topb"),
    ("+Z", np.array([0, 0, 1]), "side"),
    ("-Z", np.array([0, 0, -1]), "side"),
]
Y_UP = np.array([0, 1, 0])
Z_FWD = np.array([0, 0, 1])
CORNER_UV = [(0, 0), (1, 0), (1, 1), (0, 1)]


def cross(a, b):
    return np.cross(a, b).astype(int)


def find_uv_axes(normal, hint):
    """Solve for u, v with u x v = normal, with v aligned to preferred world axis.
    Returns (u_axis, v_axis)."""
    if hint == "side":
        # Try v_axis = -Y. u_axis = v x normal? really need u x v = normal so u = normal x v (wait,
        # for right-handed system: u x v = normal -> u = v x normal? Let's check:
        #  v x normal = (-1)*cross(u, v) = -1*normal? Actually if u x v = n, then v x u = -n.
        #  To get u from v and n: u must be such that u x v = n. We can use u = (v x n) (since
        # (v x n) x v = n - v(n . v) [jacobi-like]). Simpler approach: try several u vectors.
        candidates_v = [-Y_UP, Y_UP]
        candidates_u = [Z_FWD, -Z_FWD, np.array([1, 0, 0]), np.array([-1, 0, 0])]
        for v in candidates_v:
            for u in candidates_u:
                if np.dot(cross(u, v), normal) > 0 and not np.any(
                    (u == normal) | (v == normal) | (u == v)
                ):
                    return u.astype(int), v.astype(int)
    # For top/bottom faces, pick u = +X, v = +Z; rotate to match winding.
    u = np.array([1, 0, 0]).astype(int)
    v = np.array([0, 0, 1]).astype(int)
    return u, v


def pick_anchor(normal, u, v):
    """Anchor is a cube corner that lies ON the face plane (it must satisfy
    anchor . normal == 0 for -n faces, or == 1 for +n faces), and walking
    by u and v must keep all 4 corners inside [0,1]^3."""
    want = (
        1 if normal.max() > 0 else 0
    )  # +n faces want anchor dotted with normal = 1; -n want = 0
    for fx, fy, fz in [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ]:
        a = np.array([fx, fy, fz], dtype=int)
        if int(a @ normal) != want:
            continue  # not on this face plane
        corners = [a, a + u, a + u + v, a + v]
        if all(
            np.all((c >= 0) & (c <= 1)) and int(c @ normal) == want for c in corners
        ):
            return a
    raise RuntimeError(f"Could not find anchor for normal={normal} u={u} v={v}")


def corner_pos(anchor, u, v, cu, cv):
    return anchor + cu * u + cv * v


def ao_neighbors(anchor, u, v, cu, cv):
    du = +1 if cu == 0 else -1
    dv = +1 if cv == 0 else -1
    s1 = anchor + du * u
    s2 = anchor + dv * v
    cc = anchor + du * u + dv * v
    return s1, s2, cc


def render_face_ascii(name, normal, anchor, u, v):
    print(f"Face {name} (normal={tuple(normal)}):")
    # Draw a 2x2 grid (4 corners with their cu=cv=0/1 values + UV assignments)
    grid = [["." for _ in range(3)] for _ in range(3)]
    corners = [
        ((0, 0), corner_pos(anchor, u, v, 0, 0), CORNER_UV[0]),
        ((1, 0), corner_pos(anchor, u, v, 1, 0), CORNER_UV[1]),
        ((1, 1), corner_pos(anchor, u, v, 1, 1), CORNER_UV[2]),
        ((0, 1), corner_pos(anchor, u, v, 0, 1), CORNER_UV[3]),
    ]
    for (cu, cv), c, uv in corners:
        x = cu * 2  # grid-x: 0 or 2 (left/right)
        y = cv * 2  # grid-y: 0 or 2 (top/bottom)
        # For side faces portrait, world-Y up means high cv (which represents +Y direction)
        # goes to grid row. We use grid[y][x] = cu_idx.
        # Actually if cv axis is on world -Y (our intent for side faces), increasing cv
        # moves down in world. So at cv=0 (anchor side, Y-high), grid-top; cv=1 (Y-low),
        # grid-bottom. Therefore grid_y = cv*2 uses natural image-y.
        if y == 0:
            label = f"u{uv[0]}v{uv[1]}"  # top corner
        else:
            label = f"u{uv[0]}v{uv[1]}"
        grid[y][x] = label
    for row in grid:
        print("  " + " | ".join(row))


def main():
    diff = "--diff" in sys.argv

    if diff:
        from pathlib import Path
        import re

        p = Path(__file__).resolve().parent.parent / "shaders" / "mesh.comp.glsl"
        src = p.read_text()
        m = re.search(r"FACE_DIR\[6\][^=]*=\s*ivec3\[6\]\(([^)]+)\)", src, re.DOTALL)
        print("Reading existing mesh.comp.glsl constants:")
        print(
            "  Dirs:  ",
            re.findall(r"ivec3\((-?\d+),(-?\d+),(-?\d+)\)", m.group(1))
            if m
            else "miss",
        )
        return

    # Compute faces.
    faces = []
    for name, normal, hint in FACES_SPEC:
        u, v = find_uv_axes(normal, hint)
        if cross(u, v).tolist() != normal.tolist():
            # brute force search for some u, v pair that satisfies: u x v = normal,
            # v aligned with +/-Y if hint=="side".
            candidates_u = [
                np.array([1, 0, 0]),
                np.array([-1, 0, 0]),
                np.array([0, 0, 1]),
                np.array([0, 0, -1]),
                np.array([0, 1, 0]),
                np.array([0, -1, 0]),
            ]
            candidates_v = (
                [-Y_UP, Y_UP]
                if hint == "side"
                else [
                    np.array([0, 0, 1]),
                    np.array([0, 0, -1]),
                    np.array([1, 0, 0]),
                    np.array([-1, 0, 0]),
                ]
            )
            found = False
            for v_try in candidates_v:
                if np.dot(v_try, normal) != 0:
                    continue
                for u_try in candidates_u:
                    if np.dot(u_try, normal) != 0 or np.dot(u_try, v_try) != 0:
                        continue
                    if cross(u_try, v_try).tolist() == normal.tolist():
                        u, v = u_try.astype(int), v_try.astype(int)
                        found = True
                        break
                if found:
                    break
            if not found:
                raise RuntimeError(f"No (u,v) found for face {name}")
        anchor = pick_anchor(normal, u, v)
        faces.append((name, normal, anchor, u, v))
        print(
            f"Face {name}: u={tuple(u)}, v={tuple(v)}, anchor={tuple(anchor)}, "
            f"u x v = {tuple(cross(u, v))} (normal = {tuple(normal)}) "
            f"{'OK' if cross(u, v).tolist() == normal.tolist() else 'FAIL'}"
        )
        render_face_ascii(name, normal, anchor, u, v)
        print()

    # Build flat arrays.
    dirs = [tuple(int(x) for x in n) for _, n, _, _, _ in faces]
    corners = []
    for _, _, anchor, u, v in faces:
        for cu, cv in CORNER_UV:
            p = corner_pos(anchor, u, v, cu, cv)
            corners.append(tuple(int(x) for x in p))
    # Per-corner UVs - same CORNER_UV pattern for all faces.
    face_uv = CORNER_UV
    ao_offsets = []
    for _, _, anchor, u, v in faces:
        for cu, cv in CORNER_UV:
            s1, s2, cc = ao_neighbors(anchor, u, v, cu, cv)
            ao_offsets.append(
                (
                    tuple(int(x) for x in s1),
                    tuple(int(x) for x in s2),
                    tuple(int(x) for x in cc),
                )
            )

    print()
    print("======== GLSL_ORIGINAL_COMMENT_TO_REPLACE ========\n")
    print("// ---------- AUTO-GENERATED by tools/gen_face_geometry.py ----------")
    print(
        "// FACE_DIR[6]: face normals; index = face enum (0=+X,1=-X,2=+Y,3=-Y,4=+Z,5=-Z)"
    )
    print("const ivec3 FACE_DIR[6] = ivec3[6](")
    print(",\n".join(f"    ivec3({d[0]},{d[1]},{d[2]})" for d in dirs))
    print(");")
    print()
    print("// FACE_CORNERS[24]: per-face, 4 corner offsets (CCW from outside).")
    print("// Index by face * 4 + corner_idx (0..3).")
    print("const ivec3 FACE_CORNERS[24] = ivec3[24](")
    print(",\n".join(f"    ivec3({c[0]},{c[1]},{c[2]})" for c in corners))
    print(");")
    print()
    print("// FACE_UV[4]: UVs matching corners 0..3 of every face.")
    print("const vec2 FACE_UV[4] = vec2[4](")
    print(
        ",\n".join(f"    vec2({float(cu):.1f}, {float(cv):.1f})" for cu, cv in face_uv)
    )
    print(");")
    print()
    print("// AO_OFFSETS[72]: per-face, per-corner, 3 neighbor sample offsets.")
    print("// Index by (face * 4 + corner_idx) * 3 + (0=s1, 1=s2, 2=corner).")
    print("const ivec3 AO_OFFSETS[72] = ivec3[72](")
    pairs = [
        f"    ivec3({s1[0]},{s1[1]},{s1[2]}), ivec3({s2[0]},{s2[1]},{s2[2]}), ivec3({cc[0]},{cc[1]},{cc[2]})"
        for (s1, s2, cc) in ao_offsets
    ]
    print(",\n".join(pairs))
    print(");")


if __name__ == "__main__":
    main()
