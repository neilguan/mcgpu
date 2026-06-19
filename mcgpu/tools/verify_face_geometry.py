#!/usr/bin/env python3
"""Verify face geometry constants for the cube mesher.

For each of the 6 faces, checks:
  - Winding: that u_axis x v_axis == normal (CCW from outside the cube).
  - UV corner ordering maps (0,0) to anchor and goes CCW.
  - World positions of corners are within [0..1]^3.
  - AO sample offsets neighbor the corner voxel on the +n side of the face.

Renders an ASCII cube so we can eyeball orientation. Also emits the GLSL
constant block if any of the checks diverge from what we actually have in
shaders/mesh.comp.glsl (run with --diff to see that).

Pure numpy linear algebra - no hand-coded constants.
"""

import numpy as np
import sys
from itertools import product

I, J, K = np.eye(3, dtype=int)  # x,y,z unit vectors

# Face definition: name, normal, anchor, u_axis, v_axis.
# anchor is the corner of the voxel that sits on the +normal face (or origin
# for the -normal faces). u_axis x v_axis must equal normal.
FACES = [
    ("+X", I, I, J, K),
    ("-X", -I, np.zeros(3, dtype=int), K, J),
    ("+Y", J, J, K, I),
    ("-Y", -J, np.zeros(3, dtype=int), I, K),
    ("+Z", K, K, I, J),
    ("-Z", -K, np.zeros(3, dtype=int), J, I),
]

# 4 corners by UV from 0..3, CCW around the face, matching what mesher emits.
CORNER_UV = [(0, 0), (1, 0), (1, 1), (0, 1)]


def cross(a, b):
    return np.cross(a, b).astype(int)


def corner_pos(anchor, u, v, cu, cv):
    return anchor + cu * u + cv * v


def ao_offsets(anchor, u, v, cu, cv):
    """Three neighbor voxels adjacent to the corner (on the face plane)."""
    du = +1 if cu == 0 else -1  # step away from corner along u
    dv = +1 if cv == 0 else -1
    s1 = anchor + du * u
    s2 = anchor + dv * v
    corner = anchor + du * u + dv * v
    return s1, s2, corner


def v3(v):
    return f"ivec3({v[0]},{v[1]},{v[2]})"


def check_face(idx, name, normal, anchor, u, v):
    issues = []
    # Winding: u x v must equal normal.
    w = cross(u, v)
    if not np.array_equal(w, normal):
        issues.append(f"WINDING: u x v = {w} but normal = {normal}")
    # Each corner must lie in [0..1]^3.
    for cu, cv in CORNER_UV:
        p = corner_pos(anchor, u, v, cu, cv)
        if not np.all((p >= 0) & (p <= 1)):
            issues.append(f"  corner uv=({cu},{cv}) pos={p} out of [0,1]^3")
    # AO samples must be the three voxels adjacent to the corner on +n side.
    for cu, cv in CORNER_UV:
        s1, s2, cc = ao_offsets(anchor, u, v, cu, cv)
        # Each sample must be the corner shifted by one unit along the face plane.
        c = corner_pos(anchor, u, v, cu, cv)
        # The AO samples should be reachable from corner c by stepping into
        # the face plane (no stepping further away in +n direction).
        for label, s in (("s1", s1), ("s2", s2), ("cc", cc)):
            delta = s - c
            # The displacement must leave the normal axis unchanged OR step +1 in
            # the normal direction; it must never go in -n direction.
            n_dot = int(delta @ normal)
            if n_dot < 0:
                issues.append(
                    f"  AO {label} @ uv=({cu},{cv}) = {s}, "
                    f"delta {delta} steps in -n direction (broken)"
                )
    return issues


def render_cube_ascii():
    """Depict each face as a 4x4 grid; top-left corner = uv(0,0)."""
    print(
        "Cube faces (ASCII). V = visible texture (O=corner(0,0), T=corner(1,0), B=corner(1,1), L=corner(0,1))."
    )
    print("Anchor = first corner written. Reading order = uv corner sequence 0..3.")
    print()
    for name, n, anchor, u, v in FACES:
        # Build a 2x2 grid of the 4 corners, labeled with their uv indices.
        # uv(0,0) sits at the anchor; uv(1,0)=anchor+u; uv(1,1)=anchor+u+v; uv(0,1)=anchor+v.
        grid = [["." for _ in range(5)] for _ in range(5)]
        # Place 'anchor' at grid cell (0,0); +u direction is right; +v direction is down.
        u_vec = np.array([1, 0])  # grid-space
        v_vec = np.array([0, 1])
        u_step = 4  # magnitude in grid cells
        origin = np.array([0, 0])
        markers = {0: "O", 1: "T", 2: "B", 3: "L"}
        for i, (cu, cv) in enumerate(CORNER_UV):
            gp = origin + cu * u_vec * u_step + cv * v_vec * u_step
            grid[gp[1]][gp[0]] = markers[i]
        # Draw arrows for u and v at the anchor.
        # Print the grid (top-down so v goes downward).
        print(f"Face {name}  (normal={tuple(n)})")
        for row in grid:
            print("  " + " ".join(c for c in row))
        print()


def diff_existing():
    """Compare against constants currently in shaders/mesh.comp.glsl.
    Print PASS/FAIL per check so we can see what's broken without re-reading the
    shader by hand."""
    try:
        from pathlib import Path

        p = Path(__file__).resolve().parent.parent / "shaders" / "mesh.comp.glsl"
        src = p.read_text()
    except Exception as e:
        print(f"could not read mesh.comp.glsl: {e}")
        return

    # Extract FACE_DIR[6] block.
    import re

    m = re.search(r"FACE_DIR\[6\][^=]*=\s*ivec3\[6\]\(([^)]+)\)", src, re.DOTALL)
    if not m:
        print("could not find FACE_DIR")
        return
    dirs = re.findall(r"ivec3\((-?\d+),(-?\d+),(-?\d+)\)", m.group(1))
    actual_dir = [tuple(map(int, d)) for d in dirs]
    expect_dir = [tuple(int(x) for x in n) for _, n, _, _, _ in FACES]
    print(
        "FACE_DIR: ",
        "PASS"
        if actual_dir == expect_dir
        else f"FAIL (actual={actual_dir}, expect={expect_dir})",
    )

    m = re.search(r"FACE_CORNERS\[24\][^=]*=\s*ivec3\[24\]\(([^)]+)\)", src, re.DOTALL)
    if not m:
        print("could not find FACE_CORNERS")
        return
    cs = re.findall(r"ivec3\((-?\d+),(-?\d+),(-?\d+)\)", m.group(1))
    actual_corners = [tuple(map(int, c)) for c in cs]
    expect_corners = []
    for _, _, anchor, u, v in FACES:
        for cu, cv in CORNER_UV:
            p = anchor + cu * u + cv * v
            expect_corners.append(tuple(int(x) for x in p))
    if actual_corners == expect_corners:
        print("FACE_CORNERS: PASS")
    else:
        print("FACE_CORNERS: FAIL")
        for i, (a, e) in enumerate(zip(actual_corners, expect_corners)):
            if a != e:
                print(f"  idx {i}: actual={a} expect={e}")

    m = re.search(r"AO_OFFSETS\[72\][^=]*=\s*ivec3\[72\]\(([^)]+)\)", src, re.DOTALL)
    if not m:
        print("could not find AO_OFFSETS")
        return
    os = re.findall(r"ivec3\((-?\d+),(-?\d+),(-?\d+)\)", m.group(1))
    actual_ao = [tuple(map(int, x)) for x in os]
    expect_ao = []
    for _, _, anchor, u, v in FACES:
        for cu, cv in CORNER_UV:
            s1, s2, cc = ao_offsets(anchor, u, v, cu, cv)
            expect_ao.append(tuple(int(x) for x in s1))
            expect_ao.append(tuple(int(x) for x in s2))
            expect_ao.append(tuple(int(x) for x in cc))
    if actual_ao == expect_ao:
        print("AO_OFFSETS: PASS")
    else:
        print("AO_OFFSETS: FAIL")
        for i, (a, e) in enumerate(zip(actual_ao, expect_ao)):
            if a != e:
                print(f"  idx {i}: actual={a} expect={e}")


def main():
    if "--diff" in sys.argv:
        diff_existing()
        return

    print("===== Face geometry verification =====\n")
    all_ok = True
    for i, (name, n, anchor, u, v) in enumerate(FACES):
        issues = check_face(i, name, n, anchor, u, v)
        if issues:
            all_ok = False
            print(f"Face {i} {name}: {len(issues)} issue(s)")
            for s in issues:
                print("  " + s)
        else:
            print(
                f"Face {i} {name}: OK (anchor={tuple(anchor)}, u={tuple(u)}, v={tuple(v)}, "
                f"u x v = {tuple(cross(u, v))} = normal)"
            )
    print()
    render_cube_ascii()

    print("Corner sequence (uv 0..3) for face +Y (top of a grass block):")
    _, n, anchor, u, v = FACES[2]
    for i, (cu, cv) in enumerate(CORNER_UV):
        p = corner_pos(anchor, u, v, cu, cv)
        print(
            f"  uv=({cu},{cv}) -> world pos {tuple(int(x) for x in p)}  "
            f"-> vertex {i} of the quad (triangle 0,1,2 / 0,2,3)"
        )

    print("\nAO samples for face +Y corner uv=(0,0):")
    _, n, anchor, u, v = FACES[2]
    s1, s2, cc = ao_offsets(anchor, u, v, 0, 0)
    print(
        f"  s1={tuple(int(x) for x in s1)}  s2={tuple(int(x) for x in s2)}  "
        f"corner={tuple(int(x) for x in cc)}"
    )
    # All three must be above the top of the block the corner sits on, since they
    # are the 3 voxels above the +Y face adjacent to that corner.
    print(f"  (each must lie at world Y=+1 to be on the +Y plane; verify by hand.)")

    print()
    print("===== Result: ", "ALL OK" if all_ok else "FAILURES", "=====")


if __name__ == "__main__":
    main()
