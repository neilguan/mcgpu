#!/usr/bin/env python3
"""
verify_greedy_uv_axis.py — bug_hunt_51

User reports textures stretched on +X/-X side faces only (not top/bottom/+Z/-Z).
Diagnose: for each face, determine which mask-axis (u or v) the UV u-component
correlates with. If UV u maps to mask-v but scales by w (mask-u extent), the
texture stretches when w != h.

Algorithm: for each face f, simulate a 2x3 rect (w=2, h=3, w!=h), compute
cell_u/cell_v per corner (with swap_uv fix applied), then check correlation
of UV u-component with cell_u vs cell_v. Output the correct su/sv per face.
"""
import itertools
import numpy as np
import sys
import os

SHADER_FACE_UV = [
    (1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, 1.0),  # +X
    (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),  # -X
    (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0),  # +Y
    (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),  # -Y
    (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),  # +Z
    (1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, 1.0),  # -Z
]

SWAP_FACES = {1, 2, 5}
FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]


def cell_assignment(f, u0, v0, w, h):
    """Reproduce mesh.wgsl's cell_u/cell_v per corner."""
    if f in SWAP_FACES:
        cell_u = [u0, u0, u0 + w - 1, u0 + w - 1]
        cell_v = [v0, v0 + h - 1, v0 + h - 1, v0]
    else:
        cell_u = [u0, u0 + w - 1, u0 + w - 1, u0]
        cell_v = [v0, v0, v0 + h - 1, v0 + h - 1]
    return cell_u, cell_v


def uv_axis_correlation(f):
    """For face f, determine which mask-axis (u or v) the UV u-component
    correlates with. Returns ('u', 'v') meaning UV u maps to mask-u (correct
    scale = w), or ('v', 'u') meaning UV u maps to mask-v (correct scale = h).
    """
    # Use w=2, h=3 (distinct values) to disambiguate.
    w, h = 2, 3
    u0, v0 = 10, 20
    cell_u, cell_v = cell_assignment(f, u0, v0, w, h)
    
    # base_uv u-component per corner (0.0 or 1.0)
    uv_u = [SHADER_FACE_UV[f * 4 + c][0] for c in range(4)]
    
    # Check if uv_u is constant when cell_u is constant, and varies when cell_u varies.
    # Group corners by cell_u value, check if uv_u is same within group.
    from collections import defaultdict
    groups_u = defaultdict(list)
    groups_v = defaultdict(list)
    for c in range(4):
        groups_u[cell_u[c]].append(uv_u[c])
        groups_v[cell_v[c]].append(uv_u[c])
    
    # UV u correlates with cell_u if: within each cell_u group, uv_u is constant.
    corr_u = all(len(set(g)) == 1 for g in groups_u.values()) and len(groups_u) > 1
    corr_v = all(len(set(g)) == 1 for g in groups_v.values()) and len(groups_v) > 1
    
    if corr_u and not corr_v:
        return 'u'  # UV u maps to mask-u → scale by w
    elif corr_v and not corr_u:
        return 'v'  # UV u maps to mask-v → scale by h
    else:
        return 'ambiguous'


def main():
    print("=" * 70)
    print("bug_hunt_51: per-face UV u-axis correlation audit")
    print("=" * 70)
    print(f"{'Face':<6} {'Name':<4} {'UV u ↔':<12} {'su should be':<15} {'current su':<12} {'Status'}")
    print("-" * 70)
    
    fix_faces = []
    for f in range(6):
        corr = uv_axis_correlation(f)
        if corr == 'u':
            su_correct = 'w'
            current = 'w'
            status = 'OK'
        elif corr == 'v':
            su_correct = 'h'
            current = 'w'
            status = 'BUG (stretches when w!=h)'
            fix_faces.append(f)
        else:
            su_correct = '?'
            current = 'w'
            status = 'AMBIGUOUS'
        
        print(f"{f:<6} {FACE_NAMES[f]:<4} {corr:<12} {su_correct:<15} {current:<12} {status}")
    
    print()
    if fix_faces:
        print(f"FIX: For faces {fix_faces} ({[FACE_NAMES[f] for f in fix_faces]}):")
        print(f"  su = h, sv = w (instead of su = w, sv = h)")
        print()
        print("WGSL patch (in the UV computation block):")
        print("    // bug_hunt_51: UV u maps to mask-v on +X/-X faces,")
        print("    // so su must scale by h (not w) for correct per-block tiling.")
        print("    let swap_uv_scale = (f == 0u || f == 1u);  // +X, -X")
        print("    if (swap_uv_scale) {")
        print("        su = f32(h);")
        print("        sv = f32(w);")
        print("    } else {")
        print("        su = f32(w);")
        print("        sv = f32(h);")
        print("    }")
        return 1
    else:
        print("ALL FACES OK")
        return 0


if __name__ == "__main__":
    sys.exit(main())
