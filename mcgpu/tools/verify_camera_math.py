#!/usr/bin/env python3
"""
verify_camera_math.py
Perspective + lookAt matrices, computed via numpy, then printed as TS typed-array
literals for hardcoding into tests/camera.test.ts as reference values.

Used to cross-check src/camera.ts hand-rolled mat4 math (per AGENTS.md mandate:
linear algebra MUST be Python-derived, not hand-reasoned). The TS test asserts
the hardcoded reference matches what camera.ts produces for the same inputs.

Run:
    python3 tools/verify_camera_math.py
"""
import numpy as np


def perspective_rhs(fovy_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Right-handed perspective projection (WebGPU convention:
    NDC z in [0,1], +Y UP in clip — D3D/Metal clip-space convention).
    Returns 4x4 row-major numpy array.

    WebGPU clip space: x in [-1,1], y in [-1,1] (Y up), z in [0,1], w = -z_view.
    Vulkan NDC has Y down; WebGPU does NOT. Prior bug: y-flip here made
    world+Y render to screen bottom → "mouse inverted" perception.
    """
    f = 1.0 / np.tan(fovy_rad / 2.0)
    m = np.array([
        [f / aspect, 0,  0,                          0],
        [0,          f,  0,                          0],  # +Y up (no flip)
        [0,          0,  far / (near - far),         (near * far) / (near - far)],
        [0,          0, -1,                          0],
    ], dtype=np.float32)
    return m


def look_at_rhs(eye, center, up) -> np.ndarray:
    """Right-handed look-at (camera looks down -Z when forward = center - eye).
    Returns 4x4 row-major numpy array (column-vector convention).
    """
    f = np.array(center, dtype=np.float32) - np.array(eye, dtype=np.float32)
    f = f / np.linalg.norm(f)
    s = np.cross(f, np.array(up, dtype=np.float32))
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4, dtype=np.float32)
    M[0, :3] = s
    M[1, :3] = u
    M[2, :3] = -f
    M[0, 3] = -np.dot(s, eye)
    M[1, 3] = -np.dot(u, eye)
    M[2, 3] =  np.dot(f, eye)
    return M


def matmul_row_major(a, b):
    """4x4 row-major matrix multiply. WebGPU's mat4x4 stores column-major, but
    our TS code stores row-major (per camera.ts:mul) and the test compares in
    the same convention."""
    return (a @ b).astype(np.float32)


def print_ts_array(name: str, m: np.ndarray):
    """Print as a 16-element float row-major array (matches Float32Array(16))."""
    flat = m.flatten().tolist()
    formatted = ", ".join(f"{v:.7f}f" for v in flat)
    print(f"const {name} = new Float32Array([{formatted}]);")


if __name__ == "__main__":
    # Reference case 1: standard perspective
    fovy = np.radians(70.0)
    aspect = 16.0 / 9.0
    near, far = 0.1, 4000.0
    P = perspective_rhs(fovy, aspect, near, far)
    print("// Reference 1: perspective(70deg, 16:9, near=0.1, far=4000)")
    print_ts_array("EXPECTED_PERSPECTIVE_1", P)
    print()

    # Reference case 2: lookAt looking down -Z (identity-ish rotation)
    eye2   = [0.0, 0.0, 0.0]
    center2 = [0.0, 0.0, -1.0]
    up2    = [0.0, 1.0, 0.0]
    V2 = look_at_rhs(eye2, center2, up2)
    print("// Reference 2: lookAt(eye=(0,0,0), center=(0,0,-1), up=(0,1,0))")
    print_ts_array("EXPECTED_LOOKAT_2", V2)
    print()

    # Reference case 3: generic lookAt + viewProj
    eye3   = [10.0, 64.0, 30.0]
    center3 = [10.0, 60.0, 25.0]
    up3    = [0.0, 1.0, 0.0]
    V3 = look_at_rhs(eye3, center3, up3)
    VP3 = matmul_row_major(P, V3)
    print("// Reference 3: lookAt(eye=(10,64,30), center=(10,60,25), up=(0,1,0))")
    print_ts_array("EXPECTED_LOOKAT_3", V3)
    print()
    print("// Reference 3b: viewProj = perspective(1) @ lookAt(3)")
    print_ts_array("EXPECTED_VIEWPROJ_3", VP3)
