// src/camera.ts
// Fly-cam + mat4 math for WebGPU. Ported from /mnt/c/stuff/mcgpu/src/camera.rs.
//
// Mat4 layout: row-major 16-element Float32Array (NOT WGSL's column-major).
// The viewProj upload to the GPU buffer transposes implicitly via setFloat32 —
// see gpu.ts:writeFrameUbo for the column/row conversion. Tests verify the
// math against Python numpy reference values (per AGENTS.md mandate).

// ---- mat4 ops (row-major) ----
export type Mat4 = Float32Array;  // length 16

export function mat4Identity(): Mat4 {
    const m = new Float32Array(16);
    m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
    return m;
}

// Multiply A * B (row-major).
export function mat4Mul(a: Mat4, b: Mat4): Mat4 {
    const out = new Float32Array(16);
    for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
            let s = 0;
            for (let k = 0; k < 4; k++) {
                s += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = s;
        }
    }
    return out;
}

// Right-handed perspective projection, WebGPU NDC convention (z in [0,1], +Y UP).
// Matches tools/verify_camera_math.py perspective_rhs().
// ponytail: bug_hunt_3 — previous version had `m[5] = -f` (Vulkan-style Y
// flip). WebGPU clip space is +Y up (D3D/Metal convention, NOT Vulkan).
// Y-flip caused world+Y to render at screen bottom → user perceives pitch
// axis as inverted ("push mouse up, view goes down"). Restored to +f.
export function perspective(fovyRad: number, aspect: number, near: number, far: number): Mat4 {
    const f = 1 / Math.tan(fovyRad / 2);
    const m = new Float32Array(16);
    m[0]  = f / aspect;
    m[5]  = f;
    m[10] = far / (near - far);
    m[11] = (near * far) / (near - far);
    m[14] = -1;
    return m;
}

// Right-handed look-at. Returns view matrix (camera->world rotation, world->camera translation).
export function lookAt(eye: Vec3, center: Vec3, up: Vec3): Mat4 {
    const fx = center[0] - eye[0];
    const fy = center[1] - eye[1];
    const fz = center[2] - eye[2];
    const fLen = Math.hypot(fx, fy, fz);
    const f = [fx / fLen, fy / fLen, fz / fLen];

    // s = normalize(cross(f, up))
    const sRaw = [
        f[1] * up[2] - f[2] * up[1],
        f[2] * up[0] - f[0] * up[2],
        f[0] * up[1] - f[1] * up[0],
    ];
    const sLen = Math.hypot(sRaw[0], sRaw[1], sRaw[2]);
    const s = [sRaw[0] / sLen, sRaw[1] / sLen, sRaw[2] / sLen];

    // u = cross(s, f)
    const u = [
        s[1] * f[2] - s[2] * f[1],
        s[2] * f[0] - s[0] * f[2],
        s[0] * f[1] - s[1] * f[0],
    ];

    const m = mat4Identity();
    m[0] = s[0]; m[1] = s[1]; m[2]  = s[2];  m[3]  = -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]);
    m[4] = u[0]; m[5] = u[1]; m[6]  = u[2];  m[7]  = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
    m[8] = -f[0]; m[9] = -f[1]; m[10] = -f[2]; m[11] =  (f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2]);
    return m;
}

// ---- vec3 ----
export type Vec3 = [number, number, number];

export function vec3Sub(a: Vec3, b: Vec3): Vec3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vec3Normalize(v: Vec3): Vec3 {
    const len = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / len, v[1] / len, v[2] / len];
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
}

// ---- fly-cam ----
// Ponytail: minimal flycam matching old impl's WASD + mouse-look. No collision
// (deferred to Phase 5). Simplify to pure state: position + yaw/pitch + forward/right.
export const FLY_SPEED = 8.0;       // blocks/sec base
export const SPRINT_MULTIPLIER = 3.0;
export const MOUSE_SENSITIVITY = 0.0025;
export const PITCH_LIMIT = Math.PI / 2 - 0.001;

export interface InputState {
    fwd: boolean;
    back: boolean;
    left: boolean;
    right: boolean;
    up: boolean;
    down: boolean;
    sprint: boolean;
}

export function emptyInputState(): InputState {
    return { fwd: false, back: false, left: false, right: false, up: false, down: false, sprint: false };
}

export class Camera {
    pos: Vec3;
    yaw: number;
    pitch: number;

    constructor(pos: Vec3 = [0, 70, 0], yaw: number = 0, pitch: number = -0.3) {
        this.pos = pos;
        this.yaw = yaw;
        this.pitch = pitch;
    }

    forward(): Vec3 {
        const cp = Math.cos(this.pitch);
        // bug_hunt_5: was -sin(yaw). With -sin, yaw++ rotated camera LEFT
        // (drag mouse right → look left = inverted X). Fixed: +sin(yaw) means
        // yaw=π/2 looks toward +X (standard FPS convention: drag right →
        // camera yaws right → looks toward +X from initial -Z).
        return [
            Math.sin(this.yaw) * cp,
            Math.sin(this.pitch),
            -Math.cos(this.yaw) * cp,
        ];
    }

    right(): Vec3 {
        // bug_hunt_5: cross(forward, up) for forward=(sin yaw, 0, -cos yaw):
        //   (cos yaw, 0, sin yaw). Old -sin sign made strafe flip after
        //   forward fix. Now D moves to camera's right (matches mouse).
        return [
            Math.cos(this.yaw),
            0,
            Math.sin(this.yaw),
        ];
    }

    // Apply mouse delta to yaw/pitch. dx,dy are in pixels already scaled by sensitivity.
    rotateBy(dx: number, dy: number): void {
        this.yaw += dx * MOUSE_SENSITIVITY;
        this.pitch -= dy * MOUSE_SENSITIVITY;
        if (this.pitch > PITCH_LIMIT) this.pitch = PITCH_LIMIT;
        if (this.pitch < -PITCH_LIMIT) this.pitch = -PITCH_LIMIT;
    }

    // Integrate position from input + dt.
    step(input: InputState, dt: number): void {
        const speed = FLY_SPEED * (input.sprint ? SPRINT_MULTIPLIER : 1);
        const f = this.forward();
        const r = this.right();
        let dx = 0, dy = 0, dz = 0;
        if (input.fwd) { dx += f[0]; dy += f[1]; dz += f[2]; }
        if (input.back) { dx -= f[0]; dy -= f[1]; dz -= f[2]; }
        if (input.right) { dx += r[0]; dz += r[2]; }
        if (input.left) { dx -= r[0]; dz -= r[2]; }
        if (input.up) { dy += 1; }
        if (input.down) { dy -= 1; }
        const len = Math.hypot(dx, dy, dz);
        if (len > 0) {
            dx = dx / len * speed * dt;
            dy = dy / len * speed * dt;
            dz = dz / len * speed * dt;
        }
        this.pos = [this.pos[0] + dx, this.pos[1] + dy, this.pos[2] + dz];
    }

    // View matrix: lookAt(pos, pos + forward, world up).
    viewMatrix(): Mat4 {
        const f = this.forward();
        const target: Vec3 = [this.pos[0] + f[0], this.pos[1] + f[1], this.pos[2] + f[2]];
        return lookAt(this.pos, target, [0, 1, 0]);
    }
}
