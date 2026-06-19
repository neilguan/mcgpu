//! Simple first-person fly camera. WASD + mouse look; matches Minecraft creative
//! flight feel (m/s per second, no friction for simplicity).

use glam::{Vec3, Vec2};
use winit::event::{KeyEvent, MouseButton, MouseScrollDelta};
use winit::keyboard::{KeyCode, PhysicalKey};

#[derive(Copy, Clone, Debug, Default)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,   // rotation around +Y axis (radians)
    pub pitch: f32, // rotation around X axis
    pub fov: f32,   // radians
    pub aspect: f32,

    pub fly_speed: f32,
    pub sprinting: bool,
}

impl Camera {
    pub fn new(pos: Vec3, yaw: f32, pitch: f32) -> Self {
        Self {
            pos, yaw, pitch, fov: 70.0_f32.to_radians(), aspect: 1.0,
            fly_speed: 8.0, sprinting: false,
        }
    }

    pub fn forward(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(self.yaw.sin() * cp, self.pitch.sin(), -self.yaw.cos() * cp).normalize()
    }

    pub fn right(&self) -> Vec3 {
        // right = cross(forward, up) for right-handed coordinate system.
        Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin()).normalize()
    }

    pub fn view(&self) -> glam::Mat4 {
        let target = self.pos + self.forward();
        glam::Mat4::look_at_rh(self.pos, target, Vec3::Y)
    }

    pub fn proj(&self) -> glam::Mat4 {
        // perspective_rh: Vulkan NDC has Y pointing DOWN; negate Y so +Y world = UP on screen.
        let mut p = glam::Mat4::perspective_rh(self.fov, self.aspect, 0.05, 4096.0);
        // Negate the [1][1] element to flip Y for Vulkan.
        p.y_axis.y = -p.y_axis.y;
        p
    }

    pub fn view_proj(&self) -> glam::Mat4 {
        self.proj() * self.view()
    }
}

#[derive(Default)]
pub struct InputState {
    pub keys_down: std::collections::HashSet<PhysicalKey>,
    pub mouse_delta: Vec2,
    pub mouse_buttons: [bool; 8],
    pub scroll: f32,
}

impl InputState {
    /// Accumulate mouse motion (called from winit DeviceEvent).
    pub fn on_mouse_motion(&mut self, dx: f64, dy: f64) {
        self.mouse_delta.x += dx as f32;
        self.mouse_delta.y += dy as f32;
    }

    pub fn on_key(&mut self, key: KeyCode, state: winit::event::ElementState) {
        use winit::event::ElementState::*;
        let pk = PhysicalKey::Code(key);
        match state {
            Pressed => { self.keys_down.insert(pk); }
            Released => { self.keys_down.remove(&pk); }
        }
    }

    pub fn on_mouse_button(&mut self, btn: MouseButton, state: winit::event::ElementState) {
        let idx = match btn {
            MouseButton::Left => 0,
            MouseButton::Right => 1,
            MouseButton::Middle => 2,
            MouseButton::Back => 3,
            MouseButton::Forward => 4,
            MouseButton::Other(i) => (i as usize).min(7),
        };
        self.mouse_buttons[idx] = state == winit::event::ElementState::Pressed;
    }

    pub fn on_scroll(&mut self, delta: MouseScrollDelta) {
        let ly = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(p) => p.y as f32,
        };
        self.scroll += ly;
    }

    pub fn is_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&PhysicalKey::Code(key))
    }

    pub fn end_frame(&mut self) {
        self.mouse_delta = Vec2::ZERO;
        self.scroll = 0.0;
    }
}

pub fn update_camera_from_input(cam: &mut Camera, input: &InputState, dt: f32, mouse_sens: f32) {
    // Mouse look (winit MouseMotion: +dx=right, +dy=down).
    // forward(yaw) = (sin(yaw), ., -cos(yaw)); increasing yaw rotates the
    // view clockwise viewed from above, so yaw += dx matches "mouse-right
    // => turn right". Pitch -= dy so mouse-up (dy<0) => pitch up => look up.
    let dx = input.mouse_delta.x * mouse_sens;
    let dy = input.mouse_delta.y * mouse_sens;
    cam.yaw   += dx;
    cam.pitch -= dy;
    cam.pitch = cam.pitch.clamp(-1.55, 1.55);

    // Sprint toggle on Ctrl
    let sprint = input.is_down(KeyCode::ControlLeft) || input.is_down(KeyCode::ControlRight);
    cam.sprinting = sprint;
    let speed = if sprint { cam.fly_speed * 3.0 } else { cam.fly_speed };

    let mut dir = Vec3::ZERO;
    if input.is_down(KeyCode::KeyW) { dir += cam.forward(); }
    if input.is_down(KeyCode::KeyS) { dir -= cam.forward(); }
    if input.is_down(KeyCode::KeyA) { dir -= cam.right(); }
    if input.is_down(KeyCode::KeyD) { dir += cam.right(); }
    if input.is_down(KeyCode::Space) { dir.y += 1.0; }
    if input.is_down(KeyCode::ShiftLeft) || input.is_down(KeyCode::ShiftRight) { dir.y -= 1.0; }
    if dir.length_squared() > 0.0 {
        cam.pos += dir.normalize() * speed * dt;
    }
}

#[allow(dead_code)]
pub fn _wk(_e: KeyEvent) { /* placeholder for future key binding */ }
