//! Engine: ties together winit + Vulkan renderer + input + camera + frame loop.

use anyhow::Result;
use std::time::{Duration, Instant};
use winit::event::{WindowEvent, ElementState, KeyEvent, MouseButton};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::window::Window;
use winit::keyboard::{KeyCode, PhysicalKey};

use crate::camera::{Camera, InputState, update_camera_from_input};
use crate::gpu::Renderer;

/// Hotbar block palette (selectable from 1..=9 + scroll).
const HOTBAR: [u32; 9] = [
    1,  // stone
    2,  // dirt
    3,  // grass_block
    5,  // sand
    8,  // cobblestone
    12, // oak_planks
    27, // glass
    28, // glowstone
    58, // magma
];

pub struct Engine {
    window: Option<Window>,
    renderer: Option<Renderer>,
    camera: Camera,
    input: InputState,
    last_frame: Instant,
    mouse_locked: bool,
    closing: bool,

    /// Hotbar selection index 0..8 (corresponding to HOTBAR[i]).
    hotbar_index: usize,
    /// Tracks edge transitions on mouse buttons (so we only fire break/place on press).
    left_clicked: bool,
    right_clicked: bool,
}

impl Engine {
    pub fn new() -> Result<Self> {
        Ok(Self {
            window: None,
            renderer: None,
            camera: Camera::new(glam::Vec3::new(8.0, 90.0, 8.0), -3.14159 / 4.0, 0.3),
            input: InputState::default(),
            last_frame: Instant::now(),
            mouse_locked: true,  // auto-lock on startup so the player can look around immediately
            closing: false,
            hotbar_index: 1,
            left_clicked: false,
            right_clicked: false,
        })
    }

    pub fn on_mouse_motion(&mut self, dx: f64, dy: f64) {
        self.input.on_mouse_motion(dx, dy);
    }
}

/// ApplicationHandler glue. winit 0.30 driving.
pub trait EngineHandler {
    fn resume(&mut self, elwt: &ActiveEventLoop) -> Result<()>;
    fn suspend(&mut self);
    fn window_event(&mut self, event: WindowEvent, elwt: &ActiveEventLoop) -> Option<ControlFlow>;
    fn about_to_wait(&mut self, elwt: &ActiveEventLoop);
}

impl EngineHandler for Engine {
    fn resume(&mut self, elwt: &ActiveEventLoop) -> Result<()> {
        if self.window.is_some() { return Ok(()); }

        let window_attrs = Window::default_attributes()
            .with_title("mcgpu")
            .with_inner_size(winit::dpi::PhysicalSize::new(1280, 720));
        let window = elwt.create_window(window_attrs)?;
        // Auto-lock mouse on startup.
        let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Confined);
        window.set_cursor_visible(false);

        let mut renderer = Renderer::new(&window)?;
        renderer.init_chunk_manager()?;
        self.camera.aspect = renderer.aspect();
        self.renderer = Some(renderer);
        self.window = Some(window);
        Ok(())
    }

    fn suspend(&mut self) {
        self.renderer = None;
        self.window = None;
    }

    fn window_event(&mut self, event: WindowEvent, elwt: &ActiveEventLoop) -> Option<ControlFlow> {
        match event {
            WindowEvent::CloseRequested => {
                self.closing = true;
                elwt.exit();
                return None;
            }
            WindowEvent::KeyboardInput { event: KeyEvent { state, physical_key, .. }, .. } => {
                if let PhysicalKey::Code(code) = physical_key {
                    if state == ElementState::Pressed {
                        // Esc unlocks mouse / exits if already unlocked.
                        if code == KeyCode::Escape {
                            if self.mouse_locked {
                                self.mouse_locked = false;
                                if let Some(w) = &self.window {
                                    w.set_cursor_visible(true);
                                    let _ = w.set_cursor_grab(winit::window::CursorGrabMode::None);
                                }
                            } else {
                                self.closing = true;
                                elwt.exit();
                                return None;
                            }
                        }
                        // F toggles mouse lock.
                        if code == KeyCode::KeyF {
                            self.mouse_locked = !self.mouse_locked;
                            if let Some(w) = &self.window {
                                w.set_cursor_visible(!self.mouse_locked);
                                let grab = if self.mouse_locked {
                                    winit::window::CursorGrabMode::Confined
                                } else {
                                    winit::window::CursorGrabMode::None
                                };
                                let _ = w.set_cursor_grab(grab);
                            }
                        }
                        // Number keys 1..9 select hotbar slot.
                        if let KeyCode::Digit1 = code { self.hotbar_index = 0; }
                        if let KeyCode::Digit2 = code { self.hotbar_index = 1; }
                        if let KeyCode::Digit3 = code { self.hotbar_index = 2; }
                        if let KeyCode::Digit4 = code { self.hotbar_index = 3; }
                        if let KeyCode::Digit5 = code { self.hotbar_index = 4; }
                        if let KeyCode::Digit6 = code { self.hotbar_index = 5; }
                        if let KeyCode::Digit7 = code { self.hotbar_index = 6; }
                        if let KeyCode::Digit8 = code { self.hotbar_index = 7; }
                        if let KeyCode::Digit9 = code { self.hotbar_index = 8; }
                    }
                    self.input.on_key(code, state);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if !self.mouse_locked { self.input.on_mouse_button(button, state); return None; }
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left  => self.left_clicked  = self.left_clicked  || pressed,
                    MouseButton::Right => self.right_clicked = self.right_clicked || pressed,
                    _ => self.input.on_mouse_button(button, state),
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.input.on_scroll(delta);
                // Scroll = cycle hotbar.
                let ly = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32,
                };
                if ly.abs() > 0.0 {
                    let dir: i32 = if ly > 0.0 { -1 } else { 1 };
                    let mut i = self.hotbar_index as i32 + dir;
                    if i < 0 { i = HOTBAR.len() as i32 - 1; }
                    if i >= HOTBAR.len() as i32 { i = 0; }
                    self.hotbar_index = i as usize;
                }
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    if let Some(r) = &mut self.renderer {
                        // Mark for recreate on next frame instead of doing it inline.
                        r.mark_swapchain_out_of_date();
                    }
                }
            }
            _ => {}
        }
        None
    }

    fn about_to_wait(&mut self, elwt: &ActiveEventLoop) {
        if self.closing {
            elwt.exit();
            return;
        }

        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;

        if self.mouse_locked {
            update_camera_from_input(&mut self.camera, &self.input, dt, 0.0025);
        }
        if let Some(r) = &self.renderer {
            self.camera.aspect = r.aspect();
        }

        if let (Some(r), Some(_w)) = (&mut self.renderer, &self.window) {
            // Drain pending click actions BEFORE rendering this frame so the edit
            // pass that runs inside render_frame can consume them this frame.
            if self.left_clicked {
                r.request_break();
                self.left_clicked = false;
            }
            if self.right_clicked {
                let block_id = HOTBAR[self.hotbar_index];
                r.request_place(block_id);
                self.right_clicked = false;
            }

            if let Err(e) = r.render_frame(&self.camera) {
                log::error!("render_frame: {e:?}");
                if r.is_swapchain_out_of_date() {
                    let (ext, _) = r.extent();
                    r.recreate_swapchain(ext.0, ext.1);
                }
            }
        }

        self.input.end_frame();
        elwt.set_control_flow(ControlFlow::Poll);
    }
}

#[allow(dead_code)]
fn _silence() { let _ = Duration::from_secs(0); }
