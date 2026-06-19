//! Engine: ties together winit + Vulkan renderer + input + camera + frame loop.

use anyhow::Result;
use std::time::{Duration, Instant};
use winit::event::{WindowEvent, ElementState, KeyEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::window::Window;
use winit::keyboard::{KeyCode, PhysicalKey};

use crate::camera::{Camera, InputState, update_camera_from_input};
use crate::gpu::Renderer;

pub struct Engine {
    window: Option<Window>,
    renderer: Option<Renderer>,
    camera: Camera,
    input: InputState,
    last_frame: Instant,
    mouse_locked: bool,
    closing: bool,
}

impl Engine {
    pub fn new() -> Result<Self> {
        Ok(Self {
            window: None,
            renderer: None,
            camera: Camera::new(glam::Vec3::new(8.0, 90.0, 8.0), -3.14159 / 4.0, 0.3),
            input: InputState::default(),
            last_frame: Instant::now(),
            mouse_locked: false,
            closing: false,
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
        window.set_cursor_visible(!self.mouse_locked);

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
                    if code == KeyCode::Escape && state == ElementState::Pressed {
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
                    if code == KeyCode::KeyF && state == ElementState::Pressed {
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
                    self.input.on_key(code, state);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                self.input.on_mouse_button(button, state);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.input.on_scroll(delta);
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
