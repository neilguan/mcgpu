//! Engine entry point. Creates a winit window, hands Vulkan context creation
//! + frame loop to `engine::Engine`.

use anyhow::Result;
use winit::event::{Event, DeviceEvent};
use winit::event_loop::EventLoop;

mod camera;
mod chunk_manager;
mod engine;
mod gpu;
mod world;

#[path = "block_table.rs"]
mod block_table;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let event_loop = EventLoop::new()?;
    let mut engine = engine::Engine::new()?;

    // winit's `run` consumes `event_loop` and pulls events until exit.
    // The method is marked deprecated in winit 0.30 in favor of `run_app`, but
    // the closure-based API is more ergonomic for our Engine.hander layer.
    #[allow(deprecated)]
    event_loop.run(move |event, elwt| {
        use engine::EngineHandler;
        match event {
            Event::Resumed => {
                if let Err(e) = engine.resume(elwt) {
                    log::error!("resume failed: {e:?}");
                    elwt.exit();
                }
            }
            Event::Suspended => {
                engine.suspend();
            }
            Event::WindowEvent { event, .. } => {
                if let Some(control) = engine.window_event(event, elwt) {
                    elwt.set_control_flow(control);
                }
            }
            Event::DeviceEvent { event: DeviceEvent::MouseMotion { delta: (dx, dy) }, .. } => {
                engine.on_mouse_motion(dx, dy);
            }
            Event::AboutToWait => {
                engine.about_to_wait(elwt);
            }
            _ => {}
        }
    })?;

    Ok(())
}
