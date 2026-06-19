//! Vulkan renderer. Bootstrap + per-frame loop.
//!
//! Layout summary (matches shaders/common.glsl):
//!   Set 0, binding 0: VoxelArena SSBO  -- MAX_CHUNKS * CHUNK_VOL u8
//!   Set 0, binding 1: ChunkTable SSBO  -- MAX_CHUNKS * sizeof(ChunkInfo)
//!   Set 0, binding 2: VertexSSBO       -- MAX_VERTS * sizeof(ChunkVertex)
//!   Set 0, binding 3: IndirectDrawBuf  -- 1 drawCount uint + MAX_CHUNKS * DrawCmd
//!   Set 0, binding 4: atlasSampler     -- sampler2D
//!   Set 0, binding 5: BlockTable SSBO  -- NUM_BLOCK_IDS * sizeof(BlockInfoSsbo)
//!   Set 1, binding 0: FrameUbo         -- dynamic uniform buffer

use anyhow::{Context, Result};
use std::ffi::CString;
use std::time::Instant;

use ash::{Entry, Instance, Device};
use ash::vk::{self, Extent2D, Format};

use crate::camera::Camera;
use crate::world::*;
use crate::block_table;
use crate::chunk_manager::ChunkManager;

// SPIR-V bytecode embedded into the binary at compile time.
const GEN_COMP_SPV:      &[u8] = include_bytes!("../shaders/spirv/gen.comp.spv");
const SKY_COMP_SPV:      &[u8] = include_bytes!("../shaders/spirv/sky.comp.spv");
const MESH_COMP_SPV:     &[u8] = include_bytes!("../shaders/spirv/mesh.comp.spv");
const FINALIZE_COMP_SPV: &[u8] = include_bytes!("../shaders/spirv/finalize.comp.spv");
const RAYCAST_COMP_SPV:  &[u8] = include_bytes!("../shaders/spirv/raycast.comp.spv");
const EDIT_COMP_SPV:     &[u8] = include_bytes!("../shaders/spirv/edit.comp.spv");
const VERT_SPV:          &[u8] = include_bytes!("../shaders/spirv/passthrough.vert.spv");
const FRAG_SPV:          &[u8] = include_bytes!("../shaders/spirv/passthrough.frag.spv");

const MAX_FRAMES_IN_FLIGHT: usize = 2;

pub struct Buffer {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    pub mapped: *mut std::ffi::c_void,
}

impl Buffer {
    pub fn copy_host(&self, src: &[u8]) {
        assert!(!self.mapped.is_null(), "Buffer not mapped: cannot copy_host");
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.mapped as *mut u8, src.len());
        }
    }
    pub fn as_bytes(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.mapped as *mut u8, self.size as usize) }
    }
}

pub struct Image {
    pub image: vk::Image,
    pub mem: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub _format: Format,
    pub _extent: vk::Extent3D,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    /// Dedicated compute command buffer for this frame's GPU gen/sky/mesh/finalize/raycast.
    /// Reused every frame after fence wait -- no per-frame alloc.
    compute_cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Binary semaphore signaled by vkAcquireNextImageKHR; waited on by graphics submit.
    image_acquire_sem: vk::Semaphore,
    /// Binary semaphore signaled by graphics submit; waited on by vkQueuePresentKHR.
    render_done_sem: vk::Semaphore,
    /// Binary semaphore signaled by compute submit; waited on by graphics submit
    /// (and by next frame's fence implicitly via graphics fence). Lets CPU
    /// submit graphics without waiting for compute to finish on the CPU side.
    compute_done_sem: vk::Semaphore,
}

pub struct Renderer {
    _entry: Entry,
    instance: Instance,
    physical_device: vk::PhysicalDevice,
    device: Device,
    pub queue: vk::Queue,
    pub _queue_family: u32,
    swapchain_ext: ash::khr::swapchain::Device,
    surface_ext: ash::khr::surface::Instance,

    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub swapchain_images: Vec<vk::Image>,
    pub swapchain_views: Vec<vk::ImageView>,
    pub swapchain_format: Format,
    pub swapchain_extent: Extent2D,
    depth_image: Image,

    descriptor_pool: vk::DescriptorPool,
    set0_layout: vk::DescriptorSetLayout,
    set1_layout: vk::DescriptorSetLayout,
    set0: vk::DescriptorSet,
    frame_ubo_set: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],

    pipeline_layout: vk::PipelineLayout,
    graphics_pipeline: vk::Pipeline,
    gen_pipeline: vk::Pipeline,
    sky_pipeline: vk::Pipeline,
    mesh_pipeline: vk::Pipeline,
    finalize_pipeline: vk::Pipeline,
    raycast_pipeline: vk::Pipeline,
    edit_pipeline: vk::Pipeline,
    _compute_push_const_range: vk::PushConstantRange,

    sampler: vk::Sampler,

    voxel_arena: Buffer,
    chunk_table: Buffer,
    vertex_ssbo: Buffer,
    indirect_buf: Buffer,
    block_table_ssbo: Buffer,
    atlas_image: Image,
    chunk_jobs_buf: Buffer,    // ChunkJobsBuf: MAX_ACTIVE_CHUNKS u32s, host-visible
    raycast_result_buf: Buffer, // RaycastBuf: 32 bytes, host-visible
    edit_cmd_buf: Buffer,        // EditCmd: 32 bytes, host-visible
    sky_arena: Buffer,            // 1 byte per voxel; skylight cache (bit 0 = sky-exposed)

    frame_ubo: Buffer,
    frame_ubo_offsets: [u64; MAX_FRAMES_IN_FLIGHT],

    cmd_pool: vk::CommandPool,
    frames: [FrameSync; MAX_FRAMES_IN_FLIGHT],
    frame_index: usize,
    frame_counter: u64,

    out_of_date: bool,
    startup_time: Instant,

    chunk_manager: ChunkManager,
    first_frame: bool,

    /// Result of last frame's raycast. Used to compute placement coordinates for break/place.
    pub last_raycast: RaycastResult,
    /// Pending edit to dispatch this frame (set externally by the engine).
    pub pending_edit: EditCmd,
}

unsafe impl Send for Renderer {}
unsafe impl Sync for Renderer {}

impl Renderer {
    pub fn new(window: &winit::window::Window) -> Result<Self> {
        use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
        let entry = unsafe { Entry::load()? };
        let instance = create_instance(&entry, window)?;
        let display_handle = window.display_handle()?.as_raw();
        let window_handle = window.window_handle()?.as_raw();
        let surface = unsafe { ash_window::create_surface(&entry, &instance,
            display_handle, window_handle, None) }.context("create surface")?;
        let physical_device = pick_physical_device(&instance)?;
        let surface_ext = ash::khr::surface::Instance::new(&entry, &instance);
        let queue_family = pick_queue_family(&instance, physical_device, &surface_ext, &surface)?;
        let device = create_device(&instance, physical_device, queue_family)?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_ext = ash::khr::swapchain::Device::new(&instance, &device);

        let (swapchain, swapchain_images, swapchain_format, swapchain_extent)
            = create_swapchain(&instance, physical_device, &device, &surface_ext, surface,
                vk::Extent2D { width: window.inner_size().width, height: window.inner_size().height })?;
        let mut swapchain_views = Vec::with_capacity(swapchain_images.len());
        for &img in &swapchain_images {
            swapchain_views.push(create_image_view(&device, img, swapchain_format, vk::ImageAspectFlags::COLOR)?);
        }
        let depth_image = create_depth_image(&instance, physical_device, &device, swapchain_extent)?;

        let voxel_arena   = create_buffer(&instance, physical_device, &device,
            (MAX_CHUNKS * CHUNK_VOL) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let chunk_table   = create_buffer(&instance, physical_device, &device,
            (MAX_CHUNKS * std::mem::size_of::<ChunkInfo>()) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let vertex_ssbo   = create_buffer(&instance, physical_device, &device,
            (MAX_VERTS * std::mem::size_of::<ChunkVertex>()) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let indirect_buf  = create_buffer(&instance, physical_device, &device,
            (16 + MAX_ACTIVE_CHUNKS * std::mem::size_of::<DrawCmd>()) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;

        let chunk_jobs_buf = create_buffer(&instance, physical_device, &device,
            // Worst case g+m+a = 3 * MAX_ACTIVE_CHUNKS u32 entries (every active
            // chunk simultaneously new + meshed + active). Round up to 4x for headroom.
            (MAX_ACTIVE_CHUNKS * 16) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;

        let raycast_result_buf = create_buffer(&instance, physical_device, &device,
            RAYCAST_RESULT_SIZE,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;

        let edit_cmd_buf = create_buffer(&instance, physical_device, &device,
            EDIT_CMD_SIZE,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;

        // Skylight cache: 1 byte per voxel mirror of voxelArena.
        // Writes by sky.comp, reads by mesh.comp. (MAX_CHUNKS * 4096 = 32 MB.)
        let sky_arena = create_buffer(&instance, physical_device, &device,
            (MAX_CHUNKS * CHUNK_VOL) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;

        let block_table_ssbo = {
            let mut entries: Vec<BlockInfoSsbo> = Vec::with_capacity(block_table::NUM_BLOCK_IDS);
            for def in block_table::BLOCK_DEFS.iter() {
                entries.push(BlockInfoSsbo {
                    top:        def.top as u32,
                    bottom:     def.bottom as u32,
                    side:       def.side as u32,
                    flags:      def.flags as u32,
                    emissive:   def.emissive as u32,
                    tint_top:    def.tint_top,
                    tint_side:   def.tint_side,
                    tint_bottom: def.tint_bottom,
                });
            }
            let buf = create_buffer(&instance, physical_device, &device,
                (block_table::NUM_BLOCK_IDS * std::mem::size_of::<BlockInfoSsbo>()) as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
            buf.copy_host(bytemuck::cast_slice(&entries));
            buf
        };

        let min_ubo_align = unsafe {
            instance.get_physical_device_properties(physical_device)
                .limits.min_uniform_buffer_offset_alignment
        };
        let ubo_aligned_size = align_up(FRAME_UBO_SIZE, min_ubo_align.max(256) as u64);
        let frame_ubo = create_buffer(&instance, physical_device, &device,
            ubo_aligned_size * MAX_FRAMES_IN_FLIGHT as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let frame_ubo_offsets = [0u64, ubo_aligned_size];

        let atlas_image = create_atlas_image(&device, &instance, physical_device, queue_family)?;
        let sampler = create_sampler(&device, &instance, physical_device)?;

        let (set0_layout, set1_layout, descriptor_pool, set0, frame_ubo_set)
            = create_descriptors(&device, &voxel_arena, &chunk_table, &vertex_ssbo,
                                 &indirect_buf, &atlas_image, &block_table_ssbo,
                                 &sampler, &frame_ubo, ubo_aligned_size, &chunk_jobs_buf,
                                 &raycast_result_buf, &edit_cmd_buf, &sky_arena)?;

        let compute_push_const_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<ComputePushConstant>() as u32);
        let set_layouts = [set0_layout, set1_layout];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(std::slice::from_ref(&compute_push_const_range)), None)
        }?;
        let graphics_pipeline = create_graphics_pipeline(&device, pipeline_layout,
            VERT_SPV, FRAG_SPV, swapchain_format)?;
        let gen_pipeline = create_compute_pipeline(&device, pipeline_layout, GEN_COMP_SPV)?;
        let sky_pipeline = create_compute_pipeline(&device, pipeline_layout, SKY_COMP_SPV)?;
        let mesh_pipeline = create_compute_pipeline(&device, pipeline_layout, MESH_COMP_SPV)?;
        let finalize_pipeline = create_compute_pipeline(&device, pipeline_layout, FINALIZE_COMP_SPV)?;
        let raycast_pipeline = create_compute_pipeline(&device, pipeline_layout, RAYCAST_COMP_SPV)?;
        let edit_pipeline = create_compute_pipeline(&device, pipeline_layout, EDIT_COMP_SPV)?;

        let cmd_pool = unsafe {
            device.create_command_pool(&vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
        }?;
        let cmd_bufs = unsafe {
            device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32))?
        };
        let compute_cmd_bufs = unsafe {
            device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32))?
        };
        let mut frames = [(); MAX_FRAMES_IN_FLIGHT].map(|_| FrameSync {
            cmd: vk::CommandBuffer::null(),
            compute_cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            image_acquire_sem: vk::Semaphore::null(),
            render_done_sem: vk::Semaphore::null(),
            compute_done_sem: vk::Semaphore::null(),
        });
        for (i, f) in frames.iter_mut().enumerate() {
            f.cmd = cmd_bufs[i];
            f.compute_cmd = compute_cmd_bufs[i];
            f.fence = unsafe {
                device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)?
            };
            f.image_acquire_sem = unsafe {
                device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            };
            f.render_done_sem = unsafe {
                device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            };
            f.compute_done_sem = unsafe {
                device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            };
        }

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            _queue_family: queue_family, queue,
            swapchain_ext, surface_ext,
            surface,
            swapchain, swapchain_images, swapchain_views, swapchain_format, swapchain_extent,
            depth_image,
            descriptor_pool, set0_layout, set1_layout, set0, frame_ubo_set,
            pipeline_layout, graphics_pipeline, gen_pipeline, sky_pipeline, mesh_pipeline, finalize_pipeline,
            raycast_pipeline, edit_pipeline,
            _compute_push_const_range: compute_push_const_range,
            sampler,
            voxel_arena, chunk_table, vertex_ssbo, indirect_buf, block_table_ssbo, atlas_image,
            chunk_jobs_buf, raycast_result_buf, edit_cmd_buf, sky_arena,
            frame_ubo, frame_ubo_offsets,
            cmd_pool, frames,
            frame_index: 0, frame_counter: 0,
            out_of_date: false,
            startup_time: Instant::now(),
            chunk_manager: ChunkManager::new(),
            first_frame: true,
            last_raycast: RaycastResult::default(),
            pending_edit: EditCmd::default(),
        })
    }

    pub fn aspect(&self) -> f32 {
        let (w, h) = (self.swapchain_extent.width, self.swapchain_extent.height);
        if w == 0 || h == 0 { 1.0 } else { w as f32 / h as f32 }
    }

    pub fn extent(&self) -> ((u32, u32), bool) {
        ((self.swapchain_extent.width, self.swapchain_extent.height), self.out_of_date)
    }

    pub fn is_swapchain_out_of_date(&self) -> bool { self.out_of_date }

    pub fn mark_swapchain_out_of_date(&mut self) { self.out_of_date = true; }

    /// Bootstrap routine: zero out chunk table + indirect buffer + job list +
    /// raycast/edit buffers.
    pub fn init_chunk_manager(&mut self) -> Result<()> {
        let chunk_bytes = self.chunk_table.as_bytes();
        for b in chunk_bytes.iter_mut() { *b = 0; }
        let indirect_bytes = self.indirect_buf.as_bytes();
        for b in indirect_bytes.iter_mut() { *b = 0; }
        let jobs_bytes = self.chunk_jobs_buf.as_bytes();
        for b in jobs_bytes.iter_mut() { *b = 0; }
        let raycast_bytes = self.raycast_result_buf.as_bytes();
        for b in raycast_bytes.iter_mut() { *b = 0; }
        let edit_bytes = self.edit_cmd_buf.as_bytes();
        for b in edit_bytes.iter_mut() { *b = 0; }
        Ok(())
    }

    /// Public API for the engine to request a break (left click) at the last raycast hit.
    pub fn request_break(&mut self) {
        if self.last_raycast.did_hit == 0 { return; }
        self.pending_edit = EditCmd {
            apply_flag: 1,
            chunk_idx: self.last_raycast.chunk_idx,
            voxel_x: self.last_raycast.voxel_x,
            voxel_y: self.last_raycast.voxel_y,
            voxel_z: self.last_raycast.voxel_z,
            new_block_id: 0,  // AIR
            block_id_for_adj: 0,
            pad: 0,
        };
    }

    /// Public API for the engine to request a place (right click) at the last raycast hit.
    /// `block_id` is the block to place adjacent to the hit voxel (shifted by the face normal).
    pub fn request_place(&mut self, block_id: u32) {
        if self.last_raycast.did_hit == 0 { return; }
        // Offset the placement coord by one along the face normal.
        const FACE_OFFSETS: [(i32, i32, i32); 6] = [
            ( 1, 0, 0), (-1, 0, 0),
            ( 0, 1, 0), ( 0,-1, 0),
            ( 0, 0, 1), ( 0, 0,-1),
        ];
        let normal = self.last_raycast.normal as usize;
        if normal < 6 {
            let (dx, dy, dz) = FACE_OFFSETS[normal];
            // Try to place in neighbor chunk; the edit.comp shader handles local coords,
            // so for placement we may need to walk to the neighbor chunk.
            let vx = self.last_raycast.voxel_x as i32 + dx;
            let vy = self.last_raycast.voxel_y as i32 + dy;
            let vz = self.last_raycast.voxel_z as i32 + dz;
            // For v1 simplicity: only place if coords stay within the same chunk.
            // V2 will resolve cross-chunk placement via neighbor handle lookup.
            if vx >= 0 && vx < 16 && vy >= 0 && vy < 16 && vz >= 0 && vz < 16 {
                self.pending_edit = EditCmd {
                    apply_flag: 1,
                    chunk_idx: self.last_raycast.chunk_idx,
                    voxel_x: vx as u32,
                    voxel_y: vy as u32,
                    voxel_z: vz as u32,
                    new_block_id: block_id,
                    block_id_for_adj: 0,
                    pad: 0,
                };
            }
        }
    }

    fn begin_one_time(&self) -> Result<vk::CommandBuffer> {
        let cmd = unsafe {
            self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1))?[0]
        };
        unsafe {
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        Ok(cmd)
    }

    fn end_one_time(&self, cmd: vk::CommandBuffer) -> Result<()> {
        log::trace!("end_one_time: end_command_buffer");
        unsafe { self.device.end_command_buffer(cmd)?; }
        log::trace!("end_one_time: queue_submit");
        let submits = [vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&cmd))];
        unsafe {
            self.device.queue_submit(self.queue, &submits, vk::Fence::null())?;
            log::trace!("end_one_time: queue_wait_idle");
            match self.device.queue_wait_idle(self.queue) {
                Ok(()) => { log::trace!("end_one_time: queue_wait_idle ok"); }
                Err(e) => {
                    log::warn!("queue_wait_idle after one-time cmd failed: {e:?}");
                    let _ = self.device.device_wait_idle();
                }
            }
            log::trace!("end_one_time: free_command_buffers");
            self.device.free_command_buffers(self.cmd_pool, std::slice::from_ref(&cmd));
            log::trace!("end_one_time: free ok");
        }
        Ok(())
    }

    pub fn recreate_swapchain(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 { return; }
        // Skip the recreate if the requested size matches the current one
        // (winit fires a redundant Resized right after Resumed).
        if width == self.swapchain_extent.width && height == self.swapchain_extent.height
           && !self.out_of_date {
            return;
        }
        if let Err(e) = self.recreate_swapchain_inner(width, height) {
            log::warn!("recreate_swapchain: {:?}", e);
        }
        self.out_of_date = false;
    }

    fn recreate_swapchain_inner(&mut self, width: u32, height: u32) -> Result<()> {
        unsafe { self.device.device_wait_idle()?; }

        // Destroy the OLD swapchain and its views BEFORE creating a new one.
        // Otherwise the surface is still bound and create_swapchain_khr returns
        // ERROR_NATIVE_WINDOW_IN_USE_KHR.
        for &v in &self.swapchain_views { unsafe { self.device.destroy_image_view(v, None); } }
        self.swapchain_views.clear();
        unsafe { self.device.destroy_image_view(self.depth_image.view, None); }
        unsafe { self.device.destroy_image(self.depth_image.image, None); }
        unsafe { self.device.free_memory(self.depth_image.mem, None); }
        unsafe { self.swapchain_ext.destroy_swapchain(self.swapchain, None); }

        let (swapchain, swapchain_images, swapchain_format, swapchain_extent)
            = create_swapchain(&self.instance, self.physical_device, &self.device,
                &self.surface_ext, self.surface,
                vk::Extent2D { width, height })?;
        let mut swapchain_views = Vec::with_capacity(swapchain_images.len());
        for &img in &swapchain_images {
            swapchain_views.push(create_image_view(&self.device, img, swapchain_format, vk::ImageAspectFlags::COLOR)?);
        }
        let depth_image = create_depth_image(&self.instance, self.physical_device, &self.device, swapchain_extent)?;
        self.swapchain = swapchain;
        self.swapchain_images = swapchain_images;
        self.swapchain_views = swapchain_views;
        self.swapchain_format = swapchain_format;
        self.swapchain_extent = swapchain_extent;
        self.depth_image = depth_image;
        Ok(())
    }

    pub fn render_frame(&mut self, cam: &Camera) -> Result<()> {
        let frame_idx = self.frame_index;

        // If a resize was requested, attempt recreate (may fail silently on WSLg).
        if self.out_of_date {
            let caps = unsafe {
                self.surface_ext.get_physical_device_surface_capabilities(
                    self.physical_device, self.surface)
            };
            if let Ok(caps) = caps {
                if caps.current_extent.width != u32::MAX {
                    self.recreate_swapchain(caps.current_extent.width, caps.current_extent.height);
                } else {
                    let ext = self.swapchain_extent;
                    self.recreate_swapchain(ext.width, ext.height);
                }
            }
            self.out_of_date = false;
        }

        let frame = &self.frames[frame_idx];

        unsafe {
            self.device.wait_for_fences(std::slice::from_ref(&frame.fence), true, u64::MAX)?;
            self.device.reset_fences(std::slice::from_ref(&frame.fence))?;
        }

        // ----------------- CPU-side chunk bookkeeping ----------------
        // 1) Tick chunk manager — updates chunk_table bytes in place + builds
        //    job lists for gen/mesh/active.
        let player_chunk = ChunkManager::player_chunk(cam.pos);
        {
            let bytes = self.chunk_table.as_bytes();
            let ptr = bytes.as_mut_ptr() as *mut ChunkInfo;
            let len = bytes.len() / std::mem::size_of::<ChunkInfo>();
            let table: &mut [ChunkInfo] = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            self.chunk_manager.tick(player_chunk, table);
        }
        log::debug!("chunk_mgr: {}", self.chunk_manager.debug_stats());

        // 2) Write the three job lists into chunkJobs SSBO at fixed offsets (in u32s).
        //    Layout: [0..g): gen jobs, [g..g+m): mesh jobs, [g+m..g+m+a): active list.
        let g = self.chunk_manager.gen_jobs.len();
        let m = self.chunk_manager.mesh_jobs.len();
        let a = self.chunk_manager.active_list.len();
        let gen_offset = 0u32;
        let mesh_offset = g as u32;
        let active_offset = (g + m) as u32;
        {
            let jobs_bytes = self.chunk_jobs_buf.as_bytes();
            // Zero out enough of the buffer.
            let total_bytes_needed = (g + m + a) * 4;
            if total_bytes_needed > jobs_bytes.len() {
                log::warn!("chunk_jobs_buf overflow: needed {}B, have {}B (g={} m={} a={})",
                    total_bytes_needed, jobs_bytes.len(), g, m, a);
            }
            for b in jobs_bytes.iter_mut().take(total_bytes_needed) { *b = 0; }
            let mut offset = 0usize;
            for &h in &self.chunk_manager.gen_jobs {
                let s: &mut [u8; 4] = bytemuck::from_bytes_mut(&mut jobs_bytes[offset..offset+4]);
                *s = h.to_le_bytes();
                offset += 4;
            }
            for &h in &self.chunk_manager.mesh_jobs {
                let s: &mut [u8; 4] = bytemuck::from_bytes_mut(&mut jobs_bytes[offset..offset+4]);
                *s = h.to_le_bytes();
                offset += 4;
            }
            for &h in &self.chunk_manager.active_list {
                let s: &mut [u8; 4] = bytemuck::from_bytes_mut(&mut jobs_bytes[offset..offset+4]);
                *s = h.to_le_bytes();
                offset += 4;
            }
            // Zero indirect_buf.drawCount.
            let indirect_bytes = self.indirect_buf.as_bytes();
            for b in indirect_bytes.iter_mut().take(16) { *b = 0; }
        }

        // 3) Write FrameUbo for this frame.
        let vp = cam.view_proj();
        let iv = vp.inverse();
        let dt = self.startup_time.elapsed().as_secs_f32();
        let sun_dir = glam::Vec3::new(0.4f32.sin() * 0.5, 0.9f32.cos(), 0.4f32.cos()).normalize();
        let ubo = FrameUbo {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: iv.to_cols_array_2d(),
            cam_pos: [cam.pos.x, cam.pos.y, cam.pos.z, dt],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 1.0],
            fog_color_pat: [0.55, 0.75, 0.95, dt],
            near_far: [0.05, 4096.0],
            viewport: [self.swapchain_extent.width as f32, self.swapchain_extent.height as f32],
            frame_counter: self.frame_counter as u32,
            player_chunk: [player_chunk.x as u32, player_chunk.y as u32, player_chunk.z as u32],
        };
        let offset = self.frame_ubo_offsets[frame_idx];
        unsafe {
            let dst = std::slice::from_raw_parts_mut(
                (self.frame_ubo.mapped as *mut u8).add(offset as usize),
                std::mem::size_of::<FrameUbo>());
            dst.copy_from_slice(bytemuck::bytes_of(&ubo));
        }

        // ----------------- Compute submit (edit + gen + sky + mesh + finalize + raycast) -----------------
        // Single command buffer per frame; CPU does NOT wait for completion --
        // it signals compute_done_sem[frame_idx], which the graphics submit
        // waits on. CPU stays free. The fence (waited next frame) guarantees
        // GPU compute done by the time we read raycast result on the host.
        log::debug!("compute submit: g={} m={} a={}", g, m, a);

        // Push pending edit (if any) into the edit_cmd SSBO so edit.comp can consume it.
        if self.pending_edit.apply_flag != 0 {
            let edit_bytes = self.edit_cmd_buf.as_bytes();
            let src = bytemuck::bytes_of(&self.pending_edit);
            edit_bytes[..src.len()].copy_from_slice(src);
            self.pending_edit.apply_flag = 0;  // clear CPU side; shader clears its side after consume.
        }

        // Always record + submit compute (even if no jobs) so raycast runs
        // every frame for crosshair/break/place targeting. Cost is tiny when
        // there are no gen/sky/mesh jobs (just the raycast dispatch).
        let frame_local_for_compute = self.frame_index;
        let compute_cmd = self.frames[frame_local_for_compute].compute_cmd;
        unsafe { self.device.reset_command_buffer(compute_cmd, vk::CommandBufferResetFlags::empty())?; }
        unsafe {
            self.device.begin_command_buffer(compute_cmd, &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        unsafe {
            let dev = &self.device;
            dev.cmd_bind_descriptor_sets(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout,
                0, std::slice::from_ref(&self.set0), &[]);

            // ---- EDIT pass (consumes pending break/place): 1 invocation.
            dev.cmd_bind_pipeline(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.edit_pipeline);
            let pc = ComputePushConstant { job_count: 1, job_offset: 0 };
            dev.cmd_push_constants(compute_cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE,
                0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(compute_cmd, 1, 1, 1);

            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            dev.cmd_pipeline_barrier(compute_cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&barrier), &[], &[]);

            // ---- GEN pass: one workgroup per chunk (local_size 16x16x1).
            if g > 0 {
                dev.cmd_bind_pipeline(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.gen_pipeline);
                let pc = ComputePushConstant { job_count: g as u32, job_offset: gen_offset };
                dev.cmd_push_constants(compute_cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE,
                    0, bytemuck::bytes_of(&pc));
                dev.cmd_dispatch(compute_cmd, g as u32, 1, 1);

                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                dev.cmd_pipeline_barrier(compute_cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&barrier), &[], &[]);
            }

            // ---- SKY pass: 1 workgroup per mesh job (chunks about to be meshed).
            // Runs on the SAME list as mesh (m) -- those are CS_GENERATED or
            // CS_DIRTY. Computes per-column skylight into skyArena in O(32)
            // per column instead of per-voxel O(256) ray scans in mesh.comp.
            if m > 0 {
                dev.cmd_bind_pipeline(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.sky_pipeline);
                let pc = ComputePushConstant { job_count: m as u32, job_offset: mesh_offset };
                dev.cmd_push_constants(compute_cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE,
                    0, bytemuck::bytes_of(&pc));
                dev.cmd_dispatch(compute_cmd, m as u32, 1, 1);

                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                dev.cmd_pipeline_barrier(compute_cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&barrier), &[], &[]);
            }

            // ---- MESH pass: one workgroup per chunk (local_size 16x16x16).
            if m > 0 {
                dev.cmd_bind_pipeline(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.mesh_pipeline);
                let pc = ComputePushConstant { job_count: m as u32, job_offset: mesh_offset };
                dev.cmd_push_constants(compute_cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE,
                    0, bytemuck::bytes_of(&pc));
                dev.cmd_dispatch(compute_cmd, m as u32, 1, 1);

                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                dev.cmd_pipeline_barrier(compute_cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&barrier), &[], &[]);
            }

            // ---- FINALIZE pass: 64 invocations per workgroup.
            if a > 0 {
                dev.cmd_bind_pipeline(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.finalize_pipeline);
                let pc = ComputePushConstant { job_count: a as u32, job_offset: active_offset };
                dev.cmd_push_constants(compute_cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE,
                    0, bytemuck::bytes_of(&pc));
                let wg = ((a as u32) + 63) / 64;
                dev.cmd_dispatch(compute_cmd, wg, 1, 1);

                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ);
                dev.cmd_pipeline_barrier(compute_cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&barrier), &[], &[]);
            }

            // ---- RAYCAST pass: 1 workgroup, 1 invocation.
            dev.cmd_bind_pipeline(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.raycast_pipeline);

            // Bind set 1 (FrameUbo) -- raycast reads frame.camPos + invViewProj.
            let offset_u32 = self.frame_ubo_offsets[frame_local_for_compute] as u32;
            dev.cmd_bind_descriptor_sets(compute_cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout,
                1, std::slice::from_ref(&self.frame_ubo_set[frame_local_for_compute]),
                std::slice::from_ref(&offset_u32));

            let pc = ComputePushConstant { job_count: 1, job_offset: 0 };
            dev.cmd_push_constants(compute_cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE,
                0, bytemuck::bytes_of(&pc));
            dev.cmd_dispatch(compute_cmd, 1, 1, 1);

            // Host-read barrier so we can read the raycast result next frame
            // (after fence wait), without blocking the CPU this frame.
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            dev.cmd_pipeline_barrier(compute_cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&barrier), &[], &[]);

            self.device.end_command_buffer(compute_cmd)?;
        }

        // Submit compute: signals compute_done_sem[frame_idx], no CPU wait.
        let compute_signal_sems = [self.frames[frame_local_for_compute].compute_done_sem];
        let compute_submits = [vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&compute_cmd))
            .signal_semaphores(&compute_signal_sems)];
        unsafe {
            self.device.queue_submit(self.queue, &compute_submits, vk::Fence::null())?;
        }
        self.first_frame = false;

        // Read back the PREVIOUS frame's raycast result -- safe because we
        // waited on this frame_idx's fence at the top of render_frame, which
        // was signaled by the previous frame's graphics submit (which itself
        // waited on the previous compute_done_sem). 1-frame latency is fine
        // for break/place targeting.
        let raycast_bytes = self.raycast_result_buf.as_bytes();
        let result: &RaycastResult = bytemuck::from_bytes(&raycast_bytes[..std::mem::size_of::<RaycastResult>()]);
        self.last_raycast = *result;
        log::debug!("raycast readback (1-frame stale): did_hit={}", self.last_raycast.did_hit);

        // ----------------- Graphics submit -----------------
        // Acquire next image. The image_acquire_sem signals when acquire is complete;
        // we wait on it in queue_submit so the GPU doesn't render to an un-acquired image.
        log::debug!("acquire_next_image");
        let frame_idx_local = self.frame_index;
        let frame_local = &self.frames[frame_idx_local];
        let (next_idx, suboptimal) = unsafe {
            self.swapchain_ext.acquire_next_image(
                self.swapchain, u64::MAX, frame_local.image_acquire_sem, vk::Fence::null())?
        };
        log::debug!("acquire_next_image: idx={}", next_idx);
        if suboptimal { self.out_of_date = true; }
        if self.out_of_date { return Ok(()); }

        let cmd = frame.cmd;
        unsafe { self.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?; }
        log::debug!("graphics_cmd recorded: begin");
        unsafe {
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        }

        let dev = &self.device;

        let color_barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(self.swapchain_images[next_idx as usize])
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS,
            });
        let depth_barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS)
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .image(self.depth_image.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS,
            });
        let img_barriers = [color_barrier, depth_barrier];
        let dep_info = vk::DependencyInfo::default().image_memory_barriers(&img_barriers);
        unsafe { dev.cmd_pipeline_barrier2(cmd, &dep_info); }

        let color_clear = vk::ClearValue { color: vk::ClearColorValue { float32: [0.55, 0.75, 0.95, 1.0] } };
        let depth_clear = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } };
        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.swapchain_views[next_idx as usize])
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(color_clear);
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.depth_image.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(depth_clear);
        let color_atts = [color_attachment];
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: self.swapchain_extent })
            .layer_count(1)
            .color_attachments(&color_atts)
            .depth_attachment(&depth_attachment);
        unsafe {
            dev.cmd_begin_rendering(cmd, &rendering);

            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.graphics_pipeline);
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_layout,
                0, std::slice::from_ref(&self.set0), &[]);
            let offset_u32 = self.frame_ubo_offsets[frame_idx] as u32;
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_layout,
                1, std::slice::from_ref(&self.frame_ubo_set[frame_idx]), std::slice::from_ref(&offset_u32));
            let viewport = vk::Viewport {
                x: 0.0, y: 0.0,
                width: self.swapchain_extent.width as f32,
                height: self.swapchain_extent.height as f32,
                min_depth: 0.0, max_depth: 1.0,
            };
            dev.cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            let scissor = vk::Rect2D { offset: vk::Offset2D::default(), extent: self.swapchain_extent };
            dev.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
            dev.cmd_bind_vertex_buffers(cmd, 0, std::slice::from_ref(&self.vertex_ssbo.buf), &[0]);

            // Multi-draw indirect: read drawCount from host-visible indirect buffer.
            let indirect_bytes = self.indirect_buf.as_bytes();
            let draws_to_issue = bytemuck::from_bytes::<u32>(&indirect_bytes[..4]);
            if *draws_to_issue > 0 {
                dev.cmd_draw_indirect(cmd, self.indirect_buf.buf, 16, *draws_to_issue, 16);
            }

            dev.cmd_end_rendering(cmd);

            // Transition to PRESENT_SRC.
            let present_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(self.swapchain_images[next_idx as usize])
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS,
                    base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS,
                });
            let img_barriers = [present_barrier];
            let dep_info = vk::DependencyInfo::default().image_memory_barriers(&img_barriers);
            dev.cmd_pipeline_barrier2(cmd, &dep_info);
        }
        unsafe { self.device.end_command_buffer(cmd)?; }
        log::debug!("graphics_cmd recorded: end");

        // Submit with: wait on image_acquire_sem before drawing AND on
        // compute_done_sem before reading SSBOs/indirect draw, then signal
        // render_done_sem + fence. CPU has not waited on compute -- the GPU
        // handles the dependency via the semaphore.
        let wait_stages = [
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,  // image_acquire_sem
            vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT,  // compute_done_sem
        ];
        let wait_sems = [
            frame.image_acquire_sem,
            frame.compute_done_sem,
        ];
        let signal_sems = [frame.render_done_sem];
        let submits = [vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&cmd))
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .signal_semaphores(&signal_sems)];
        log::debug!("queue_submit graphics");
        unsafe {
            self.device.queue_submit(self.queue, &submits, frame.fence)?;
        }
        log::debug!("queue_submit ok");

        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&frame.render_done_sem))
            .swapchains(std::slice::from_ref(&self.swapchain))
            .image_indices(std::slice::from_ref(&next_idx));
        log::debug!("queue_present");
        unsafe {
            self.swapchain_ext.queue_present(self.queue, &present)?;
        }
        log::debug!("queue_present ok");
        self.frame_index = (self.frame_index + 1) % MAX_FRAMES_IN_FLIGHT;
        self.frame_counter = self.frame_counter.wrapping_add(1);
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().ok();
            for f in &self.frames {
                self.device.destroy_fence(f.fence, None);
                self.device.destroy_semaphore(f.image_acquire_sem, None);
                self.device.destroy_semaphore(f.render_done_sem, None);
                self.device.destroy_semaphore(f.compute_done_sem, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_descriptor_set_layout(self.set0_layout, None);
            self.device.destroy_descriptor_set_layout(self.set1_layout, None);
            self.device.destroy_pipeline(self.graphics_pipeline, None);
            self.device.destroy_pipeline(self.gen_pipeline, None);
            self.device.destroy_pipeline(self.sky_pipeline, None);
            self.device.destroy_pipeline(self.mesh_pipeline, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_sampler(self.sampler, None);
            for buf in [&self.voxel_arena, &self.chunk_table, &self.vertex_ssbo,
                        &self.indirect_buf, &self.block_table_ssbo, &self.frame_ubo,
                        &self.chunk_jobs_buf, &self.raycast_result_buf, &self.edit_cmd_buf,
                        &self.sky_arena] {
                if !buf.mapped.is_null() { self.device.unmap_memory(buf.mem); }
                self.device.destroy_buffer(buf.buf, None);
                self.device.free_memory(buf.mem, None);
            }
            self.device.destroy_image_view(self.atlas_image.view, None);
            self.device.destroy_image(self.atlas_image.image, None);
            self.device.free_memory(self.atlas_image.mem, None);
            for &v in &self.swapchain_views { self.device.destroy_image_view(v, None); }
            self.device.destroy_image_view(self.depth_image.view, None);
            self.device.destroy_image(self.depth_image.image, None);
            self.device.free_memory(self.depth_image.mem, None);
            self.swapchain_ext.destroy_swapchain(self.swapchain, None);
            self.surface_ext.destroy_surface(self.surface, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// ----- helpers -----------------------------------------------------------------

fn align_up(v: u64, alignment: u64) -> u64 {
    if alignment == 0 { v } else { (v + alignment - 1) & !(alignment - 1) }
}

fn create_instance(entry: &Entry, window: &winit::window::Window) -> Result<Instance> {
    use raw_window_handle::HasDisplayHandle;
    let app_name = CString::new("mcgpu").unwrap();
    let engine_name = CString::new("mcgpu-engine").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(&engine_name)
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_3);

    let display_handle = window.display_handle()?.as_raw();
    let required_exts = ash_window::enumerate_required_extensions(display_handle)?;
    let mut exts: Vec<*const std::os::raw::c_char> = required_exts.to_vec();

    let validation_layer = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
    let mut layers: Vec<*const std::os::raw::c_char> = Vec::new();
    let validation_enabled = std::env::var("MCGPU_VALIDATION").is_ok();
    let mut debug_utils_enabled = false;
    if validation_enabled {
        let avail = unsafe { entry.enumerate_instance_layer_properties()? };
        if avail.iter().any(|p| p.layer_name_as_c_str() == Ok(validation_layer.as_c_str())) {
            layers.push(validation_layer.as_ptr());
            let ext_avail = unsafe { entry.enumerate_instance_extension_properties(None)? };
            let dbg_bytes = ash::vk::EXT_DEBUG_UTILS_NAME.to_bytes();
            if ext_avail.iter().any(|e| {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(e.extension_name.as_ptr() as *const u8, e.extension_name.len())
                };
                std::ffi::CStr::from_bytes_until_nul(bytes).map(|c| c.to_bytes()) == Ok(dbg_bytes)
            }) {
                exts.push(ash::vk::EXT_DEBUG_UTILS_NAME.as_ptr());
                debug_utils_enabled = true;
            } else {
                log::warn!("VK_EXT_debug_utils not enumerated on this driver; validation messages won't be captured");
            }
        } else { log::warn!("validation layer requested but unavailable"); }
    }

    let mut debug_messenger_create_info = ash::vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(ash::vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
            | ash::vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
            | ash::vk::DebugUtilsMessageSeverityFlagsEXT::INFO)
        .message_type(ash::vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
            | ash::vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
            | ash::vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
        .pfn_user_callback(Some(debug_messenger_callback));

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&exts)
        .enabled_layer_names(&layers)
        .push_next(&mut debug_messenger_create_info);
    let instance = unsafe { entry.create_instance(&create_info, None) }.context("create_instance")?;

    // Register the debug messenger now that we have an Instance. Deliberately leaked
    // (it lives for the lifetime of the process; only created when validation is on).
    if debug_utils_enabled {
        let debug_ext = ash::ext::debug_utils::Instance::new(&entry, &instance);
        match unsafe { debug_ext.create_debug_utils_messenger(&debug_messenger_create_info, None) } {
            Ok(_m) => { let _ = _m; }
            Err(e) => log::warn!("create_debug_utils_messenger failed: {e:?}"),
        }
    }

    Ok(instance)
}

// SAFETY: callback reads message level strings via CStr::from_ptr — kept brief.
unsafe extern "system" fn debug_messenger_callback(
    msg_flags: vk::DebugUtilsMessageSeverityFlagsEXT,
    msg_types: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _p_user_data: *mut std::os::raw::c_void,
) -> vk::Bool32 {
    let level = if msg_flags.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        log::Level::Error
    } else if msg_flags.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        log::Level::Warn
    } else if msg_flags.contains(vk::DebugUtilsMessageSeverityFlagsEXT::INFO) {
        log::Level::Info
    } else { log::Level::Debug };

    let user = if p_callback_data.is_null() { String::new() } else {
        let cbd = &*p_callback_data;
        if cbd.p_message.is_null() { String::new() } else { std::ffi::CStr::from_ptr(cbd.p_message).to_string_lossy().into_owned() }
    };
    log::log!(level, "vk[{:?}]: {}", msg_types, user.trim());
    vk::FALSE
}

fn pick_physical_device(instance: &Instance) -> Result<vk::PhysicalDevice> {
    let devices = unsafe { instance.enumerate_physical_devices() }?;
    for pd in &devices {
        let props = unsafe { instance.get_physical_device_properties(*pd) };
        if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU { return Ok(*pd); }
    }
    devices.first().copied().ok_or_else(|| anyhow::anyhow!("no physical device"))
}

fn pick_queue_family(instance: &Instance, pd: vk::PhysicalDevice,
    surface_ext: &ash::khr::surface::Instance, surface: &vk::SurfaceKHR) -> Result<u32> {
    let props = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    for (i, p) in props.iter().enumerate() {
        if p.queue_count == 0 { continue; }
        let supports_g = p.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let supports_s = unsafe {
            surface_ext.get_physical_device_surface_support(pd, i as u32, *surface)?
        };
        if supports_g && supports_s { return Ok(i as u32); }
    }
    Err(anyhow::anyhow!("no graphics+present queue"))
}

fn create_device(instance: &Instance, pd: vk::PhysicalDevice, queue_family: u32) -> Result<Device> {
    let priorities = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&priorities)];
    let exts: [*const std::os::raw::c_char; 1] = [ash::vk::KHR_SWAPCHAIN_NAME.as_ptr()];
    // Enable core + Vulkan 1.2/1.3 features our shaders rely on.
    // Without these, NVIDIA's strict driver returns ERROR_DEVICE_LOST on
    // the first compute dispatch / sampler binding / vertex-shader SSBO read.
    let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default()
        .scalar_block_layout(true)
        .storage_buffer8_bit_access(true)
        .uniform_and_storage_buffer8_bit_access(true)
        .shader_int8(true);
    let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true)
        .maintenance4(true);
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    features2.features.robust_buffer_access = vk::TRUE;
    features2.features.sampler_anisotropy = vk::TRUE;
    features2.features.vertex_pipeline_stores_and_atomics = vk::TRUE;
    let create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&qci)
        .enabled_extension_names(&exts)
        .push_next(&mut vulkan12)
        .push_next(&mut vulkan13)
        .push_next(&mut features2);
    unsafe { instance.create_device(pd, &create_info, None) }.context("create_device")
}

fn create_swapchain(instance: &Instance, pd: vk::PhysicalDevice, device: &Device,
                    surface_ext: &ash::khr::surface::Instance,
                    surface: vk::SurfaceKHR, desired_extent: vk::Extent2D)
    -> Result<(vk::SwapchainKHR, Vec<vk::Image>, Format, vk::Extent2D)>
{
    let caps = unsafe { surface_ext.get_physical_device_surface_capabilities(pd, surface)? };
    let formats = unsafe { surface_ext.get_physical_device_surface_formats(pd, surface)? };
    let format = formats.iter()
        .find(|f| f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::R8G8B8A8_UNORM)
        .map(|f| f.format)
        .unwrap_or(formats[0].format);

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: desired_extent.width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: desired_extent.height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };
    let image_count = (caps.min_image_count + 1).min(
        if caps.max_image_count > 0 { caps.max_image_count } else { caps.min_image_count + 1 });

    let pre_transform = if caps.supported_transforms.contains(vk::SurfaceTransformFlagsKHR::IDENTITY) {
        vk::SurfaceTransformFlagsKHR::IDENTITY
    } else { caps.current_transform };

    let create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(format)
        .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(pre_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(vk::PresentModeKHR::FIFO)
        .clipped(true);

    let swapchain_ext = ash::khr::swapchain::Device::new(instance, device);
    let swapchain = unsafe { swapchain_ext.create_swapchain(&create_info, None)? };
    let images = unsafe { swapchain_ext.get_swapchain_images(swapchain)? };
    Ok((swapchain, images, format, extent))
}

fn create_image_view(device: &Device, image: vk::Image, format: Format, aspect: vk::ImageAspectFlags)
    -> Result<vk::ImageView>
{
    let create_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS,
        });
    unsafe { device.create_image_view(&create_info, None) }.context("create_image_view")
}

fn create_depth_image(instance: &Instance, pd: vk::PhysicalDevice, device: &Device,
                      extent: vk::Extent2D) -> Result<Image> {
    let format = vk::Format::D32_SFLOAT;
    let create_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = unsafe { device.create_image(&create_info, None)? };
    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let ty = find_memory_type(instance, pd, reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .or_else(|_| find_memory_type(instance, pd, reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE))?;
    let mem = unsafe {
        device.allocate_memory(&vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(ty), None)?
    };
    unsafe { device.bind_image_memory(image, mem, 0)?; }
    let view = create_image_view(device, image, format, vk::ImageAspectFlags::DEPTH)?;
    Ok(Image { image, mem, view, _format: format,
        _extent: vk::Extent3D { width: extent.width, height: extent.height, depth: 1 } })
}

fn create_buffer(instance: &Instance, pd: vk::PhysicalDevice, device: &Device,
    size: vk::DeviceSize, usage: vk::BufferUsageFlags,
    props_required: vk::MemoryPropertyFlags,
) -> Result<Buffer> {
    let create_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buf = unsafe { device.create_buffer(&create_info, None)? };
    let reqs = unsafe { device.get_buffer_memory_requirements(buf) };
    let ty = find_memory_type(instance, pd, reqs.memory_type_bits, props_required)
        .or_else(|_| find_memory_type(instance, pd, reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT))?;
    let mem = unsafe {
        device.allocate_memory(&vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(ty), None)?
    };
    unsafe { device.bind_buffer_memory(buf, mem, 0)?; }

    let mapped: *mut std::ffi::c_void = if props_required.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
        unsafe { device.map_memory(mem, 0, reqs.size, vk::MemoryMapFlags::empty())? }
    } else { std::ptr::null_mut() };

    Ok(Buffer { buf, mem, size: reqs.size, mapped })
}

fn find_memory_type(instance: &Instance, pd: vk::PhysicalDevice,
                    type_bits: u32, props_required: vk::MemoryPropertyFlags) -> Result<u32> {
    let props = unsafe { instance.get_physical_device_memory_properties(pd) };
    for i in 0..props.memory_type_count as u32 {
        if (type_bits & (1 << i)) != 0
            && props.memory_types[i as usize].property_flags.contains(props_required) {
            return Ok(i);
        }
    }
    Err(anyhow::anyhow!("no matching memory type"))
}

fn create_atlas_image(device: &Device, instance: &Instance, pd: vk::PhysicalDevice,
                      qfi: u32) -> Result<Image> {
    let atlas_bytes = include_bytes!("../assets/atlas.png");
    let img = image::load_from_memory(atlas_bytes)?.to_rgba8();
    let (w, h) = (img.width(), img.height());
    let extent = vk::Extent3D { width: w, height: h, depth: 1 };

    let image = unsafe {
        device.create_image(&vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST), None)?
    };
    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let ty = find_memory_type(instance, pd, reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .or_else(|_| find_memory_type(instance, pd, reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE))?;
    let mem = unsafe {
        device.allocate_memory(&vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(ty), None)?
    };
    unsafe { device.bind_image_memory(image, mem, 0)?; }
    let view = create_image_view(device, image, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)?;

    // Stage-upload.
    let staging = create_buffer(instance, pd, device,
        (4 * w * h) as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
    staging.copy_host(img.as_flat_samples().as_slice());

    let pool = unsafe {
        device.create_command_pool(&vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(qfi), None)?
    };
    let cmd = unsafe {
        device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1))?[0]
    };
    unsafe {
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;

        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS,
            });
        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
        device.cmd_pipeline_barrier2(cmd, &dep);

        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(extent);
        device.cmd_copy_buffer_to_image(cmd, staging.buf, image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL, std::slice::from_ref(&region));

        let barrier2 = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS,
            });
        let dep2 = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier2));
        device.cmd_pipeline_barrier2(cmd, &dep2);

        device.end_command_buffer(cmd)?;
        let submits = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))];
        let queue = device.get_device_queue(qfi, 0);
        device.queue_submit(queue, &submits, vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
        device.free_command_buffers(pool, std::slice::from_ref(&cmd));
        device.destroy_command_pool(pool, None);
        if !staging.mapped.is_null() { device.unmap_memory(staging.mem); }
        device.destroy_buffer(staging.buf, None);
        device.free_memory(staging.mem, None);
    }

    Ok(Image { image, mem, view, _format: vk::Format::R8G8B8A8_UNORM, _extent: extent })
}

fn create_sampler(device: &Device, instance: &Instance, pd: vk::PhysicalDevice)
    -> Result<vk::Sampler>
{
    let props = unsafe { instance.get_physical_device_properties(pd) };
    let max_aniso = if props.limits.max_sampler_anisotropy > 0.0 { 8.0 } else { 1.0 };
    let create_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .anisotropy_enable(max_aniso > 1.0)
        .max_anisotropy(max_aniso)
        .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
        .unnormalized_coordinates(false)
        .compare_enable(false)
        .compare_op(vk::CompareOp::ALWAYS);
    unsafe { device.create_sampler(&create_info, None) }.context("create_sampler")
}

#[allow(clippy::too_many_arguments)]
fn create_descriptors(
    device: &Device,
    voxel_arena: &Buffer, chunk_table: &Buffer, vertex_ssbo: &Buffer,
    indirect_buf: &Buffer, atlas_image: &Image, block_table_ssbo: &Buffer,
    sampler: &vk::Sampler, frame_ubo: &Buffer, ubo_aligned_size: u64,
    chunk_jobs_buf: &Buffer, raycast_result_buf: &Buffer, edit_cmd_buf: &Buffer,
    sky_arena: &Buffer,
) -> Result<(vk::DescriptorSetLayout, vk::DescriptorSetLayout,
             vk::DescriptorPool, vk::DescriptorSet,
             [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT])> {
    use vk::DescriptorType as DT;
    use vk::ShaderStageFlags as SF;

    let set0_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE | SF::VERTEX | SF::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE | SF::VERTEX | SF::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE | SF::VERTEX | SF::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4).descriptor_type(DT::COMBINED_IMAGE_SAMPLER).descriptor_count(1)
            .stage_flags(SF::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(5).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE | SF::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(6).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE | SF::VERTEX | SF::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(7).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE | SF::VERTEX | SF::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(8).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(9).descriptor_type(DT::STORAGE_BUFFER).descriptor_count(1)
            .stage_flags(SF::COMPUTE),
    ];
    let set0_layout = unsafe {
        device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&set0_bindings), None)
    }?;

    let set1_bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0).descriptor_type(DT::UNIFORM_BUFFER_DYNAMIC).descriptor_count(1)
        .stage_flags(SF::VERTEX | SF::FRAGMENT | SF::COMPUTE)];
    let set1_layout = unsafe {
        device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&set1_bindings), None)
    }?;

    let pool_sizes = [
        vk::DescriptorPoolSize::default().ty(DT::STORAGE_BUFFER).descriptor_count(72),
        vk::DescriptorPoolSize::default().ty(DT::COMBINED_IMAGE_SAMPLER).descriptor_count(4),
        vk::DescriptorPoolSize::default().ty(DT::UNIFORM_BUFFER_DYNAMIC).descriptor_count(4),
    ];
    let descriptor_pool = unsafe {
        device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default()
            .max_sets(8)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET), None)
    }?;

    let set0 = unsafe {
        let layouts = [set0_layout];
        let a = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts))?;
        a[0]
    };
    let frame_ubo_set = unsafe {
        let layouts = [set1_layout; MAX_FRAMES_IN_FLIGHT];
        let s = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts))?;
        [s[0], s[1]]
    };

    let bi = |buf: &Buffer| vk::DescriptorBufferInfo::default()
        .buffer(buf.buf).offset(0).range(buf.size);
    let voxel_info    = bi(voxel_arena);
    let chunk_info    = bi(chunk_table);
    let vertex_info   = bi(vertex_ssbo);
    let indirect_info = bi(indirect_buf);
    let block_info    = bi(block_table_ssbo);
    let jobs_info     = bi(chunk_jobs_buf);
    let raycast_info  = bi(raycast_result_buf);
    let edit_info     = bi(edit_cmd_buf);
    let sky_arena_info = bi(sky_arena);
    let atlas_info = vk::DescriptorImageInfo::default()
        .sampler(*sampler)
        .image_view(atlas_image.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let set0_writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(0).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&voxel_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(1).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&chunk_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(2).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&vertex_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(3).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&indirect_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(4).dst_array_element(0)
            .descriptor_type(DT::COMBINED_IMAGE_SAMPLER).image_info(std::slice::from_ref(&atlas_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(5).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&block_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(6).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&jobs_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(7).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&raycast_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(8).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&edit_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0).dst_binding(9).dst_array_element(0)
            .descriptor_type(DT::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&sky_arena_info)),
    ];
    unsafe { device.update_descriptor_sets(&set0_writes, &[]); }

    let mut set1_writes = Vec::new();
    let mut set1_buf_infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
    for _ in 0..MAX_FRAMES_IN_FLIGHT {
        // Dynamic UBO: offset is supplied at bind time, not in the descriptor.
        // Setting offset here too would double-offset and cause device-lost.
        set1_buf_infos.push(vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo.buf)
            .offset(0)
            .range(ubo_aligned_size));
    }
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let bi: &[vk::DescriptorBufferInfo] = std::slice::from_ref(&set1_buf_infos[i]);
        set1_writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(frame_ubo_set[i]).dst_binding(0).dst_array_element(0)
                .descriptor_type(DT::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(bi));
    }
    unsafe { device.update_descriptor_sets(&set1_writes, &[]); }

    Ok((set0_layout, set1_layout, descriptor_pool, set0, frame_ubo_set))
}

fn create_graphics_pipeline(device: &Device, pipeline_layout: vk::PipelineLayout,
    vert_spv: &[u8], frag_spv: &[u8], color_format: Format) -> Result<vk::Pipeline>
{
    let vert_module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default()
        .code(&bytemuck_cast_u32_slice(vert_spv)), None) }?;
    let frag_module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default()
        .code(&bytemuck_cast_u32_slice(frag_spv)), None) }?;
    let main_name = CString::new("main").unwrap();
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(&main_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_module)
            .name(&main_name),
    ];

    let vert_binding = vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<ChunkVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX);
    let vert_bindings = [vert_binding];
    let vert_attrs: [vk::VertexInputAttributeDescription; 0] = [];
    let vert_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vert_bindings)
        .vertex_attribute_descriptions(&vert_attrs);

    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let vps = [vk::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }];
    let scs = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D::default() }];
    let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&vps).scissors(&scs);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)  // mesher already culls interior faces
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(false)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1)
        .sample_shading_enable(false);
    let color_blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::R | vk::ColorComponentFlags::G
            | vk::ColorComponentFlags::B | vk::ColorComponentFlags::A)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&color_blend_att);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS)
        .depth_bounds_test_enable(false)
        .stencil_test_enable(false);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let mut dyn_render = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(std::slice::from_ref(&color_format))
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vert_input)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dyn_state)
        .layout(pipeline_layout)
        .push_next(&mut dyn_render);

    let result = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(),
        std::slice::from_ref(&create_info), None) };
    let pipeline = match result {
        Ok(pipelines) => pipelines[0],
        Err((_p, err)) => return Err(err.into()),
    };
    unsafe {
        device.destroy_shader_module(vert_module, None);
        device.destroy_shader_module(frag_module, None);
    }
    Ok(pipeline)
}

fn create_compute_pipeline(device: &Device, pipeline_layout: vk::PipelineLayout,
    spv: &[u8]) -> Result<vk::Pipeline>
{
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default()
        .code(&bytemuck_cast_u32_slice(spv)), None) }?;
    let main_name = CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&main_name);
    let create_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout);
    let result = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(),
        std::slice::from_ref(&create_info), None) };
    let pipeline = match result {
        Ok(pipelines) => pipelines[0],
        Err((_p, err)) => return Err(err.into()),
    };
    unsafe { device.destroy_shader_module(module, None); }
    Ok(pipeline)
}

fn bytemuck_cast_u32_slice(bytes: &[u8]) -> Vec<u32> {
    // include_bytes! data may not be 4-byte aligned, so we copy into an aligned Vec<u32>.
    // SPIR-V file size is always a multiple of 4 bytes.
    assert!(bytes.len() % 4 == 0, "SPIR-V file size not multiple of 4");
    let n = bytes.len() / 4;
    let mut v: Vec<u32> = Vec::with_capacity(n);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr() as *mut u8, bytes.len());
        v.set_len(n);
    }
    v
}
