//! Engine-side mirrors of GPU chunk types. Sizes must match the structures
//! declared in shaders/common.glsl exactly.
#![allow(dead_code)]

use bytemuck::{Pod, Zeroable};
use glam::IVec3;

pub const CHUNK_DIM: usize = 16;
pub const CHUNK_VOL: usize = CHUNK_DIM * CHUNK_DIM * CHUNK_DIM; // 4096
pub const MAX_CHUNKS: usize = 8192;
// Bumped to 16384 so RENDER_RADIUS_HORIZ=24 cylinder (~15544 chunks) fits.
// Player visible distance ~384 blocks horizontal, 64 vertical.
pub const MAX_ACTIVE_CHUNKS: usize = 16384;
// 6144 quads per chunk (24k verts) is generous for any natural terrain chunk;
// pathological fully-exposed chunks (checkerboards) will early-out gracefully.
// Total vertex SSBO = 16384 * 24576 * 20B ~= 8 GB (worst case; realistic usage
// ~1-2 GB since most chunks use far fewer than the per-chunk cap).
pub const MAX_VERTS_PER_CHUNK: usize = 24576;
pub const MAX_VERTS: usize = MAX_ACTIVE_CHUNKS * MAX_VERTS_PER_CHUNK;  // ~400M verts

// Chunk state machine on GPU
pub const CS_EMPTY: u32           = 0;
pub const CS_GENERATING: u32     = 1;
pub const CS_GENERATED: u32      = 2;
pub const CS_MESHING: u32        = 3;
pub const CS_MESHED: u32          = 4;
pub const CS_DIRTY: u32          = 5;
pub const CS_PENDING_NEIGHBOR: u32 = 6;

pub const NEIGHBOR_NONE: u32 = u32::MAX;

/// Mirrors `struct ChunkInfo` in shaders/common.glsl.
/// 56 bytes (with 8-byte alignment, padded to 64).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
pub struct ChunkInfo {
    pub state: u32,
    pub slot: u32,
    pub coord: [i32; 3],
    pub age: u32,
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub draw_layer: u32,
    pub neighbors: [u32; 6],
    pub pad: u32,
}

impl ChunkInfo {
    pub fn new(slot: u32, coord: IVec3) -> Self {
        Self {
            state: CS_EMPTY, slot, coord: [coord.x, coord.y, coord.z],
            age: 0, vertex_offset: 0, vertex_count: 0, draw_layer: 0,
            neighbors: [NEIGHBOR_NONE; 6], pad: 0,
        }
    }

    pub fn coord_ivec3(&self) -> IVec3 {
        IVec3::new(self.coord[0], self.coord[1], self.coord[2])
    }
}

/// Mirrors `struct ChunkVertex` in shaders/common.glsl. 20 bytes (but aligned to 4,
/// so ash will read as 5×u32 = 20 bytes, which is fine for scalar layout).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
pub struct ChunkVertex {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub packed_uv_face: u32,
    pub light: u32,
}

pub const VERTEX_SIZE: u64 = std::mem::size_of::<ChunkVertex>() as u64;

/// Mirrors `struct DrawCmd` (vkCmdDrawIndirectCommand).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
pub struct DrawCmd {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// Frame uniform buffer (set 1, binding 0). Matches `FrameUbo` in common.glsl.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
pub struct FrameUbo {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],          // xyz + gameTime
    pub sun_dir: [f32; 4],          // xyz + sunIntensity
    pub fog_color_pat: [f32; 4],    // xyz + frameIndex
    pub near_far: [f32; 2],
    pub viewport: [f32; 2],
    pub frame_counter: u32,
    pub player_chunk: [u32; 3],
}

pub const FRAME_UBO_SIZE: u64 = std::mem::size_of::<FrameUbo>() as u64;

/// Mirrors `struct BlockInfoSsbo` (used by mesher + frag shader).
/// 32 bytes per entry (scalar layout). Matches GLSL declaration in mesh.comp / frag.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable, Default, Debug)]
pub struct BlockInfoSsbo {
    pub top: u32,
    pub bottom: u32,
    pub side: u32,
    pub flags: u32,
    pub emissive: u32,
    pub tint_top: u32,
    pub tint_side: u32,
    pub tint_bottom: u32,
}

/// Push-constant block for gen/mesh/finalize compute passes (single layout).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
pub struct ComputePushConstant {
    pub job_count: u32,
    pub job_offset: u32,    // index into chunkJobs.chunkHandles[]
}

/// Mirrors `struct RaycastResult` in shaders/common.glsl. 32 bytes.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
pub struct RaycastResult {
    pub did_hit: u32,
    pub chunk_idx: u32,
    pub voxel_x: u32,
    pub voxel_y: u32,
    pub voxel_z: u32,
    pub normal: u32,
    pub block_id: u32,
    pub pad: u32,
}

pub const RAYCAST_RESULT_SIZE: u64 = std::mem::size_of::<RaycastResult>() as u64;

/// Mirrors `struct EditCmd` in shaders/common.glsl. 32 bytes.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
pub struct EditCmd {
    pub apply_flag: u32,
    pub chunk_idx: u32,
    pub voxel_x: u32,
    pub voxel_y: u32,
    pub voxel_z: u32,
    pub new_block_id: u32,
    pub block_id_for_adj: u32,
    pub pad: u32,
}

pub const EDIT_CMD_SIZE: u64 = std::mem::size_of::<EditCmd>() as u64;
