//! Chunk streaming manager. Lives on the CPU and:
//!   - Allocates / evicts chunk slots around the player on all 3 axes (cy unbounded).
//!   - Maintains a HashMap<coord, handle> for fast lookup.
//!   - Patches `chunks[idx].neighbors[6]` whenever a chunk is allocated or evicted, so
//!     the mesher can correctly border-cull against adjacent chunk voxel data.
//!   - Builds per-frame job lists (gen_jobs / mesh_jobs / active_list) which the GPU
//!     reads via the chunkJobs SSBO.
//!
//! The CPU never reads voxel data; it only touches the small ChunkInfo metadata table.

use std::collections::HashMap;
use glam::{IVec3, UVec3};

use crate::world::*;

// Chunk loading uses a CYLINDER, not a sphere. Vertical chunks above/below
// the player are mostly wasted (sky = air, deep = unexposed internal stone),
// so we keep the vertical slab thin while pushing the horizontal disk far.
// Minecraft does the same: "simulation distance" horizontal, 4 chunks slab
// vertical by default.
//
//   RENDER_RADIUS_HORIZ = 24 chunks  -> 384 blocks horizontal view
//   RENDER_RADIUS_VERT  = 4  chunks  -> 64 blocks vertical (above & below)
//   EVICT_RADIUS_HORIZ  = 26 chunks
//   EVICT_RADIUS_VERT   = 6  chunks
//
// Total active chunks ~ 15544 (disk r=24 + slab 9 layers), fits
// MAX_ACTIVE_CHUNKS=16384 comfortably.
pub const RENDER_RADIUS_HORIZ: i32 = 24;
pub const RENDER_RADIUS_VERT:  i32 = 4;
pub const EVICT_RADIUS_HORIZ:  i32 = RENDER_RADIUS_HORIZ + 2;
pub const EVICT_RADIUS_VERT:   i32 = RENDER_RADIUS_VERT + 2;

pub const NEIGHBOR_OFFSETS: [IVec3; 6] = [
    IVec3::new( 1, 0, 0),  // +X, face=0
    IVec3::new(-1, 0, 0),  // -X, face=1
    IVec3::new( 0, 1, 0),  // +Y, face=2
    IVec3::new( 0,-1, 0),  // -Y, face=3
    IVec3::new( 0, 0, 1),  // +Z, face=4
    IVec3::new( 0, 0,-1),  // -Z, face=5
];

/// Mirrors face index → opposite face index (for two-way neighbor linking).
pub fn opposite_face(f: usize) -> usize {
    f ^ 1  // 0<->1, 2<->3, 4<->5
}

pub struct ChunkManager {
    /// Active chunks keyed by world chunk coord (cx, cy, cz).
    pub coord_to_handle: HashMap<IVec3, u32>,
    /// LIFO free-list of available arena slots.
    pub free_slots: Vec<u32>,
    /// Per-frame job lists written into chunkJobs SSBO.
    pub gen_jobs: Vec<u32>,
    pub mesh_jobs: Vec<u32>,
    pub active_list: Vec<u32>,  // every active chunk handle
    pub last_player_chunk: IVec3,
}

impl ChunkManager {
    pub fn new() -> Self {
        // Free slot pool: start from the back; pop() yields the lowest indices first
        // when filled in growing radius (mildly cache-friendly).
        let free_slots: Vec<u32> = (0..MAX_ACTIVE_CHUNKS as u32).rev().collect();
        Self {
            coord_to_handle: HashMap::with_capacity(MAX_ACTIVE_CHUNKS),
            free_slots,
            gen_jobs: Vec::new(),
            mesh_jobs: Vec::new(),
            active_list: Vec::with_capacity(MAX_ACTIVE_CHUNKS),
            last_player_chunk: IVec3::ZERO,
        }
    }

    /// Per-frame tick. Reads/writes the small on-host chunk_table mirror
    /// (host-visible SSBO) and prepares per-frame job lists.
    ///
    /// chunk_table_bytes is a mut slice into the host-mapped ChunkTable SSBO.
    /// We treat it as a `[ChunkInfo]` for ergonomic mutation.
    pub fn tick(&mut self, player_chunk: IVec3, chunk_table: &mut [ChunkInfo]) {
        self.gen_jobs.clear();
        self.mesh_jobs.clear();
        self.active_list.clear();
        self.last_player_chunk = player_chunk;

        // ---- Phase A: evict chunks outside the EVICT cylinder.
        // Horizontal distance = max(|dx|,|dz|); vertical distance = |dy|.
        // We use Chebyshev (square) horizontal for simplicity -- a true disk
        // would prune corner chunks but adds sqrt per check. Square is close
        // enough and lets the fog hide the (very small) corner pop.
        let to_evict: Vec<IVec3> = self.coord_to_handle.keys()
            .filter(|&&c| {
                let off = c - player_chunk;
                off.x.abs().max(off.z.abs()) > EVICT_RADIUS_HORIZ
                    || off.y.abs() > EVICT_RADIUS_VERT
            })
            .copied()
            .collect();
        for c in to_evict {
            if let Some(h) = self.coord_to_handle.remove(&c) {
                // Detach this chunk from its neighbors.
                for (face, &off) in NEIGHBOR_OFFSETS.iter().enumerate() {
                    let n_coord = c + off;
                    if let Some(&n_h) = self.coord_to_handle.get(&n_coord) {
                        chunk_table[n_h as usize].neighbors[opposite_face(face)] = NEIGHBOR_NONE;
                    }
                }
                chunk_table[h as usize] = ChunkInfo::default();
                chunk_table[h as usize].state = CS_EMPTY;
                self.free_slots.push(h);
            }
        }

        // ---- Phase B: allocate chunks within RENDER cylinder (disk in x,z,
        // slab in y). Same Chebyshev horizontal as eviction for symmetry.
        let mut new_chunks: Vec<u32> = Vec::new();
        for x in -RENDER_RADIUS_HORIZ..=RENDER_RADIUS_HORIZ {
            for z in -RENDER_RADIUS_HORIZ..=RENDER_RADIUS_HORIZ {
                if x.abs() > RENDER_RADIUS_HORIZ || z.abs() > RENDER_RADIUS_HORIZ { continue; }
                let off = IVec3::new(x, 0, z);
                let c = player_chunk + off;
                if self.coord_to_handle.contains_key(&c) { continue; }
                if self.free_slots.is_empty() { break; }

                // Allocate the full vertical column at this (x,z) in one pass.
                for y in -RENDER_RADIUS_VERT..=RENDER_RADIUS_VERT {
                    let c = IVec3::new(c.x, player_chunk.y + y, c.z);
                    if self.coord_to_handle.contains_key(&c) { continue; }
                    if self.free_slots.is_empty() { break; }

                    let h = self.free_slots.pop().unwrap();
                    self.coord_to_handle.insert(c, h);
                    let info = &mut chunk_table[h as usize];
                    *info = ChunkInfo::new(h, c);
                    info.state = CS_GENERATING;
                    info.vertex_offset = h * MAX_VERTS_PER_CHUNK as u32;
                    info.vertex_count = 0;
                    new_chunks.push(h);
                }
            }
        }

        // ---- Phase C: link neighbor handles for newly-allocated chunks
        // (also mends neighbor links that were severed by an earlier eviction).
        for &h in &new_chunks {
            let coord = chunk_table[h as usize].coord_ivec3();
            let mut neighbors = [NEIGHBOR_NONE; 6];
            for (face, &off) in NEIGHBOR_OFFSETS.iter().enumerate() {
                let n_coord = coord + off;
                if let Some(&n_h) = self.coord_to_handle.get(&n_coord) {
                    neighbors[face] = n_h;
                    chunk_table[n_h as usize].neighbors[opposite_face(face)] = h;
                }
            }
            chunk_table[h as usize].neighbors = neighbors;
        }

        // ---- Phase D: scan active set; queue mesh jobs for chunks that are
        // GENERATED (just generated this frame or last) and have all 6 neighbors
        // either GENERATED or MESHED (or unloaded = NEIGHBOR_NONE treated as ready).
        // DIRTY chunks (edited, already meshed once) are queued unconditionally:
        // their neighbor voxels are already present (the chunk was meshed before, so
        // its neighbors were at least GENERATED), and waiting for all neighbors to
        // re-mesh would deadlock (edit.comp flags the chunk AND its 6 neighbors as
        // DIRTY, and they'd all wait on each other forever).
        for (_, &h) in self.coord_to_handle.iter() {
            let info = chunk_table[h as usize];
            if info.state == CS_GENERATED || info.state == CS_DIRTY {
                let ready = if info.state == CS_DIRTY {
                    true  // already meshed; neighbor data is present
                } else {
                    info.neighbors.iter().all(|&n| {
                        if n == NEIGHBOR_NONE { return true; }
                        let ns = chunk_table[n as usize].state;
                        ns == CS_GENERATED || ns == CS_MESHED
                    })
                };
                if ready {
                    chunk_table[h as usize].state = CS_MESHING;
                    chunk_table[h as usize].vertex_count = 0;
                    self.mesh_jobs.push(h);
                }
            }
        }

        // ---- Phase E: build active_list (every loaded chunk handle, in hash-map order).
        self.gen_jobs.extend_from_slice(&new_chunks);
        self.active_list = self.coord_to_handle.values().copied().collect();
    }

    pub fn player_chunk(player_pos: glam::Vec3) -> IVec3 {
        let p = player_pos / CHUNK_DIM as f32;
        IVec3::new(p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32)
    }

    /// A small debug summary used by the on-screen debug overlay (when enabled).
    pub fn debug_stats(&self) -> String {
        format!("active={}  gen_jobs={}  mesh_jobs={}  free_slots={}",
            self.coord_to_handle.len(),
            self.gen_jobs.len(),
            self.mesh_jobs.len(),
            self.free_slots.len())
    }
}

// Silence unused warning for UVec3 import (kept for future use).
#[allow(dead_code)]
fn _unused(_v: UVec3) {}
