// src/chunk_manager.ts
// CPU-side chunk streaming: HashMap lookup (cx,cy,cz) -> handle, LRU free-list
// slot pool, two-way neighbor linking, per-frame job-list builder.
// Ported from /mnt/c/stuff/mcgpu/src/chunk_manager.rs.
//
// ponytail: this is the only CPU-side stateful manager. It owns the chunk
// arena (Uint32Array over ChunkInfo mirror) + a JS Map<string, number> for
// coord->handle. No GPU buffers here; gpu.ts owns those and reads from this.
//
// CC: IColumn borrow — per-(cx,cz) Column tracker holds vertical cube stack +
// IHeightMap (used for surface-Y lookup + neighbor walk).

import * as W from './world';
import * as Col from './column';

export interface ChunkCoord {
    x: number; y: number; z: number;
}

export interface AllocatedChunk {
    handle: number;
    slot: number;
    detailLevel: number;
}

export class ChunkManager {
    // Chunk info arena: MAX_CHUNKS slots, each CHUNK_INFO_U32 u32s.
    // Ponytail: heap-allocated once, indexed by handle (which is the arena slot index).
    chunks: Uint32Array;
    // coord -> handle (index into chunks)
    coordToHandle: Map<string, number> = new Map();
    // CC: per-(cx,cz) column tracker
    columns: Map<string, Col.Column> = new Map();
    // LRU free-list: stack of free handle indices.
    freeHandles: number[] = [];

    constructor() {
        this.chunks = new Uint32Array(W.MAX_CHUNKS * W.CHUNK_INFO_U32);
        // Initialize all neighbors to NEIGHBOR_NONE and slots to index.
        for (let i = 0; i < W.MAX_CHUNKS; i++) {
            const base = i * W.CHUNK_INFO_U32;
            this.chunks[base + W.CI_OFFSET.slot] = i;
            this.chunks[base + W.CI_OFFSET.state] = W.CS_EMPTY;
            this.chunks[base + W.CI_OFFSET.neighbors_posX] = W.NEIGHBOR_NONE;
            this.chunks[base + W.CI_OFFSET.neighbors_negX] = W.NEIGHBOR_NONE;
            this.chunks[base + W.CI_OFFSET.neighbors_posY] = W.NEIGHBOR_NONE;
            this.chunks[base + W.CI_OFFSET.neighbors_negY] = W.NEIGHBOR_NONE;
            this.chunks[base + W.CI_OFFSET.neighbors_posZ] = W.NEIGHBOR_NONE;
            this.chunks[base + W.CI_OFFSET.neighbors_negZ] = W.NEIGHBOR_NONE;
            this.freeHandles.push(W.MAX_CHUNKS - 1 - i);  // LIFO: lowest handles first.
        }
    }

    // Get or create Column for (cx, cz).
    column(cx: number, cz: number): Col.Column {
        const key = Col.columnKey(cx, cz);
        let col = this.columns.get(key);
        if (!col) {
            col = Col.makeColumn(cx, cz);
            this.columns.set(key, col);
        }
        return col;
    }

    // bug_hunt_57: key must include detailLevel so LOD0 chunk at coord (5,0,0)
    // and LOD1 chunk at same coord (covering different world space: 16 vs 32
    // blocks per axis) coexist in the map. Without this, LOD1 allocate silently
    // returned the LOD0 handle for colliding coords, skipping LOD1 allocation
    // in a 17×7×17 ring around the player (empty gap between LOD0 and LOD1).
    private coordKey(c: ChunkCoord, detailLevel: number): string {
        return `${detailLevel}:${c.x},${c.y},${c.z}`;
    }

    // Allocate a chunk at world chunk coord (cx, cy, cz) with the given detailLevel.
    // Returns the handle, or null if arena full.
    allocate(c: ChunkCoord, detailLevel: number, biomeId: number = 0): number | null {
        const key = this.coordKey(c, detailLevel);
        const existing = this.coordToHandle.get(key);
        if (existing !== undefined) return existing;

        const handle = this.freeHandles.pop();
        if (handle === undefined) return null;  // arena full

        const base = handle * W.CHUNK_INFO_U32;
        this.chunks[base + W.CI_OFFSET.state] = W.CS_GENERATING;
        this.chunks[base + W.CI_OFFSET.slot] = handle;
        this.chunks[base + W.CI_OFFSET.coordX] = c.x;
        this.chunks[base + W.CI_OFFSET.coordY] = c.y;
        this.chunks[base + W.CI_OFFSET.coordZ] = c.z;
        this.chunks[base + W.CI_OFFSET.detailLevel] = detailLevel;
        this.chunks[base + W.CI_OFFSET.vertexOffset] = handle * W.MAX_VERTS_PER_CHUNK;
        this.chunks[base + W.CI_OFFSET.vertexCount] = 0;
        this.chunks[base + W.CI_OFFSET.drawLayer] = 0;
        this.chunks[base + W.CI_OFFSET.biomeId] = biomeId;
        // neighbors already NEIGHBOR_NONE from constructor; re-set after pop to be safe
        this.chunks[base + W.CI_OFFSET.neighbors_posX] = W.NEIGHBOR_NONE;
        this.chunks[base + W.CI_OFFSET.neighbors_negX] = W.NEIGHBOR_NONE;
        this.chunks[base + W.CI_OFFSET.neighbors_posY] = W.NEIGHBOR_NONE;
        this.chunks[base + W.CI_OFFSET.neighbors_negY] = W.NEIGHBOR_NONE;
        this.chunks[base + W.CI_OFFSET.neighbors_posZ] = W.NEIGHBOR_NONE;
        this.chunks[base + W.CI_OFFSET.neighbors_negZ] = W.NEIGHBOR_NONE;

        this.coordToHandle.set(key, handle);
        // CC: register in the column's vertical cube stack.
        const col = this.column(c.x, c.z);
        Col.columnAddCube(col, c.y, handle);

        // Link to existing neighbors (and back-link them to us).
        this.linkNeighbors(c, handle, detailLevel);

        return handle;
    }

    // Find the chunk handle for a world chunk coord + detailLevel. Returns null if not allocated.
    find(c: ChunkCoord, detailLevel: number = 0): number | null {
        const h = this.coordToHandle.get(this.coordKey(c, detailLevel));
        return h === undefined ? null : h;
    }

    // Two-way neighbor linking. Called after allocate.
    // bug_hunt_57: neighbors only link within the same detailLevel (separate
    // graphs per LOD; cross-LOD seams handled by the frag AO neighbor walk).
    private linkNeighbors(c: ChunkCoord, handle: number, detailLevel: number): void {
        const base = handle * W.CHUNK_INFO_U32;
        // [our_offset_to_set_on_us, their_offset_to_set_on_neighbor, neighbor_coord]
        // Direction axis (X=0,Y=1,Z=2) + sign (-1 or +1).
        interface LinkSpec { axis: number; sign: number; ourOff: number; theirOff: number; }
        const specs: LinkSpec[] = [
            { axis: 0, sign: +1, ourOff: W.CI_OFFSET.neighbors_posX, theirOff: W.CI_OFFSET.neighbors_negX },
            { axis: 0, sign: -1, ourOff: W.CI_OFFSET.neighbors_negX, theirOff: W.CI_OFFSET.neighbors_posX },
            { axis: 1, sign: +1, ourOff: W.CI_OFFSET.neighbors_posY, theirOff: W.CI_OFFSET.neighbors_negY },
            { axis: 1, sign: -1, ourOff: W.CI_OFFSET.neighbors_negY, theirOff: W.CI_OFFSET.neighbors_posY },
            { axis: 2, sign: +1, ourOff: W.CI_OFFSET.neighbors_posZ, theirOff: W.CI_OFFSET.neighbors_negZ },
            { axis: 2, sign: -1, ourOff: W.CI_OFFSET.neighbors_negZ, theirOff: W.CI_OFFSET.neighbors_posZ },
        ];
        for (const s of specs) {
            const nCoord: ChunkCoord = { x: c.x, y: c.y, z: c.z };
            if (s.axis === 0) nCoord.x = c.x + s.sign;
            else if (s.axis === 1) nCoord.y = c.y + s.sign;
            else nCoord.z = c.z + s.sign;

            const nh = this.coordToHandle.get(this.coordKey(nCoord, detailLevel));
            if (nh !== undefined) {
                this.chunks[base + s.ourOff] = nh;
                this.chunks[nh * W.CHUNK_INFO_U32 + s.theirOff] = handle;
            }
        }
    }

    // Free a chunk: remove from coord map, unlink from neighbors, return handle to pool.
    // bug_hunt_57: detailLevel in key — LOD0 and LOD1 at same coord free independently.
    free(c: ChunkCoord, detailLevel: number = 0): boolean {
        const handle = this.coordToHandle.get(this.coordKey(c, detailLevel));
        if (handle === undefined) return false;

        const base = handle * W.CHUNK_INFO_U32;
        // Unlink from neighbors: for each neighbor direction, clear back-pointer.
        const linkPairs: Array<[number, number]> = [
            [W.CI_OFFSET.neighbors_posX, W.CI_OFFSET.neighbors_negX],
            [W.CI_OFFSET.neighbors_negX, W.CI_OFFSET.neighbors_posX],
            [W.CI_OFFSET.neighbors_posY, W.CI_OFFSET.neighbors_negY],
            [W.CI_OFFSET.neighbors_negY, W.CI_OFFSET.neighbors_posY],
            [W.CI_OFFSET.neighbors_posZ, W.CI_OFFSET.neighbors_negZ],
            [W.CI_OFFSET.neighbors_negZ, W.CI_OFFSET.neighbors_posZ],
        ];
        for (const [ourOff, theirOff] of linkPairs) {
            const nh = this.chunks[base + ourOff];
            if (nh !== W.NEIGHBOR_NONE) {
                this.chunks[nh * W.CHUNK_INFO_U32 + theirOff] = W.NEIGHBOR_NONE;
                this.chunks[base + ourOff] = W.NEIGHBOR_NONE;
            }
        }

        // CC: remove from column's vertical cube stack.
        const col = this.columns.get(Col.columnKey(c.x, c.z));
        if (col) {
            col.cubeHandles.delete(c.y);
        }

        // Reset state + return handle to free-list.
        this.chunks[base + W.CI_OFFSET.state] = W.CS_EMPTY;
        this.coordToHandle.delete(this.coordKey(c, detailLevel));
        this.freeHandles.push(handle);
        return true;
    }

    // Mark a chunk dirty ( queued for re-mesh next frame).
    markDirty(handle: number): void {
        this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.state] = W.CS_DIRTY;
    }

    // Set chunk state. Used by gpu.ts to update state after a dispatch.
    // bug_hunt_65: when transition → CS_GENERATED, mark all 6 already-MESHED
    // same-LOD neighbors DIRTY so they remesh the shared edge. Without this,
    // a neighbor that meshed while this chunk was unallocated (or GENERATING)
    // has a stale boundary face: sampleVoxelOrNeighbor returned BLOCK_AIR
    // (mesh.wgsl:102-105) at mesh time, the neighbor emitted a face on the
    // shared edge. Now this chunk has actual voxels — neighbor's edge face
    // is wrong, but nothing would trigger a remesh → visible seam between
    // every adjacent pair of chunks at LOD1 boundaries (where chunks spend
    // frames in GENERATING before their neighbors mesh).
    // Idempotent: only the transition (prev != GENERATED → GENERATED) marks
    // neighbors. Re-calling on already-GENERATED chunk is a no-op.
    // Same-LOD only: cross-LOD neighbor links don't exist (linkNeighbors
    // filters by detailLevel), so this naturally scopes to within-LOD.
    setState(handle: number, state: number): void {
        const b = handle * W.CHUNK_INFO_U32;
        const prev = this.chunks[b + W.CI_OFFSET.state];
        this.chunks[b + W.CI_OFFSET.state] = state;
        if (prev !== W.CS_GENERATED && state === W.CS_GENERATED) {
            const neighborOffsets = [
                W.CI_OFFSET.neighbors_posX,
                W.CI_OFFSET.neighbors_negX,
                W.CI_OFFSET.neighbors_posY,
                W.CI_OFFSET.neighbors_negY,
                W.CI_OFFSET.neighbors_posZ,
                W.CI_OFFSET.neighbors_negZ,
            ];
            for (const off of neighborOffsets) {
                const n = this.chunks[b + off];
                if (n === W.NEIGHBOR_NONE) continue;
                const nb = n * W.CHUNK_INFO_U32;
                if (this.chunks[nb + W.CI_OFFSET.state] === W.CS_MESHED) {
                    this.chunks[nb + W.CI_OFFSET.state] = W.CS_DIRTY;
                }
            }
        }
    }

    // Typed field readers. The chunks array is Uint32Array-backed, but coord
    // fields are i32 on the WGSL side. We bit-cast via `| 0` to read back signed.
    // Tests assert on these typed readers, not on the raw chunks array, to make
    // this contract explicit (per AGENTS.md: don't weaken tests to make them pass).
    getState(handle: number): number {
        return this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.state];
    }
    getCoord(handle: number): [number, number, number] {
        const b = handle * W.CHUNK_INFO_U32;
        return [
            this.chunks[b + W.CI_OFFSET.coordX] | 0,
            this.chunks[b + W.CI_OFFSET.coordY] | 0,
            this.chunks[b + W.CI_OFFSET.coordZ] | 0,
        ];
    }
    getDetailLevel(handle: number): number {
        return this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.detailLevel];
    }
    getBiomeId(handle: number): number {
        return this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.biomeId];
    }
    getVertexCount(handle: number): number {
        return this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.vertexCount];
    }
    getNeighbor(handle: number, face: number): number {
        const b = handle * W.CHUNK_INFO_U32;
        switch (face) {
            case 0: return this.chunks[b + W.CI_OFFSET.neighbors_posX];
            case 1: return this.chunks[b + W.CI_OFFSET.neighbors_negX];
            case 2: return this.chunks[b + W.CI_OFFSET.neighbors_posY];
            case 3: return this.chunks[b + W.CI_OFFSET.neighbors_negY];
            case 4: return this.chunks[b + W.CI_OFFSET.neighbors_posZ];
            case 5: return this.chunks[b + W.CI_OFFSET.neighbors_negZ];
            default: throw new Error(`invalid face ${face}`);
        }
    }

    // Build the per-frame job list for a given state transition.
    // Returns the array of handles + a full MAX_ACTIVE_CHUNKS-length SSBO
    // buffer with 0xFFFFFFFF padding. Finalize/gen/mesh shaders check
    // `chunkIdx >= MAX_CHUNKS` to skip sentinel slots.
    // bug_hunt_43: was returning exactly-sized array → writeBuffer only
    // overwrote first N bytes → stale handles from prior frame lingered at
    // tail when job list shrank → finalize wrote draw cmds for recycled
    // handles → stale chunks rendered at old positions.
    buildJobList(fromState: number): { handles: number[]; ssbo: Uint32Array } {
        const handles: number[] = [];
        for (const [_, handle] of this.coordToHandle) {
            if (this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.state] === fromState) {
                handles.push(handle);
            }
        }
        const ssbo = new Uint32Array(W.MAX_ACTIVE_CHUNKS).fill(0xFFFFFFFF);
        ssbo.set(handles);
        return { handles, ssbo };
    }

    // bug_hunt_62: per-LOD capped job list. Returns at most `cap` handles in
    // `fromState` for chunks at `detailLevel`, padded to MAX_ACTIVE_CHUNKS.
    // Engine uses this to give LOD0 gen priority: LOD1 gen cap dropped to 0
    // while LOD0 has GENERATING backlog, so LOD0 finishes first.
    //
    // `cameraPos` (optional): when supplied, collect ALL matching candidates,
    // sort by Chebyshev distance to camera (max-axis |dx|,|dy|,|dz|), then
    // slice to cap. Chebyshev (not Euclidean) so the loading wavefront is a
    // CUBE shell expanding from the player — forward-edge and corner chunks
    // at the same Chebyshev ring finish in the same frame batch, so the
    // visible LOD1 boundary is square, not circular.
    // ponytail: Chebyshev via Math.max of abs deltas. O(n log n) over per-LOD
    // job pool (~8k LOD1 max), <0.5ms in profile. Without cameraPos: preserve
    // Map-insertion order for back-compat with existing callers/tests.
    // Still closes the LOD0/LOD1 seam: adjacent LOD1 ring (Cheb=4) finishes
    // before far ring (Cheb=15) — just cube-shell-ordered, not sphere.
    buildJobListCapped(
        fromState: number,
        detailLevel: number,
        cap: number,
        cameraPos?: [number, number, number],
    ): { handles: number[]; ssbo: Uint32Array } {
        const handles: number[] = [];
        if (cap <= 0) {
            return { handles, ssbo: new Uint32Array(W.MAX_ACTIVE_CHUNKS).fill(0xFFFFFFFF) };
        }
        const wantSort = cameraPos !== undefined;
        const entries: Array<{ h: number; d2: number }> = [];
        const scale = W.worldScale(detailLevel);
        const dimWorld = W.CHUNK_DIM * scale;
        for (const [_, handle] of this.coordToHandle) {
            const b = handle * W.CHUNK_INFO_U32;
            if (this.chunks[b + W.CI_OFFSET.state] !== fromState) continue;
            if (this.chunks[b + W.CI_OFFSET.detailLevel] !== detailLevel) continue;
            if (wantSort) {
                const cx = this.chunks[b + W.CI_OFFSET.coordX] | 0;
                const cy = this.chunks[b + W.CI_OFFSET.coordY] | 0;
                const cz = this.chunks[b + W.CI_OFFSET.coordZ] | 0;
                const wcx = cx * dimWorld + dimWorld / 2;
                const wcy = cy * dimWorld + dimWorld / 2;
                const wcz = cz * dimWorld + dimWorld / 2;
                // Chebyshev distance = max(|dx|, |dy|, |dz|) in world-block units.
                const dx = Math.abs(wcx - cameraPos[0]);
                const dy = Math.abs(wcy - cameraPos[1]);
                const dz = Math.abs(wcz - cameraPos[2]);
                entries.push({ h: handle, d2: Math.max(dx, Math.max(dy, dz)) });
            } else {
                // back-compat path: insertion order, break at cap (old behavior).
                if (handles.length >= cap) break;
                handles.push(handle);
            }
        }
        if (wantSort) {
            entries.sort((a, b) => a.d2 - b.d2);
            const n = Math.min(cap, entries.length);
            for (let i = 0; i < n; i++) handles.push(entries[i].h);
        }
        const ssbo = new Uint32Array(W.MAX_ACTIVE_CHUNKS).fill(0xFFFFFFFF);
        ssbo.set(handles);
        return { handles, ssbo };
    }

    // Build the active-chunk list for the finalize pass.
    // Returns handles of chunks in (MESHED || DIRTY || MESHING) state.
    buildActiveList(): { handles: number[]; ssbo: Uint32Array } {
        const handles: number[] = [];
        for (const [_, handle] of this.coordToHandle) {
            const s = this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.state];
            if (s === W.CS_MESHED || s === W.CS_DIRTY || s === W.CS_MESHING) {
                handles.push(handle);
            }
        }
        const ssbo = new Uint32Array(W.MAX_ACTIVE_CHUNKS).fill(0xFFFFFFFF);
        ssbo.set(handles);
        return { handles, ssbo };
    }

    // bug_hunt_67: build LOD0 cube meshed-state map for frag-stage LOD1 discard.
    // Indexed by (cy+rY)*(2r+1)*(2r+1) + (cx+r)*(2r+1) + (cz+r) relative to
    // LOD0 anchor (lastPlayerChunk). Entry: 1 if state is MESHED/DIRTY/MESHING,
    // else 0. Called from renderFrame; size 2023 u32 = ~8KB write/frame (trivial).
    buildLod0CubeMeshed(anchor: [number, number, number]): Uint32Array {
        const out = new Uint32Array(W.LOD0_CUBE_SLOTS).fill(0);
        const dxDim = 2 * W.RENDER_RADIUS + 1;
        const dzDim = 2 * W.RENDER_RADIUS + 1;
        for (const [_, handle] of this.coordToHandle) {
            const b = handle * W.CHUNK_INFO_U32;
            if (this.chunks[b + W.CI_OFFSET.detailLevel] !== 0) continue;
            const s = this.chunks[b + W.CI_OFFSET.state];
            if (s !== W.CS_MESHED && s !== W.CS_DIRTY && s !== W.CS_MESHING) continue;
            const cx = this.chunks[b + W.CI_OFFSET.coordX] | 0;
            const cy = this.chunks[b + W.CI_OFFSET.coordY] | 0;
            const cz = this.chunks[b + W.CI_OFFSET.coordZ] | 0;
            const dx = cx - anchor[0];
            const dy = cy - anchor[1];
            const dz = cz - anchor[2];
            if (dx < -W.RENDER_RADIUS || dx > W.RENDER_RADIUS) continue;
            if (dy < -W.RENDER_RADIUS_Y || dy > W.RENDER_RADIUS_Y) continue;
            if (dz < -W.RENDER_RADIUS || dz > W.RENDER_RADIUS) continue;
            const ix = (dx + W.RENDER_RADIUS);
            const iy = (dy + W.RENDER_RADIUS_Y);
            const iz = (dz + W.RENDER_RADIUS);
            out[iy * dxDim * dzDim + ix * dzDim + iz] = 1;
        }
        return out;
    }

    // Front-to-back render order: closest active chunk to camera first,
    // LOD0 before LOD1 at equal distance (closes visible LOD0/LOD1 seam).
    // ponytail: squared-distance sort via Array.sort, no GPU readback. O(n log n),
    // ~10k chunks/frame ceiling — measured <0.5ms in profile. Upgrade path:
    // bitonic sort on GPU if CPU sort shows in flame graph.
    // Single-LOD render rule: a LOD1 chunk is skipped only if ALL 8 of its
    // overlapping LOD0 coords (2x2x2 AABB) are MESHED/DIRTY/MESHING — meaning
    // LOD0 fully covers the LOD1 volume. Coords outside LOD0 cube (never
    // allocated) count as not-meshed → LOD1 must render to fill them,
    // preventing the Y-axis LOD0/LOD1 boundary gap (see bug_hunt_64 below).
    // Trade-off: brief flicker when one of 8 LOD0 is mid-remesh (LOD1 + LOD0
    // render simultaneously for ~1 frame). Acceptable vs permanent boundary
    // gap.
    buildActiveListSorted(cameraPos: [number, number, number]): { handles: number[]; ssbo: Uint32Array } {
        const handleEntries: Array<{ h: number; d2: number; dl: number; cx: number; cy: number; cz: number }> = [];
        // Collect MESHED LOD0 chunk coords. Key format mirrors coordKey but
        // without detailLevel prefix (always 0 here).
        const meshedLOD0: Set<string> = new Set();
        for (const [_, handle] of this.coordToHandle) {
            const b = handle * W.CHUNK_INFO_U32;
            const s = this.chunks[b + W.CI_OFFSET.state];
            const dl = this.chunks[b + W.CI_OFFSET.detailLevel];
            if (dl !== 0) continue;
            if (s !== W.CS_MESHED && s !== W.CS_DIRTY && s !== W.CS_MESHING) continue;
            const cx = this.chunks[b + W.CI_OFFSET.coordX] | 0;
            const cy = this.chunks[b + W.CI_OFFSET.coordY] | 0;
            const cz = this.chunks[b + W.CI_OFFSET.coordZ] | 0;
            meshedLOD0.add(`${cx},${cy},${cz}`);
        }

        for (const [_, handle] of this.coordToHandle) {
            const b = handle * W.CHUNK_INFO_U32;
            const s = this.chunks[b + W.CI_OFFSET.state];
            if (s !== W.CS_MESHED && s !== W.CS_DIRTY && s !== W.CS_MESHING) continue;
            const dl = this.chunks[b + W.CI_OFFSET.detailLevel];
            const scale = W.worldScale(dl);
            const dimWorld = W.CHUNK_DIM * scale;
            const cx = this.chunks[b + W.CI_OFFSET.coordX] | 0;
            const cy = this.chunks[b + W.CI_OFFSET.coordY] | 0;
            const cz = this.chunks[b + W.CI_OFFSET.coordZ] | 0;
            // Single-LOD rule: skip LOD1 chunk ONLY when ALL 8 of its
            // overlapping LOD0 coords are MESHED — meaning LOD0 fully covers
            // the LOD1 volume. If any of the 8 is unallocated (out-of-cube
            // boundary) or still meshing, LOD1 must render to fill that gap.
            // LOD1 covers 32 world blocks per axis = 2 LOD0 chunks per axis
            // (cx*2 .. cx*2+1). Works for negatives: cx=-1 → world [-32,0)
            // → LOD0 cx*2=-2, cx*2+1=-1. ✓
            // bug_hunt_64: prior "ANY meshed → skip" rule suppressed the
            // entire LOD1 chunk when even ONE of 8 overlapped a MESHED LOD0.
            // On Y axis when pcy is ODD (LOD1 grid cell mis-aligned with two
            // LOD0 chunks), the LOD1 boundary chunk at dy=+2 (world Y=[64,96))
            // overlaps exactly ONE LOD0 chunk (cy=4, world [64,80)). Meshing
            // that LOD0 chunk suppressed the whole LOD1 chunk → world [80,96)
            // gap above LOD0 cube. "ALL meshed" rule keeps LOD1 rendering
            // until every overlapping LOD0 coord is fully meshed (or would
            // be allocated+meshed if it existed in the LOD0 cube).
            // Trade-off: brief flicker during LOD0 partial-mesh transitions
            // (LOD1 + LOD0 visible simultaneously for ~1 frame while one of
            // the 8 is GENERATED→MESHED). Acceptable for gap-free render.
            if (dl === 1) {
                let allCovered = true;
                for (let dx = cx * 2; allCovered && dx <= cx * 2 + 1; dx++) {
                    for (let dy = cy * 2; allCovered && dy <= cy * 2 + 1; dy++) {
                        for (let dz = cz * 2; allCovered && dz <= cz * 2 + 1; dz++) {
                            if (!meshedLOD0.has(`${dx},${dy},${dz}`)) allCovered = false;
                        }
                    }
                }
                if (allCovered) continue;
            }
            const wcx = cx * dimWorld + dimWorld / 2;
            const wcy = cy * dimWorld + dimWorld / 2;
            const wcz = cz * dimWorld + dimWorld / 2;
            // Chebyshev distance (cube-shell sort) for consistency with gen/mesh
            // job sort and future LOD2+. Match across all LOD distance math so
            // no Euclidean-Chebyshev mismatch surfaces when adding LOD2.
            const dx = Math.abs(wcx - cameraPos[0]);
            const dy = Math.abs(wcy - cameraPos[1]);
            const dz = Math.abs(wcz - cameraPos[2]);
            handleEntries.push({ h: handle, d2: Math.max(dx, Math.max(dy, dz)), dl, cx, cy, cz });
        }
        handleEntries.sort((a, b) => a.d2 - b.d2 || a.dl - b.dl);
        const out = handleEntries.map(e => e.h);
        const ssbo = new Uint32Array(W.MAX_ACTIVE_CHUNKS).fill(0xFFFFFFFF);
        ssbo.set(out);
        return { handles: out, ssbo };
    }
}
