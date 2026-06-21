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

    // Allocate a chunk at world chunk coord (cx, cy, cz) with the given detailLevel.
    // Returns the handle, or null if arena full.
    allocate(c: ChunkCoord, detailLevel: number, biomeId: number = 0): number | null {
        const key = `${c.x},${c.y},${c.z}`;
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
        this.linkNeighbors(c, handle);

        return handle;
    }

    // Find the chunk handle for a world chunk coord. Returns null if not allocated.
    find(c: ChunkCoord): number | null {
        const h = this.coordToHandle.get(`${c.x},${c.y},${c.z}`);
        return h === undefined ? null : h;
    }

    // Two-way neighbor linking. Called after allocate.
    private linkNeighbors(c: ChunkCoord, handle: number): void {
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

            const nh = this.coordToHandle.get(`${nCoord.x},${nCoord.y},${nCoord.z}`);
            if (nh !== undefined) {
                this.chunks[base + s.ourOff] = nh;
                this.chunks[nh * W.CHUNK_INFO_U32 + s.theirOff] = handle;
            }
        }
    }

    // Free a chunk: remove from coord map, unlink from neighbors, return handle to pool.
    free(c: ChunkCoord): boolean {
        const handle = this.coordToHandle.get(`${c.x},${c.y},${c.z}`);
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
        this.coordToHandle.delete(`${c.x},${c.y},${c.z}`);
        this.freeHandles.push(handle);
        return true;
    }

    // Mark a chunk dirty ( queued for re-mesh next frame).
    markDirty(handle: number): void {
        this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.state] = W.CS_DIRTY;
    }

    // Set chunk state. Used by gpu.ts to update state after a dispatch.
    setState(handle: number, state: number): void {
        this.chunks[handle * W.CHUNK_INFO_U32 + W.CI_OFFSET.state] = state;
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
}
