// tests/chunk_manager.test.ts
// CPU-side streaming: allocate / free / LRU / neighbor linking / job list.
import { describe, it, expect, beforeEach } from 'vitest';
import * as W from '../src/world';
import { ChunkManager } from '../src/chunk_manager';

describe('ChunkManager', () => {
    let cm: ChunkManager;
    beforeEach(() => { cm = new ChunkManager(); });

    it('starts with MAX_CHUNKS free handles', () => {
        // Cannot directly inspect freeHandles.length here, but allocate MAX_CHUNKS times works.
        for (let i = 0; i < W.MAX_CHUNKS; i++) {
            expect(cm.allocate({ x: i, y: 0, z: 0 }, 0)).not.toBeNull();
        }
        // Next allocate should return null (arena full).
        expect(cm.allocate({ x: W.MAX_CHUNKS, y: 0, z: 0 }, 0)).toBeNull();
    });

    it('allocate sets state=GENERATING + detailLevel + records coord', () => {
        const h = cm.allocate({ x: 5, y: -3, z: 7 }, 2, W.BIOME_FOREST);
        expect(h).not.toBeNull();
        // Typed readers verify the bit-cast (coordY as i32 reconstructs -3).
        expect(cm.getState(h!)).toBe(W.CS_GENERATING);
        const coord = cm.getCoord(h!);
        expect(coord[0]).toBe(5);
        expect(coord[1]).toBe(-3);
        expect(coord[2]).toBe(7);
        expect(cm.getDetailLevel(h!)).toBe(2);
        expect(cm.getBiomeId(h!)).toBe(W.BIOME_FOREST);
        expect(cm.chunks[h! * W.CHUNK_INFO_U32 + W.CI_OFFSET.vertexOffset]).toBe(h! * W.MAX_VERTS_PER_CHUNK);
    });

    it('allocate same coord returns existing handle (idempotent)', () => {
        const h1 = cm.allocate({ x: 1, y: 2, z: 3 }, 0);
        const h2 = cm.allocate({ x: 1, y: 2, z: 3 }, 0);
        expect(h1).not.toBeNull();
        expect(h2).toBe(h1);
    });

    it('find returns null for missing coord', () => {
        expect(cm.find({ x: 0, y: 0, z: 0 })).toBeNull();
    });

    it('find returns handle after allocate', () => {
        const h = cm.allocate({ x: 1, y: 2, z: 3 }, 0);
        expect(cm.find({ x: 1, y: 2, z: 3 })).toBe(h);
    });

    it('neighbors start at NEIGHBOR_NONE', () => {
        const h = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        const base = h * W.CHUNK_INFO_U32;
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_posX]).toBe(W.NEIGHBOR_NONE);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_negX]).toBe(W.NEIGHBOR_NONE);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_posY]).toBe(W.NEIGHBOR_NONE);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_negY]).toBe(W.NEIGHBOR_NONE);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_posZ]).toBe(W.NEIGHBOR_NONE);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_negZ]).toBe(W.NEIGHBOR_NONE);
    });

    it('allocate links two-way neighbor (allocated-first order)', () => {
        const a = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        const b = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;  // +X neighbor of a
        const aBase = a * W.CHUNK_INFO_U32;
        const bBase = b * W.CHUNK_INFO_U32;
        // a's +X = b; b's -X = a.
        expect(cm.chunks[aBase + W.CI_OFFSET.neighbors_posX]).toBe(b);
        expect(cm.chunks[bBase + W.CI_OFFSET.neighbors_negX]).toBe(a);
    });

    it('allocate links all 6 axes two-way (ring of cubes around center)', () => {
        const c = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        const posX = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
        const negX = cm.allocate({ x: -1, y: 0, z: 0 }, 0)!;
        const posY = cm.allocate({ x: 0, y: 1, z: 0 }, 0)!;
        const negY = cm.allocate({ x: 0, y: -1, z: 0 }, 0)!;
        const posZ = cm.allocate({ x: 0, y: 0, z: 1 }, 0)!;
        const negZ = cm.allocate({ x: 0, y: 0, z: -1 }, 0)!;
        const base = c * W.CHUNK_INFO_U32;
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_posX]).toBe(posX);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_negX]).toBe(negX);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_posY]).toBe(posY);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_negY]).toBe(negY);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_posZ]).toBe(posZ);
        expect(cm.chunks[base + W.CI_OFFSET.neighbors_negZ]).toBe(negZ);
        // Back-pointers:
        expect(cm.chunks[posX * W.CHUNK_INFO_U32 + W.CI_OFFSET.neighbors_negX]).toBe(c);
        expect(cm.chunks[negX * W.CHUNK_INFO_U32 + W.CI_OFFSET.neighbors_posX]).toBe(c);
        expect(cm.chunks[posY * W.CHUNK_INFO_U32 + W.CI_OFFSET.neighbors_negY]).toBe(c);
        expect(cm.chunks[negY * W.CHUNK_INFO_U32 + W.CI_OFFSET.neighbors_posY]).toBe(c);
        expect(cm.chunks[posZ * W.CHUNK_INFO_U32 + W.CI_OFFSET.neighbors_negZ]).toBe(c);
        expect(cm.chunks[negZ * W.CHUNK_INFO_U32 + W.CI_OFFSET.neighbors_posZ]).toBe(c);
    });

    it('free removes from coord map + unlinks neighbors + returns handle', () => {
        cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        const b = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;  // +X neighbor of a
        expect(cm.free({ x: 0, y: 0, z: 0 })).toBe(true);
        // a is gone from coord map; b's -X is now NEIGHBOR_NONE.
        expect(cm.find({ x: 0, y: 0, z: 0 })).toBeNull();
        const bBase = b * W.CHUNK_INFO_U32;
        expect(cm.chunks[bBase + W.CI_OFFSET.neighbors_negX]).toBe(W.NEIGHBOR_NONE);
        // Re-allocating a should reuse (likely the same) handle since pool returned it.
        const a2 = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        expect(a2).not.toBeNull();
        // a2 + b should now be linked again.
        const newBase = a2 * W.CHUNK_INFO_U32;
        expect(cm.chunks[newBase + W.CI_OFFSET.neighbors_posX]).toBe(b);
        expect(cm.chunks[bBase + W.CI_OFFSET.neighbors_negX]).toBe(a2);
    });

    it('free returns false for missing coord', () => {
        expect(cm.free({ x: 100, y: 200, z: 300 })).toBe(false);
    });

    it('markDirty sets state to CS_DIRTY', () => {
        const h = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        cm.markDirty(h);
        expect(cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state]).toBe(W.CS_DIRTY);
    });

    it('setState updates chunk state', () => {
        const h = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        cm.setState(h, W.CS_GENERATED);
        expect(cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state]).toBe(W.CS_GENERATED);
        cm.setState(h, W.CS_MESHED);
        expect(cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state]).toBe(W.CS_MESHED);
    });

    it('buildJobList returns only chunks in requested state', () => {
        const a = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        const b = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
        const c = cm.allocate({ x: 2, y: 0, z: 0 }, 0)!;
        // a stays GENERATING, b -> GENERATED, c -> MESHED
        cm.setState(b, W.CS_GENERATED);
        cm.setState(c, W.CS_MESHED);
        const generating = cm.buildJobList(W.CS_GENERATING);
        expect(generating.handles.length).toBe(1);
        expect(generating.handles).toContain(a);
        // bug_hunt_43: ssbo padded to MAX_ACTIVE_CHUNKS with 0xFFFFFFFF sentinel
        // to prevent stale handles in GPU buffer when job list shrinks.
        expect(generating.ssbo.length).toBe(W.MAX_ACTIVE_CHUNKS);
        expect(generating.ssbo[0]).toBe(a);
        expect(generating.ssbo[1]).toBe(0xFFFFFFFF);

        const meshed = cm.buildJobList(W.CS_MESHED);
        expect(meshed.handles.length).toBe(1);
        expect(meshed.handles).toContain(c);
    });

    it('buildActiveList returns MESHED + DIRTY + MESHING', () => {
        const a = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
        const b = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
        const c = cm.allocate({ x: 2, y: 0, z: 0 }, 0)!;
        const d = cm.allocate({ x: 3, y: 0, z: 0 }, 0)!;
        cm.setState(a, W.CS_GENERATED);
        cm.setState(b, W.CS_MESHED);
        cm.setState(c, W.CS_DIRTY);
        cm.setState(d, W.CS_MESHING);
        const active = cm.buildActiveList();
        expect(active.handles.length).toBe(3);
        expect(active.handles).toContain(b);
        expect(active.handles).toContain(c);
        expect(active.handles).toContain(d);
    });

    it('CC: column tracker records allocation in vertical stack', () => {
        cm.allocate({ x: 5, y: 10, z: -3 }, 0);
        cm.allocate({ x: 5, y: 11, z: -3 }, 0);
        cm.allocate({ x: 5, y: 9,  z: -3 }, 0);
        const col = cm.column(5, -3);
        expect(col.cubeHandles.size).toBe(3);
        expect(col.cubeHandles.has(9)).toBe(true);
        expect(col.cubeHandles.has(10)).toBe(true);
        expect(col.cubeHandles.has(11)).toBe(true);
    });

    it('CC: free removes from column vertical stack', () => {
        cm.allocate({ x: 5, y: 10, z: -3 }, 0);
        cm.allocate({ x: 5, y: 11, z: -3 }, 0);
        cm.free({ x: 5, y: 10, z: -3 });
        const col = cm.column(5, -3);
        expect(col.cubeHandles.size).toBe(1);
        expect(col.cubeHandles.has(10)).toBe(false);
        expect(col.cubeHandles.has(11)).toBe(true);
    });

    it('LRU eviction: allocate beyond MAX_CHUNKS returns null until freed', () => {
        for (let i = 0; i < W.MAX_CHUNKS; i++) {
            cm.allocate({ x: i, y: 0, z: 0 }, 0);
        }
        const overflow = cm.allocate({ x: W.MAX_CHUNKS, y: 0, z: 0 }, 0);
        expect(overflow).toBeNull();
        // Free one + retry
        cm.free({ x: 0, y: 0, z: 0 });
        const retry = cm.allocate({ x: W.MAX_CHUNKS, y: 0, z: 0 }, 0);
        expect(retry).not.toBeNull();
    });
});
