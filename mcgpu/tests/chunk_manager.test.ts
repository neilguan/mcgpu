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

    // bug_hunt_65: when a chunk transitions to CS_GENERATED, mark all 6
    // already-MESHED neighbors DIRTY so they remesh their shared edge.
    // Without this: B meshed while A was unallocated — B's edge face against A
    // returned AIR (sampleVoxelOrNeighbor at mesh.wgsl:102), B emitted a face
    // at the boundary. A finishes generating → B's edge face is now stale, but
    // nothing triggered B to remesh → visible seam between adjacent chunks at
    // every LOD1 chunk boundary (where LOD1 chunks spent frames in GENERATING
    // before their neighbors meshed). Same-LOD only (cross-LOD handled by
    // buildActiveListSorted overlap rules, not by neighbor DIRTY cascade).
    describe('setState GENERATED → mark MESHED neighbors DIRTY', () => {
        it('marks all 6 already-MESHED neighbors DIRTY on GENERATED transition', () => {
            // Center C at (0,0,0). Neighbors at 6 axis positions, all MESHED.
            cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
            cm.allocate({ x: -1, y: 0, z: 0 }, 0)!;
            cm.allocate({ x: 0, y: 1, z: 0 }, 0)!;
            cm.allocate({ x: 0, y: -1, z: 0 }, 0)!;
            cm.allocate({ x: 0, y: 0, z: 1 }, 0)!;
            cm.allocate({ x: 0, y: 0, z: -1 }, 0)!;
            // Allocate center after neighbors exist so linkNeighbors wires them.
            const c = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
            // Mark neighbors MESHED; leave C GENERATING.
            for (let dx = -1; dx <= 1; dx++) {
                for (let dy = -1; dy <= 1; dy++) {
                    for (let dz = -1; dz <= 1; dz++) {
                        if (dx === 0 && dy === 0 && dz === 0) continue;
                        const nb = Math.abs(dx) + Math.abs(dy) + Math.abs(dz);
                        if (nb !== 1) continue;  // only 6 axis neighbors
                        const h = cm.find({ x: dx, y: dy, z: dz })!;
                        cm.setState(h, W.CS_MESHED);
                    }
                }
            }
            expect(cm.getState(c)).toBe(W.CS_GENERATING);
            // Transition C → GENERATED.
            cm.setState(c, W.CS_GENERATED);
            // All 6 axis neighbors now DIRTY.
            expect(cm.getState(cm.find({ x: 1, y: 0, z: 0 })!)).toBe(W.CS_DIRTY);
            expect(cm.getState(cm.find({ x: -1, y: 0, z: 0 })!)).toBe(W.CS_DIRTY);
            expect(cm.getState(cm.find({ x: 0, y: 1, z: 0 })!)).toBe(W.CS_DIRTY);
            expect(cm.getState(cm.find({ x: 0, y: -1, z: 0 })!)).toBe(W.CS_DIRTY);
            expect(cm.getState(cm.find({ x: 0, y: 0, z: 1 })!)).toBe(W.CS_DIRTY);
            expect(cm.getState(cm.find({ x: 0, y: 0, z: -1 })!)).toBe(W.CS_DIRTY);
        });

        it('does NOT mark non-MESHED neighbors DIRTY (GENERATING/EMPTY/DIRTY left alone)', () => {
            cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;  // will stay GENERATING
            cm.allocate({ x: -1, y: 0, z: 0 }, 0)!;
            cm.setState(cm.find({ x: -1, y: 0, z: 0 })!, W.CS_DIRTY);
            const c = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
            cm.setState(c, W.CS_GENERATED);
            // +X neighbor was GENERATING — must stay GENERATING (not bumped to DIRTY).
            expect(cm.getState(cm.find({ x: 1, y: 0, z: 0 })!)).toBe(W.CS_GENERATING);
            // -X neighbor was DIRTY — must stay DIRTY (idempotent).
            expect(cm.getState(cm.find({ x: -1, y: 0, z: 0 })!)).toBe(W.CS_DIRTY);
        });

        it('only marks neighbors MESHED at moment of transition (later MESHED transitions require separate DIRTY)', () => {
            // A (0,0,0), B (1,0,0). Both allocated, both GENERATING.
            // A → GENERATED. B still GENERATING → not marked DIRTY.
            // Later B → GENERATED. A is now MESHED (in between). Should A be marked DIRTY?
            // Yes — A meshed while B was missing → A's edge against B is stale.
            const a = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
            cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;  // B
            cm.setState(a, W.CS_GENERATED);
            const b = cm.find({ x: 1, y: 0, z: 0 })!;
            expect(cm.getState(b)).toBe(W.CS_GENERATING);  // not promoted to DIRTY
            // A meshes now (against B which is GENERATING → A's +X edge returns AIR → phantom face).
            cm.setState(a, W.CS_MESHED);
            // B finishes generating. Now A's phantom edge is stale — A must become DIRTY.
            cm.setState(b, W.CS_GENERATED);
            expect(cm.getState(a)).toBe(W.CS_DIRTY);
        });

        it('idempotent: setState(GENERATED) twice does not re-mark neighbors', () => {
            // Only the transition (non-GENERATED → GENERATED) marks neighbors.
            // Re-calling on already-GENERATED chunk is a no-op for dirty cascade.
            const n = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
            cm.setState(n, W.CS_MESHED);
            const c = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
            cm.setState(c, W.CS_GENERATED);
            expect(cm.getState(n)).toBe(W.CS_DIRTY);  // first transition marks
            cm.setState(n, W.CS_MESHED);              // explicit restore
            cm.setState(c, W.CS_GENERATED);          // already GENERATED, no-op
            expect(cm.getState(n)).toBe(W.CS_MESHED); // not re-dirtied
        });
    });

    // bug_hunt_67: buildLod0CubeMeshed emits per-cube-slot meshed flag for
    // frag-stage LOD1 discard. Anchor is lastPlayerChunk (LOD0 cube center).
    // Slot indexed: out[iy * dxDim * dzDim + ix * dzDim + iz]. Only LOD0
    // chunks in MESHED/DIRTY/MESHING state set the bit.
    describe('buildLod0CubeMeshed', () => {
        it('sets 1 at anchor-relative position of meshed LOD0 chunks', () => {
            // Anchor at chunk (0,0,0). Allocate LOD0 chunk at (1,0,0), MESHED.
            const h = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
            cm.setState(h, W.CS_MESHED);
            const map = cm.buildLod0CubeMeshed([0, 0, 0]);
            const r = W.RENDER_RADIUS;
            const rY = W.RENDER_RADIUS_Y;
            const dxDim = 2 * r + 1;
            const dzDim = 2 * r + 1;
            // chunk (1,0,0): iy=0+rY, ix=1+r, iz=0+r
            const idx = (0 + rY) * dxDim * dzDim + (1 + r) * dzDim + (0 + r);
            expect(map[idx]).toBe(1);
            // Another LOD0 at (-1, +1, 0) DIRTY:
            const h2 = cm.allocate({ x: -1, y: 1, z: 0 }, 0)!;
            cm.setState(h2, W.CS_DIRTY);
            const map2 = cm.buildLod0CubeMeshed([0, 0, 0]);
            const idx2 = (1 + rY) * dxDim * dzDim + (-1 + r) * dzDim + (0 + r);
            expect(map2[idx2]).toBe(1);
        });

        it('leaves 0 for GENERATING / GENERATED / EMPTY LOD0 chunks (not meshed)', () => {
            cm.allocate({ x: 2, y: 0, z: 0 }, 0);  // GENERATING default
            const generated = cm.allocate({ x: 3, y: 0, z: 0 }, 0)!;
            cm.setState(generated, W.CS_GENERATED);
            const map = cm.buildLod0CubeMeshed([0, 0, 0]);
            const r = W.RENDER_RADIUS;
            const rY = W.RENDER_RADIUS_Y;
            const dxDim = 2 * r + 1;
            const dzDim = 2 * r + 1;
            const idxGen = (0 + rY) * dxDim * dzDim + (2 + r) * dzDim + (0 + r);
            const idxGen2 = (0 + rY) * dxDim * dzDim + (3 + r) * dzDim + (0 + r);
            expect(map[idxGen]).toBe(0);
            expect(map[idxGen2]).toBe(0);
        });

        it('excludes LOD1 chunks (only LOD0 detailLevel counted)', () => {
            // LOD1 chunk at (1,0,0) MESHED — must NOT set cube bit (LOD1 cube is
            // separate geometry, frag.wgsl only samples LOD0 cube coverage here).
            const h = cm.allocate({ x: 1, y: 0, z: 0 }, 1)!;
            cm.setState(h, W.CS_MESHED);
            const map = cm.buildLod0CubeMeshed([0, 0, 0]);
            const r = W.RENDER_RADIUS;
            const rY = W.RENDER_RADIUS_Y;
            const dxDim = 2 * r + 1;
            const dzDim = 2 * r + 1;
            const idx = (0 + rY) * dxDim * dzDim + (1 + r) * dzDim + (0 + r);
            expect(map[idx]).toBe(0);
        });

        it('skips LOD0 chunks outside the cube (anchor-relative)', () => {
            // Allocate LOD0 chunk at anchor + RENDER_RADIUS + 1 — outside cube.
            // buildLod0CubeMeshed must skip it (no index OOB). Map stays valid.
            const h = cm.allocate({ x: W.RENDER_RADIUS + 1, y: 0, z: 0 }, 0)!;
            cm.setState(h, W.CS_MESHED);
            const map = cm.buildLod0CubeMeshed([0, 0, 0]);
            expect(map.length).toBe(W.LOD0_CUBE_SLOTS);
            // All zeros — out-of-cube chunk didn't write.
            let nonzero = 0;
            for (let i = 0; i < map.length; i++) if (map[i] !== 0) nonzero++;
            expect(nonzero).toBe(0);
        });

        it('MESHING state counts as meshed (in-flight remesh still covers voxel)', () => {
            const h = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
            cm.setState(h, W.CS_MESHING);
            const map = cm.buildLod0CubeMeshed([0, 0, 0]);
            const r = W.RENDER_RADIUS;
            const rY = W.RENDER_RADIUS_Y;
            const dxDim = 2 * r + 1;
            const dzDim = 2 * r + 1;
            const idx = (0 + rY) * dxDim * dzDim + (1 + r) * dzDim + (0 + r);
            expect(map[idx]).toBe(1);
        });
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

    // bug_hunt_62: LOD0+LOD1 gen in single pass = LOD1 steals GPU time. Cap LOD1
    // per frame so LOD0 backlog clears first. Same for mesh pass.
    describe('buildJobListCapped (LOD priority)', () => {
        it('filters by detailLevel', () => {
            const lod0a = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
            const lod0b = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!;
            const lod1a = cm.allocate({ x: 2, y: 0, z: 0 }, 1)!;
            const lod1b = cm.allocate({ x: 3, y: 0, z: 0 }, 1)!;
            // All in GENERATING state (default from allocate).
            const lod0Jobs = cm.buildJobListCapped(W.CS_GENERATING, 0, 100);
            const lod1Jobs = cm.buildJobListCapped(W.CS_GENERATING, 1, 100);
            expect(lod0Jobs.handles.length).toBe(2);
            expect(lod0Jobs.handles).toContain(lod0a);
            expect(lod0Jobs.handles).toContain(lod0b);
            expect(lod1Jobs.handles.length).toBe(2);
            expect(lod1Jobs.handles).toContain(lod1a);
            expect(lod1Jobs.handles).toContain(lod1b);
        });

        it('caps handles returned but SSBO still full-length with sentinel', () => {
            for (let i = 0; i < 10; i++) {
                cm.allocate({ x: 100 + i, y: 0, z: 0 }, 1);
            }
            const capped = cm.buildJobListCapped(W.CS_GENERATING, 1, 3);
            expect(capped.handles.length).toBe(3);
            // SSBO still MAX_ACTIVE_CHUNKS to avoid stale-tail bug (bug_hunt_43).
            expect(capped.ssbo.length).toBe(W.MAX_ACTIVE_CHUNKS);
            expect(capped.ssbo[3]).toBe(0xFFFFFFFF);
        });

        it('returns empty when no chunks match dl+state', () => {
            cm.allocate({ x: 0, y: 0, z: 0 }, 0);
            const empty = cm.buildJobListCapped(W.CS_GENERATING, 1, 100);
            expect(empty.handles.length).toBe(0);
            expect(empty.ssbo[0]).toBe(0xFFFFFFFF);
        });

        it('cap=0 returns empty list (used to skip LOD1 when LOD0 backlog)', () => {
            cm.allocate({ x: 0, y: 0, z: 0 }, 1);
            const empty = cm.buildJobListCapped(W.CS_GENERATING, 1, 0);
            expect(empty.handles.length).toBe(0);
        });
    });

    // Front-to-back gen/mesh order: closest LOD1 chunk to camera gens/meshes
    // first. Closes the visible "still-loading" gap at the LOD0/LOD1 seam —
    // that seam appears because LOD1 has a per-frame cap (256) and Map
    // insertion order (= allocation loop order) puts the far corner first,
    // so the closest LOD1 ring (the donut ring adjacent to LOD0 cube) was
    // meshing LAST. Chebyshev distance sort = cube-shell wavefront expanding
    // from the player → forward-edge and corner chunks at same Chebyshev
    // ring finish in same batch → visible LOD1 boundary is square, not
    // circular. (Render order buildActiveListSorted stays Euclidean —
    // separate concern; that's GPU depth-sort correctness.)
    describe('buildJobListCapped (camera-sorted, closest-first)', () => {
        it('returns handles in non-decreasing Chebyshev distance from camera', () => {
            // Camera at origin. LOD1 chunks dimWorld=32, centers:
            //  (-1,0,0): centers (-16,16,16). Cheb=max(16,16,16)=16
            //  (1,0,0):  (48,16,16).         Cheb=48 — three-way tie with:
            //  (0,1,0):  (16,48,16).         Cheb=48
            //  (0,0,1):  (16,16,48).         Cheb=48
            // Allocate far-first in Map order to confirm sort overrides it.
            cm.allocate({ x: 1, y: 0, z: 0 }, 1);
            cm.allocate({ x: 0, y: 1, z: 0 }, 1);
            cm.allocate({ x: 0, y: 0, z: 1 }, 1);
            cm.allocate({ x: -1, y: 0, z: 0 }, 1);
            const sorted = cm.buildJobListCapped(W.CS_GENERATING, 1, 100, [0, 0, 0]);
            expect(sorted.handles.length).toBe(4);
            // Cheb=16 chunk (-1,0,0) must be first.
            expect(cm.getCoord(sorted.handles[0])).toEqual([-1, 0, 0]);
            // Verify monotonic non-decreasing Chebyshev distance.
            const cheb = (h: number) => {
                const [cx, cy, cz] = cm.getCoord(h);
                const wcx = cx * 32 + 16;
                const wcy = cy * 32 + 16;
                const wcz = cz * 32 + 16;
                return Math.max(Math.abs(wcx), Math.max(Math.abs(wcy), Math.abs(wcz)));
            };
            for (let i = 1; i < sorted.handles.length; i++) {
                expect(cheb(sorted.handles[i])).toBeGreaterThanOrEqual(cheb(sorted.handles[i - 1]));
            }
        });

        it('after sort, slices to cap (closest-256 first, not first-256 by insertion)', () => {
            // Two LOD1 chunks; cap=1. Without sort the Map-insertion-first
            // (the far one) would win and the visible ring gap would persist.
            // Sort flips that: closest gets the lone slot.
            cm.allocate({ x: 10, y: 0, z: 10 }, 1);  // far
            cm.allocate({ x: 1, y: 0, z: 0 }, 1);   // near
            const sorted = cm.buildJobListCapped(W.CS_GENERATING, 1, 1, [0, 0, 0]);
            expect(sorted.handles.length).toBe(1);
            expect(cm.getCoord(sorted.handles[0])).toEqual([1, 0, 0]);
        });

        it('vertical distance drives sort (Y-axis neighbor beats XZ neighbor at same planar offset)', () => {
            // Camera at origin. Two LOD1 chunks same |offset|=2:
            //   (2,0,0): center (80,16,16) d²=6400+256+256=6912
            //   (0,2,0): center (16,80,16) d²=256+6400+256=6912 (tie)
            // Swap one to make a real difference: (0,1,0) vs (2,0,0).
            //   (0,1,0): 16,48,16 → d²=256+2304+256=2816
            //   (2,0,0): 80,16,16 → d²=6400+256+256=6912
            // Y-neighbor (0,1,0) is closer → asserts vertical counts toward distance.
            cm.allocate({ x: 2, y: 0, z: 0 }, 1);
            cm.allocate({ x: 0, y: 1, z: 0 }, 1);
            const sorted = cm.buildJobListCapped(W.CS_GENERATING, 1, 100, [0, 0, 0]);
            expect(cm.getCoord(sorted.handles[0])).toEqual([0, 1, 0]);
            expect(cm.getCoord(sorted.handles[1])).toEqual([2, 0, 0]);
        });

        it('no cameraPos → preserves old Map-insertion order (back-compat)', () => {
            // Existing callers (and existing tests) that omit cameraPos must
            // see the same insertion-order behavior they relied on.
            cm.allocate({ x: 5, y: 0, z: 0 }, 1);
            cm.allocate({ x: 6, y: 0, z: 0 }, 1);
            const jobs = cm.buildJobListCapped(W.CS_GENERATING, 1, 100);
            expect(cm.getCoord(jobs.handles[0])).toEqual([5, 0, 0]);
            expect(cm.getCoord(jobs.handles[1])).toEqual([6, 0, 0]);
        });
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

    // Phase 3 LOD: bug — coordToHandle key omitted detailLevel. LOD0 chunk
    // at coord (5,0,0) and LOD1 chunk at coord (5,0,0) share different world
    // space (LOD0 covers 16 blocks, LOD1 covers 32) but collide on the same
    // key "5,0,0". The second allocate returns the first's handle, silently
    // skipping LOD1 allocation for that coord.
    // Symptom: 2023 LOD0 + 2023 colliding LOD1 chunks (out of 8649 expected)
    // = 6626 unique LOD1 chunks. Empty ring between LOD0 outer edge and
    // where LOD1 chunks at coord |dx|>8 actually allocate.
    describe('Phase 3 LOD: detailLevel in coordToHandle key (bug_hunt_57)', () => {
        it('LOD0 and LOD1 chunks at same coord get distinct handles', () => {
            const h0 = cm.allocate({ x: 5, y: 0, z: 0 }, 0)!;
            const h1 = cm.allocate({ x: 5, y: 0, z: 0 }, 1);
            expect(h1).not.toBeNull();
            expect(h1).not.toBe(h0);
            expect(cm.getDetailLevel(h0)).toBe(0);
            expect(cm.getDetailLevel(h1!)).toBe(1);
        });

        it('find({coord}, dl=0) and find({coord}, dl=1) return distinct handles', () => {
            const h0 = cm.allocate({ x: 5, y: 0, z: 0 }, 0)!;
            const h1 = cm.allocate({ x: 5, y: 0, z: 0 }, 1)!;
            expect(cm.find({ x: 5, y: 0, z: 0 }, 0)).toBe(h0);
            expect(cm.find({ x: 5, y: 0, z: 0 }, 1)).toBe(h1);
            expect(cm.find({ x: 5, y: 0, z: 0 }, 2)).toBeNull();
        });

        it('free LOD0 chunk leaves LOD1 chunk at same coord intact', () => {
            cm.allocate({ x: 5, y: 0, z: 0 }, 0);
            const h1 = cm.allocate({ x: 5, y: 0, z: 0 }, 1)!;
            expect(cm.free({ x: 5, y: 0, z: 0 }, 0)).toBe(true);
            expect(cm.find({ x: 5, y: 0, z: 0 }, 1)).toBe(h1);
            expect(cm.find({ x: 5, y: 0, z: 0 }, 0)).toBeNull();
        });

        it('neighbors link only same-detailLevel chunks (no cross-LOD linking)', () => {
            // LOD1 chunk at (5,0,0) and LOD0 chunk at (6,0,0) — same X-adjacent
            // coord but different detailLevel. LOD1's +X neighbor should stay
            // NEIGHBOR_NONE (LOD0 graph is separate from LOD1 graph).
            cm.allocate({ x: 6, y: 0, z: 0 }, 0);
            const l1 = cm.allocate({ x: 5, y: 0, z: 0 }, 1)!;
            const l1Base = l1 * W.CHUNK_INFO_U32;
            expect(cm.chunks[l1Base + W.CI_OFFSET.neighbors_posX]).toBe(W.NEIGHBOR_NONE);
            // Same-LOD neighbor should link:
            const l1b = cm.allocate({ x: 6, y: 0, z: 0 }, 1)!;
            expect(cm.chunks[l1Base + W.CI_OFFSET.neighbors_posX]).toBe(l1b);
        });
    });

    // Front-to-back render order: closest chunks drawn first (better early-z,
    // fills LOD0/LOD1 gap visibly before distant terrain). LOD0 wins ties
    // so its triangles land before LOD1 at the same distance — closes the
    // visible seam between LOD0 outer edge and LOD1 inner ring.
    describe('buildActiveListSorted (front-to-back render order)', () => {
        const setMeshed = (h: number) => cm.setState(h, W.CS_MESHED);

        it('returns handles in non-decreasing squared distance from camera', () => {
            // Camera at world origin. LOD0 chunk (1,0,0) center=(24,8,8)
            // → dist² = 24²+8²+8² = 704. LOD0 (-1,0,0) center=(-8,8,8) → 64+64+64=192.
            // LOD0 (0,1,0) center=(8,24,8) → 64+576+64=704 (tie with (1,0,0)?...
            // actually 24²+8²+8²=576+64+64=704, 8²+24²+8² same 704 → tie, stable).
            const far  = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!; setMeshed(far);
            const near = cm.allocate({ x: -1, y: 0, z: 0 }, 0)!; setMeshed(near);
            const mid  = cm.allocate({ x: 0, y: 0, z: 1 }, 0)!; setMeshed(mid);
            // centers: far=(24,8,8)=704, near=(-8,8,8)=192, mid=(8,8,24)=704
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            const d2 = (h: number) => {
                const [cx, cy, cz] = cm.getCoord(h);
                const wcx = cx * W.CHUNK_DIM + W.CHUNK_DIM / 2;
                const wcy = cy * W.CHUNK_DIM + W.CHUNK_DIM / 2;
                const wcz = cz * W.CHUNK_DIM + W.CHUNK_DIM / 2;
                return wcx*wcx + wcy*wcy + wcz*wcz;
            };
            for (let i = 1; i < sorted.handles.length; i++) {
                expect(d2(sorted.handles[i])).toBeGreaterThanOrEqual(d2(sorted.handles[i - 1]));
            }
        });

        it('LOD0 chunk renders before LOD1 chunk at equal distance', () => {
            // LOD0 chunk (0,0,0) center=(8,8,8) dist²=192.
            // LOD1 chunk (0,0,0) center=(16,16,16) dist²=768.
            // To make a *tie*: place camera at midpoint between two equal-dist centers.
            // Simpler: LOD0 (1,0,0) center=(24,8,8); LOD1 chunk that has same center?
            // LOD1 chunk center = (cx*32+16, cy*32+16, cz*32+16). For center=(24,8,8):
            // cx*32+16=24 → cx=0.25, not integer. So construct explicit tie:
            // Camera at (8,8,8). LOD0 (-1,0,0) center=(-8,8,8) dist²=192.
            // LOD1 (-1,0,0) center=(-16,16,16) dist²=576+64+64=704 ≠ tie.
            // Use camera between them. Put LOD0 (1,0,0)=24,8,8 (dist²=704 from origin).
            // Place LOD1 chunk whose center is also at distance² 704 from origin:
            // LOD1 (0,0,0)=(16,16,16)=768. Not 704. Try LOD1 (1,0,0)=(48,16,16)=2864.
            // Easier: pick a camera where two specific chunks actually tie.
            // LOD0 (0,0,0) center (8,8,8). LOD1 (-1,0,0) center (-16,16,16).
            // Place camera at midpoint = (-4, 12, 12). Then dist² to each:
            //  LOD0 center (8,8,8): dx=12 dy=-4 dz=-4 → 144+16+16=176
            //  LOD1 center (-16,16,16): dx=-12 dy=4 dz=4 → 144+16+16=176. Tie!
            const lod0 = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;  setMeshed(lod0);
            const lod1 = cm.allocate({ x: -1, y: 0, z: 0 }, 1)!; setMeshed(lod1);
            const sorted = cm.buildActiveListSorted([-4, 12, 12]);
            expect(sorted.handles[0]).toBe(lod0);
            expect(sorted.handles[1]).toBe(lod1);
        });

        it('SSBO order matches handles array (no stale-tail)', () => {
            cm.allocate({ x: 0, y: 0, z: 0 }, 0)!;
            cm.allocate({ x: 5, y: 0, z: 0 }, 0)!;
            cm.allocate({ x: -2, y: 1, z: 0 }, 0)!;
            for (let i = 0; i < 3; i++) cm.setState(i, W.CS_MESHED);
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            expect(sorted.ssbo.length).toBe(W.MAX_ACTIVE_CHUNKS);
            expect(sorted.ssbo[sorted.handles.length]).toBe(0xFFFFFFFF);
            for (let i = 0; i < sorted.handles.length; i++) {
                expect(sorted.ssbo[i]).toBe(sorted.handles[i]);
            }
        });

        it('empty active list returns empty + sentinel-filled ssbo', () => {
            // All chunks in GENERATING (not MESHED) → active list empty.
            cm.allocate({ x: 0, y: 0, z: 0 }, 0);
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            expect(sorted.handles.length).toBe(0);
            expect(sorted.ssbo[0]).toBe(0xFFFFFFFF);
        });
    });

    // Per-chunk single-LOD render rule: a LOD1 chunk overlaps 8 LOD0 chunks
    // (2 per axis at world AABB [cx*32,(cx+1)*32)). Skip the LOD1 chunk ONLY
    // when ALL 8 overlapping LOD0 coords are MESHED — meaning LOD0 fully
    // covers the LOD1 volume. If any of the 8 is unallocated (outside LOD0
    // cube) or still meshing, LOD1 must render to fill that gap.
    // bug_hunt_64: prior "ANY meshed → skip" rule suppressed the entire LOD1
    // chunk when even ONE of 8 overlapped a MESHED LOD0. On Y axis when
    // pcy is ODD (LOD1 grid cell mis-aligned with two LOD0 chunks), the LOD1
    // boundary chunk at dy=+2 (world Y=[64,96)) overlaps exactly ONE LOD0
    // chunk (cy=4, world [64,80)). Meshing that LOD0 chunk suppressed the
    // whole LOD1 chunk → world [80,96) gap above LOD0 cube.
    describe('buildActiveListSorted: LOD1 skipped only when ALL 8 overlapping LOD0 meshed', () => {
        const setMeshed = (h: number) => cm.setState(h, W.CS_MESHED);

        it('LOD1 chunk skipped when ALL 8 overlapping LOD0 chunks are MESHED', () => {
            // LOD1 chunk (0,0,0) covers world [0,32)^3. Overlaps LOD0
            // (0,0,0),(1,0,0),(0,0,1),(1,0,1),(0,1,0),(1,1,0),(0,1,1),(1,1,1).
            // Mesh all 8 → LOD1 must be excluded.
            const lod1 = cm.allocate({ x: 0, y: 0, z: 0 }, 1)!; setMeshed(lod1);
            const lod0s: number[] = [];
            for (let dx = 0; dx <= 1; dx++)
                for (let dy = 0; dy <= 1; dy++)
                    for (let dz = 0; dz <= 1; dz++)
                        lod0s.push(cm.allocate({ x: dx, y: dy, z: dz }, 0)!);
            for (const h of lod0s) setMeshed(h);
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            for (const h of lod0s) expect(sorted.handles).toContain(h);
            expect(sorted.handles).not.toContain(lod1);
        });

        it('LOD1 chunk rendered when ANY of 8 overlapping LOD0 is NOT MESHED (gap prevention)', () => {
            // Same LOD1 (0,0,0) setup, but only mesh 7 of 8. LOD1 must render
            // to fill the world voxel that the unmeshed LOD0 would leave blank.
            const lod1 = cm.allocate({ x: 0, y: 0, z: 0 }, 1)!; setMeshed(lod1);
            const coords: Array<[number, number, number]> = [];
            for (let dx = 0; dx <= 1; dx++)
                for (let dy = 0; dy <= 1; dy++)
                    for (let dz = 0; dz <= 1; dz++)
                        coords.push([dx, dy, dz]);
            const handles = coords.map(([x, y, z]) => cm.allocate({ x, y, z }, 0)!);
            // Mesh 7 of 8; leave (1,1,1) GENERATING.
            for (let i = 0; i < 7; i++) setMeshed(handles[i]);
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            expect(sorted.handles).toContain(lod1);
        });

        it('LOD1 chunk in -X,-Y,-Z space: skipped only when ALL of (-2..-1)³ MESHED', () => {
            // LOD1 (-1,-1,-1) covers [-32,0)^3. Overlaps LOD0 (-2,-2,-2)..(-1,-1,-1).
            const lod1 = cm.allocate({ x: -1, y: -1, z: -1 }, 1)!; setMeshed(lod1);
            for (let dx = -2; dx <= -1; dx++)
                for (let dy = -2; dy <= -1; dy++)
                    for (let dz = -2; dz <= -1; dz++)
                        setMeshed(cm.allocate({ x: dx, y: dy, z: dz }, 0)!);
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            expect(sorted.handles).not.toContain(lod1);
        });

        // bug_hunt_64: regression for the Y-axis gap at LOD0/LOD1 boundary.
        it('LOD1 chunk at Y-boundary renders when 7 of 8 overlapping LOD0 are NOT allocated (out-of-cube gap)', () => {
            // Player at pcy=1, anchorY1=0 (camY in [16,32)). LOD0 cube Y range
            // = pcy-3..pcy+3 = -2..4. LOD1 chunk at (0,2,0) covers world Y
            // [64,96), XZ (0,0) world [0,32)^2. Overlaps 8 LOD0 coords:
            //   x ∈ {0,1}, y ∈ {4,5}, z ∈ {0,1}.
            // LOD0 only allocates y=4 (still in cube, pcy+3=4). Coords with y=5
            // are OUTSIDE the LOD0 cube → not allocated → not in meshedLOD0.
            // So 4 of 8 are meshed, 4 of 8 unallocated → LOD1 must render to
            // cover world Y [80,96) gap above LOD0.
            const lod1 = cm.allocate({ x: 0, y: 2, z: 0 }, 1)!; setMeshed(lod1);
            // Mesh the 4 LOD0 chunks at y=4 that DO exist:
            setMeshed(cm.allocate({ x: 0, y: 4, z: 0 }, 0)!);
            setMeshed(cm.allocate({ x: 1, y: 4, z: 0 }, 0)!);
            setMeshed(cm.allocate({ x: 0, y: 4, z: 1 }, 0)!);
            setMeshed(cm.allocate({ x: 1, y: 4, z: 1 }, 0)!);
            // The other 4 coords (y=5) NOT allocated — LOD0 cube rY=3 cannot
            // reach. LOD1 must render.
            const sorted = cm.buildActiveListSorted([0, 16, 0]);
            expect(sorted.handles).toContain(lod1);
        });

        it('LOD1 chunk not overlapping any LOD0 chunk is unaffected (no false skip)', () => {
            // LOD1 (5,5,5) covers [160,192)^3. Overlaps LOD0 (10,10,10)..(11,11,11).
            // Allocate no LOD0 in that range. LOD1 must render.
            const lod1 = cm.allocate({ x: 5, y: 5, z: 5 }, 1)!; setMeshed(lod1);
            // Add unrelated MESHED LOD0 (1,1,1) far away — must not affect LOD1 (5,5,5).
            const lod0far = cm.allocate({ x: 1, y: 1, z: 1 }, 0)!; setMeshed(lod0far);
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            expect(sorted.handles).toContain(lod1);
            expect(sorted.handles).toContain(lod0far);
        });

        it('LOD0 chunked-only set never skips when no LOD1 chunks exist', () => {
            const a = cm.allocate({ x: 0, y: 0, z: 0 }, 0)!; setMeshed(a);
            const b = cm.allocate({ x: 1, y: 0, z: 0 }, 0)!; setMeshed(b);
            const sorted = cm.buildActiveListSorted([0, 0, 0]);
            expect(sorted.handles.length).toBe(2);
            expect(sorted.handles).toContain(a);
            expect(sorted.handles).toContain(b);
        });
    });
});
