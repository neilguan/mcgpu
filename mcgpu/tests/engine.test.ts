// tests/engine.test.ts
// Engine-level invariants: gen_flags bit positions + render radius sanity.
import { describe, it, expect } from 'vitest';
import * as W from '../src/world';
import { GEN_FLAGS_DEFAULT, RENDER_RADIUS, RENDER_RADIUS_Y, RENDER_RADIUS_LOD1, RENDER_RADIUS_Y_LOD1, lod1InDonutHole, shouldEvictLOD } from '../src/engine';

describe('engine constants', () => {
    it('GEN_FLAGS_DEFAULT enables all 3 go-crazy gen features', () => {
        // Per AGENTS.md: gen_flags: u32, bit0=simplex, bit1=tempHumidBiome, bit2=wormCaves
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_USE_SIMPLEX).not.toBe(0);
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_TEMPHUMID_BIO).not.toBe(0);
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_WORM_CAVES).not.toBe(0);
    });

    it('RENDER_RADIUS = 8, RENDER_RADIUS_Y = 3 (Phase 3 LOD0: near-player dense)', () => {
        // Phase 3: LOD0 shrunk from r=11 ry=8 to r=8 ry=3 to make VRAM headroom
        // for LOD1 outer ring. Cube: 17·7·17 = 2023 chunks.
        expect(RENDER_RADIUS).toBe(8);
        expect(RENDER_RADIUS_Y).toBe(3);
    });

    it('RENDER_RADIUS_LOD1 = 15, RENDER_RADIUS_Y_LOD1 = 4 (outer 2:1 ring)', () => {
        // LOD1 chunks cover 2x^3 world blocks each (detailLevel=1).
        // Cube: 31·9·31 = 8649 chunks. Total LOD0+LOD1 = 10672 ≤ MAX_ACTIVE_CHUNKS=10922.
        expect(RENDER_RADIUS_LOD1).toBe(15);
        expect(RENDER_RADIUS_Y_LOD1).toBe(4);
    });

    it('LOD0 + LOD1 cube fits MAX_ACTIVE_CHUNKS (Phase 3 LOD pool budget)', () => {
        // Phase 3: LOD0 cube + LOD1 cube must fit in vertex SSBO pool.
        // LOD0: (2·8+1)·(2·3+1)·(2·8+1) = 17·7·17 = 2023
        // LOD1: (2·15+1)·(2·4+1)·(2·15+1) = 31·9·31 = 8649
        // Total: 10672 ≤ MAX_ACTIVE_CHUNKS=10922 (leaves 250 chunk slack).
        const lod0 = (2 * RENDER_RADIUS + 1) * (2 * RENDER_RADIUS_Y + 1) * (2 * RENDER_RADIUS + 1);
        const lod1 = (2 * RENDER_RADIUS_LOD1 + 1) * (2 * RENDER_RADIUS_Y_LOD1 + 1) * (2 * RENDER_RADIUS_LOD1 + 1);
        expect(lod0).toBe(2023);
        expect(lod1).toBe(8649);
        expect(lod0 + lod1).toBeLessThanOrEqual(W.MAX_ACTIVE_CHUNKS);
    });

    it('MAX_ACTIVE_CHUNKS fits adapter 2GiB vertex-SSBO cap', () => {
        // adapter maxBufferSize reported = 2GiB = 2147483648 bytes.
        // bytesPerChunk = vpc · CHUNK_VERTEX_BYTES = 16384·24 = 393216 (bug_hunt_53: was 20, now 24).
        // cap = floor(2GiB / bytesPerChunk).
        const ADAPTER_CAP_BYTES = 2147483648;
        const bytesPerChunk = W.MAX_VERTS_PER_CHUNK * W.CHUNK_VERTEX_BYTES;
        const cap = Math.floor(ADAPTER_CAP_BYTES / bytesPerChunk);
        expect(W.MAX_ACTIVE_CHUNKS).toBeLessThanOrEqual(cap);
    });

    it('individual gen flags can be toggled off cleanly', () => {
        // Each flag is a single bit. Turning off = bitwise-and-complement.
        const flags = GEN_FLAGS_DEFAULT;
        const simplexOnly = flags & ~W.GEN_FLAG_TEMPHUMID_BIO & ~W.GEN_FLAG_WORM_CAVES;
        expect(simplexOnly).toBe(W.GEN_FLAG_USE_SIMPLEX);
        // Worm caves only (disable simplex + biome).
        const wormOnly = flags & ~W.GEN_FLAG_USE_SIMPLEX & ~W.GEN_FLAG_TEMPHUMID_BIO;
        expect(wormOnly).toBe(W.GEN_FLAG_WORM_CAVES);
    });

    // Phase 3: bug_hunt_58 — LOD0 and LOD1 chunks at same world space both
    // rendered. Fix: donut allocation; LOD1 skips inner hole covered by LOD0.
    describe('lod1InDonutHole (bug_hunt_58: LOD0/LOD1 overlap)', () => {
        it('LOD1 chunk at origin overlaps LOD0 cube → returns true (skip)', () => {
            // LOD0 r=8 ry=3 covers ±128 X/Z, ±48 Y world blocks.
            // LOD1 chunk at (0,0,0) covers 32³ world blocks centered on player
            // → fully inside LOD0 cube → must skip allocation.
            expect(lod1InDonutHole(0, 0, 0)).toBe(true);
        });

        it('LOD1 chunk just outside LOD0 on +X → returns false (allocate)', () => {
            // LOD0 chunk cx=+8 ends at world 144. First LOD1 alloc is dx=4 at
            // world 128..160 — partial overlap fills 144..160 gap.
            expect(lod1InDonutHole(4, 0, 0)).toBe(false);
            expect(lod1InDonutHole(5, 0, 0)).toBe(false);
        });

        it('LOD1 chunk just outside LOD0 on -Y → returns false (allocate)', () => {
            // LOD0 Y extent = (3+1)*16=64 (chunk cy=3 ends at world 64). First
            // LOD1 alloc is dy=2 (world 64..96), no gap.
            expect(lod1InDonutHole(0, 2, 0)).toBe(false);
        });

        it('LOD1 chunk at dx=3,dz=3 corner still inside LOD0 (skip)', () => {
            // LOD0 chunk cx=+8 at world 128..144. LOD1 dx=3 = world 96..128,
            // fully inside LOD0 → skip allocation.
            expect(lod1InDonutHole(3, 0, 3)).toBe(true);
        });

        it('LOD1 chunk at dx=4,dz=4 corner → outside, allocate (fills gap)', () => {
            // bug_hunt_63 fix: dx=4 partially overlaps LOD0 corner (128..144)
            // AND fills 144..160 — must allocate to avoid donut gap.
            expect(lod1InDonutHole(4, 0, 4)).toBe(false);
        });

        it('LOD1 chunk past corner (5,0,5) → outside, allocate', () => {
            expect(lod1InDonutHole(5, 0, 5)).toBe(false);
        });
    });

    // bug_hunt_59: stale LOD1 chunks in donut hole weren't evicted after player
    // moved to new LOD1 chunk. Symptom: LOD0+LOD1 overlapped on same world
    // space after XZ movement.
    // bug_hunt_64: donut-hole LOD1 chunks must NOT be evicted on overlap alone.
    // The skip-on-ANY render rule (buildActiveListSorted) skips them once ANY
    // of their 8 overlapping LOD0 chunks is MESHED, so eviction is redundant —
    // and evicting early carves a visible 1-chunk gap during LOD0 cube Y
    // crossings (the new LOD0 chunk is still GENERATING while the LOD1 fallback
    // gets freed). Eviction now only triggers when the LOD1 chunk falls outside
    // the LOD1 cube.
    describe('shouldEvictLOD (bug_hunt_64: donut-hole LOD1 kept until cube moves past)', () => {
        it('LOD0 chunk well inside LOD0 cube → keep', () => {
            expect(shouldEvictLOD(0, 0, 0, 0)).toBe(false);
            expect(shouldEvictLOD(0, 5, 2, 5)).toBe(false);
        });

        it('LOD0 chunk outside LOD0 cube (X) → evict', () => {
            expect(shouldEvictLOD(0, RENDER_RADIUS + 1, 0, 0)).toBe(true);
        });

        it('LOD0 chunk outside LOD0 cube (Y) → evict', () => {
            expect(shouldEvictLOD(0, 0, RENDER_RADIUS_Y + 1, 0)).toBe(true);
        });

        it('LOD1 chunk outside LOD1 cube → evict', () => {
            expect(shouldEvictLOD(1, RENDER_RADIUS_LOD1 + 1, 0, 0)).toBe(true);
            expect(shouldEvictLOD(1, 0, RENDER_RADIUS_Y_LOD1 + 1, 0)).toBe(true);
        });

        it('LOD1 chunk inside donut hole (overlaps LOD0) → KEEP (skip-on-ANY render rule handles it)', () => {
            // bug_hunt_64: donut-hole LOD1 chunk remains allocated so it can fill
            // the LOD0/LOD1 seam while new LOD0 chunk is generating.
            expect(shouldEvictLOD(1, 0, 0, 0)).toBe(false);
            expect(shouldEvictLOD(1, 3, 0, 3)).toBe(false);
        });

        it('LOD1 chunk outside donut hole (donut outer ring) → keep', () => {
            expect(shouldEvictLOD(1, 5, 0, 0)).toBe(false);
            expect(shouldEvictLOD(1, 6, 2, 7)).toBe(false);
        });

        it('unknown detailLevel → evict (defensive)', () => {
            expect(shouldEvictLOD(2, 0, 0, 0)).toBe(true);
            expect(shouldEvictLOD(99, 0, 0, 0)).toBe(true);
        });
    });
});
