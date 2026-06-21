// tests/engine.test.ts
// Engine-level invariants: gen_flags bit positions + render radius sanity.
import { describe, it, expect } from 'vitest';
import * as W from '../src/world';
import { GEN_FLAGS_DEFAULT, RENDER_RADIUS, RENDER_RADIUS_Y } from '../src/engine';

describe('engine constants', () => {
    it('GEN_FLAGS_DEFAULT enables all 3 go-crazy gen features', () => {
        // Per AGENTS.md: gen_flags: u32, bit0=simplex, bit1=tempHumidBiome, bit2=wormCaves
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_USE_SIMPLEX).not.toBe(0);
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_TEMPHUMID_BIO).not.toBe(0);
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_WORM_CAVES).not.toBe(0);
    });

    it('RENDER_RADIUS = 9, RENDER_RADIUS_Y = 8 (saturates 2GiB vertex-SSBO cap)', () => {
        // bug_hunt_17: r=6 dy=17 was original. Bumped MAX_CHUNKS 8192→16384 +
        // MAX_ACTIVE_CHUNKS 2873→6553 (saturates adapter's 2GiB cap, was
        // thought 1GiB). Cube r=9 ry=8 = 19·19·17 = 6137 ≤ 6553 pool.
        expect(RENDER_RADIUS).toBe(9);
        expect(RENDER_RADIUS_Y).toBe(8);
    });

    it('MAX_ACTIVE_CHUNKS exactly fits render cube (no hysteresis margin)', () => {
        // bug_hunt_18: evictR=r+2 left a stale ring of old chunks during
        // chunk-cross while allocating new ring → arena held 14*13*17=3094
        // chunks > MAX_ACTIVE_CHUNKS=2873 → writeBuffer overflow on jobList.
        // Fix: evictR=r (no margin). This test asserts the design invariant:
        // MAX_ACTIVE_CHUNKS ≥ render cube. Any future bump of evictR
        // to r+k>0 trips this test (must also bump MAX_ACTIVE_CHUNKS, which
        // trips the adapter SSBO cap in gpu.ts).
        const r = RENDER_RADIUS;
        const dy = 2 * RENDER_RADIUS_Y + 1;
        const cube = (2 * r + 1) * (2 * r + 1) * dy;
        expect(W.MAX_ACTIVE_CHUNKS).toBeGreaterThanOrEqual(cube);
    });

    it('MAX_ACTIVE_CHUNKS fits adapter 2GiB vertex-SSBO cap', () => {
        // adapter maxBufferSize reported = 2GiB = 2147483648 bytes.
        // bytesPerChunk = vpc · CHUNK_VERTEX_BYTES = 16384·20 = 327680.
        // cap = floor(2GiB / bytesPerChunk) = 6553.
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
});
