// tests/engine.test.ts
// Engine-level invariants: gen_flags bit positions + render radius sanity.
import { describe, it, expect } from 'vitest';
import * as W from '../src/world';
import { GEN_FLAGS_DEFAULT, RENDER_RADIUS } from '../src/engine';

describe('engine constants', () => {
    it('GEN_FLAGS_DEFAULT enables all 3 go-crazy gen features', () => {
        // Per AGENTS.md: gen_flags: u32, bit0=simplex, bit1=tempHumidBiome, bit2=wormCaves
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_USE_SIMPLEX).not.toBe(0);
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_TEMPHUMID_BIO).not.toBe(0);
        expect(GEN_FLAGS_DEFAULT & W.GEN_FLAG_WORM_CAVES).not.toBe(0);
    });

    it('MAX_ACTIVE_CHUNKS exactly fits render cube (no hysteresis margin)', () => {
        // bug_hunt_18: evictR=r+2 left a stale ring of old chunks during
        // chunk-cross while allocating new ring → arena held 14*13*17=3094
        // chunks > MAX_ACTIVE_CHUNKS=2873 → writeBuffer overflow on jobList.
        // Fix: evictR=r (no margin). This test asserts the design invariant:
        // MAX_ACTIVE_CHUNKS == render cube exactly. Any future bump of evictR
        // to r+k>0 trips this test (must also bump MAX_ACTIVE_CHUNKS, which
        // trips the 1GiB SSBO cap in gpu.ts).
        const r = RENDER_RADIUS;
        const cube = (2 * r + 1) * (2 * r + 1) * 17;
        expect(W.MAX_ACTIVE_CHUNKS).toBe(cube);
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
