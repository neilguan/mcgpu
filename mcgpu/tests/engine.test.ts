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

    it('RENDER_RADIUS yields expected chunk count (cylinder sanity)', () => {
        // r=8 -> 17x17 = 289 horizontal cells * 5 vertical = 1445 chunks.
        // All chunks must fit under MAX_CHUNKS (32768).
        const expected = (2 * RENDER_RADIUS + 1) * (2 * RENDER_RADIUS + 1) * 5;
        expect(expected).toBeLessThan(W.MAX_CHUNKS);
        expect(expected).toBeGreaterThan(0);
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
