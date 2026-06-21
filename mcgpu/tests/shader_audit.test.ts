// tests/shader_audit.test.ts
// Regression guard: WGSL source-text invariants. Pins the atomic-on-struct-field
// bug-hunt fix (mesh.wgsl reads vertexCount via separate chunkVertexCounts
// SSBO, not via atomicAdd on chunkTable.chunks[*].vertexCount — WGSL forbids
// atomics on non-atomic struct members).
//
// Pattern mirrors old impl's `fix3_*_source_has_*_5` tests: structural source
// checks that fail if the fix is reverted. Per AGENTS.md mandate.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const SHADERS = join(__dirname, '..', 'shaders');

function readShader(name: string): string {
    return readFileSync(join(SHADERS, name), 'utf8');
}

describe('WGSL source invariants', () => {
    it('common.wgsl: drawBuf.drawCount declared atomic<u32> (atomicAdd requirement)', () => {
        const src = readShader('common.wgsl');
        // Find IndirectDrawBuffer struct, then the drawCount field within.
        const start = src.indexOf('struct IndirectDrawBuffer');
        expect(start).toBeGreaterThan(-1);
        const end = src.indexOf('};', start);
        const structBody = src.substring(start, end);
        expect(structBody).toContain('drawCount: atomic<u32>');
    });

    it('common.wgsl: chunkVertexCounts SSBO declared (split from ChunkInfo for atomicAdd)', () => {
        const src = readShader('common.wgsl');
        expect(src).toContain('chunkVertexCounts: array<atomic<u32>>');
    });

    it('common.wgsl: ChunkInfo has no atomic member types (atomics live in separate SSBO)', () => {
        const src = readShader('common.wgsl');
        const start = src.indexOf('struct ChunkInfo');
        const end = src.indexOf('};', start);
        const structBody = src.substring(start, end);
        expect(structBody.includes('atomic<')).toBe(false);
    });

    it('mesh.wgsl: atomicAdd routes to chunkVertexCounts, not chunkTable struct field', () => {
        const src = readShader('mesh.wgsl');
        // The bug-hunt fix: atomicAdd(&chunkVertexCounts[chunkIdx], 6u)
        expect(src).toContain('atomicAdd(&chunkVertexCounts[chunkIdx], 6u)');
        // Must NOT use the buggy form:
        expect(src).not.toContain('atomicAdd(&chunkTable.chunks[chunkIdx].vertexCount');
    });

    it('mesh.wgsl: accepts CS_GENERATED state (engine never sets CS_MESHING)', () => {
        // bug_hunt_2: mesher check was CS_MESHING-only; engine uploads chunks in
        // CS_GENERATED (gen.wgsl writes CS_GENERATED directly). Old check caused
        // 0 verts produced, drawCount stayed 0, screen black.
        const src = readShader('mesh.wgsl');
        const start = src.indexOf('let ci = chunkTable.chunks[chunkIdx]');
        expect(start).toBeGreaterThan(-1);
        const end = src.indexOf('return; }', start);
        const body = src.substring(start, end);
        expect(body).toContain('CS_GENERATED');
        expect(body).toContain('CS_DIRTY');
    });

    it('finalize.wgsl: reads vertex count via atomicLoad from chunkVertexCounts', () => {
        const src = readShader('finalize.wgsl');
        expect(src).toContain('atomicLoad(&chunkVertexCounts[chunkIdx])');
        // Must NOT read the old non-atomic form.
        expect(src).not.toMatch(/ci\.vertexCount\s*==\s*0u/);
    });

    it('finalize.wgsl: atomicAdd on drawBuf.drawCount (atomic<u32>) — valid WGSL', () => {
        const src = readShader('finalize.wgsl');
        expect(src).toContain('atomicAdd(&drawBuf.drawCount, 1u)');
    });

    it('common.wgsl: ChunkInfo is 16 u32 fields (64B, no _pad0)', () => {
        // Ponytail: removing _pad0 collapses the struct to 64B (matches old impl).
        const src = readShader('common.wgsl');
        const start = src.indexOf('struct ChunkInfo');
        const end = src.indexOf('};', start);
        const structBody = src.substring(start, end);
        // Count field declarations (lines ending with `:` and a type).
        const fields = structBody.match(/^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*:\s*[a-z]/gm) || [];
        expect(fields.length).toBe(16);
        // No _pad0 leftover.
        expect(structBody).not.toContain('_pad0:');
    });

    it('all shaders present (no rename without updating engine.ts shader loader)', () => {
        const expected = ['common.wgsl', 'noise.wgsl', 'biome.wgsl', 'gen.wgsl', 'mesh.wgsl',
                          'finalize.wgsl', 'vert.wgsl', 'frag.wgsl', 'outline.wgsl'];
        for (const name of expected) {
            expect(() => readShader(name)).not.toThrow();
        }
    });

    it('common.wgsl: FrameUbo has selX/selY/selZ f32 (renamed from _pad0/1/2)', () => {
        // Outline block-select feature reuses the 3 trailing u32 pad slots as
        // f32 world-coords. Struct byte size stays 224. Regression: catch any
        // revert to _pad0/_pad1/_pad2.
        const src = readShader('common.wgsl');
        const start = src.indexOf('struct FrameUbo');
        const end = src.indexOf('};', start);
        const structBody = src.substring(start, end);
        expect(structBody).toContain('selX:');
        expect(structBody).toContain('selY:');
        expect(structBody).toContain('selZ:');
        // _pad0/_pad1/_pad2 fully removed from FrameUbo struct.
        expect(structBody).not.toContain('_pad0:');
        expect(structBody).not.toContain('_pad1:');
        expect(structBody).not.toContain('_pad2:');
    });

    it('outline.wgsl: declares 12 cube edges x 2 verts = 24 (line-list)', () => {
        // Generator table must be 24 entries (12 edges × 2 end-points).
        const src = readShader('outline.wgsl');
        const start = src.indexOf('EDGE_TABLE');
        expect(start).toBeGreaterThan(-1);
        const end = src.indexOf(');', start);
        const body = src.substring(start, end);
        // Count numeric entries by splitting on commas + whitespace.
        const nums = body.match(/\d+u/g) || [];
        expect(nums.length).toBe(24);
        // Each value must be 0..7 (valid corner index for unit cube binary encoding).
        for (const n of nums) {
            const val = parseInt(n.replace('u', ''), 10);
            expect(val).toBeGreaterThanOrEqual(0);
            expect(val).toBeLessThanOrEqual(7);
        }
    });

    it('outline.wgsl: sentinel path clips verts (no vertex buffer needed)', () => {
        // WGSL has no isnan() builtin — outline shader uses a finite sentinel
        // (1e9, set by writeFrameUbo when no hit) and checks selX >= 1e8 to
        // push verts past far plane so nothing draws when no block is targeted.
        const src = readShader('outline.wgsl');
        expect(src).toContain('frame.selX >= 1.0e8');
    });

    it('gen.wgsl: tectonic 6-source table (CONT,ELEV,HILL,RIDGE,VALLEY,MOUNT)', () => {
        // Tectonic overhaul: 3 → 6 noise sources. Each source gets its own
        // {freq, octaves, mult, offset} quad — the ConfigNoise pattern from
        // tectonic/.../worldgen/densityfunction/ConfigNoise.java (per-source
        // scale/multiplier/offset knobs, not the old single CONT_MULT const).
        const src = readShader('gen.wgsl');
        expect(src).toContain('TECTONIC_SOURCE_COUNT : u32 = 6u');
        for (const key of ['CONT', 'ELEV', 'HILL', 'RIDGE', 'VALLEY', 'MOUNT']) {
            expect(src).toContain(`${key}_FREQ`);
            expect(src).toContain(`${key}_OCTAVES`);
            expect(src).toContain(`${key}_MULT`);
            expect(src).toContain(`${key}_OFFSET`);
        }
    });

    it('gen.wgsl: tectonic 6-source sum drives surfaceHeight (no old 3-source sum)', () => {
        // Regression guard: surfaceHeight must use all 6 sources in a single
        // additive expression. Catches partial reverts to the old 3-source
        // form `cont * CONT_MULT + elev * ELEV_MULT + mount * MOUNT_MULT`.
        const src = readShader('gen.wgsl');
        expect(src).toContain('cont + elev + hill + ridge + valley + mount');
        // Old inline scaling form removed (sources are now scale+offset at the
        // sample site, not at the sum site).
        expect(src).not.toContain('cont * CONT_MULT + elev * ELEV_MULT');
        expect(src).not.toContain('mount * MOUNT_MULT');
    });

    it('gen.wgsl: tectonic HeightLimits raised from vanilla 320 to 640', () => {
        // borrows SetHeightLimitsModifier: extends world vertical ceiling.
        // CubicChunks infinite depth handles the -Y side via HEIGHT_MIN.
        const src = readShader('gen.wgsl');
        expect(src).toMatch(/TECTONIC_HEIGHT_MAX\s*:\s*i32\s*=\s*640/);
        expect(src).toMatch(/TECTONIC_HEIGHT_MIN\s*:\s*i32\s*=\s*-512/);
    });

    it('gen.wgsl: surfaceHeight = TECTONIC_BASE_SURFACE + i32(sum)', () => {
        const src = readShader('gen.wgsl');
        expect(src).toContain('TECTONIC_BASE_SURFACE');
        // Old BASE_SURFACE const fully removed (aliased away by rename).
        expect(src).not.toMatch(/^const BASE_SURFACE\b/);
    });

    it('noise.wgsl: tectonicInvert function present (mod Invert port)', () => {
        // Invert.java does transform(v) = 1.0/v. Our port bounds via abs()
        // to stay WGSL-safe (no infinities, no UB). VALLEY source uses it to
        // split one noise source into ridge + valley channels.
        const src = readShader('noise.wgsl');
        expect(src).toContain('fn tectonicInvert(v: f32)');
        expect(src).toContain('1.0 / (1.0 + abs(v) * 10.0)');
    });

    it('gen.wgsl: VALLEY source uses tectonicInvert (valley-from-ridge split)', () => {
        const src = readShader('gen.wgsl');
        // Regression guard: the VALLEY source must call tectonicInvert, not
        // reuse ridgedFbm directly. Catches accidental revert to a naive
        // `ridgedFbm * VALLEY_MULT` (which would produce parallel ridges,
        // not the valley-belt-at-zero-crossing pattern).
        // bug_hunt_30: simplex3 dropped (single RNG path now). VALLEY now
        // feeds perlin3 through tectonicInvert — same structural pattern,
        // one noise source fewer to be biased.
        expect(src).toContain('tectonicInvert(perlin3(pValley))');
    });

    it('gen.wgsl: 3D density function (sloped_cheese port), not heightmap', () => {
        // Tectonic mod uses a density function: voxel solid iff density > 0.
        // Old impl was heightmap (solid iff worldY <= surfaceHeight) + cave
        // threshold ≈ "floating islands" feel — only 5-block solid crust.
        // New: density = (surfaceBias + caveBias + deepBoost + riverCarve) * ceilingFade.
        // bug_hunt_21: added tectonic terrain shaping (slope_lower cave depth
        // multiplier, slope_upper ceiling fade, river carving, weathering).
        const src = readShader('gen.wgsl');
        expect(src).toContain('let density = (surfaceBias + caveBias + deepBoost + riverCarve) * ceilingFade');
        expect(src).toContain('if (density > 0.0)');
        // Cave carve is now a NEGATIVE density region (subtractive bias),
        // not a post-hoc threshold that flips to AIR.
        expect(src).toContain('caveBias = (caveNoise - CAVE_THRESH) * -CAVE_STRENGTH');
        // tectonic: caves scale by depth multiplier (slopeLower borrow).
        expect(src).toContain('caveBias = caveBias * caveDepthMult');
        // Deep floor ramp prevents caves chewing through entire underworld.
        expect(src).toContain('deepBoost = f32(max(0, DEEP_FLOOR_Y - worldY)) * DEEP_FLOOR_RAMP');
        // Water below sea level when density < 0.
        expect(src).toMatch(/else if \(worldY <= SEA_LEVEL\)/);
        // tectonic: surface weathering (erosion subtract from surfaceHeight).
        expect(src).toContain('surfaceHeight = erodeSurface(colPos, surfaceHeight)');
        // tectonic: ceiling fade prevents hard cap at TECTONIC_HEIGHT_MAX.
        expect(src).toContain('ceilingFade = yClampedGradient(worldY,');
        // tectonic: rivers carve negative density band.
        expect(src).toContain('riverCarve = carveRiver(');
    });

    it('gen.wgsl: legacy worm-tunnel block fully removed (density carves caves)', () => {
        const src = readShader('gen.wgsl');
        // The old worm_caves path mutated blockId after the heightmap fill.
        // Density-function worldgen handles caves via the caveBias density
        // term — no post-hoc block mutation.
        expect(src).not.toContain('GEN_FLAG_WORM_CAVES');
        expect(src).not.toContain('wormPos');
    });

    it('common.wgsl: readVoxel/writeVoxel use 1-voxel-per-u32 (no packing)', () => {
        // bug_hunt_10: was 4 voxels packed per u32 word. writeVoxel's
        // non-atomic read-modify-write raced between invocations lx=0..3
        // (same u32 word, different bytes). Last writer won → 3 of 4
        // X-columns erased per word → "1 in 4 blocks generates along X".
        // Fix: 1 voxel per u32. Each write hits a unique address → no race.
        // Cost: 4x memory (2MB→8MB); trivial.
        const src = readShader('common.wgsl');
        // readVoxel returns voxelArena[idx] & 0xFFu directly (no word/byte split)
        expect(src).toMatch(/voxelArena\[idx\] & 0xFFu/);
        // writeVoxel uses direct assignment (no read-modify-write)
        expect(src).toMatch(/voxelArena\[idx\] = val & 0xFFu/);
        // No more bit-shift byte extraction (word>>2, idx&3u, byte*8u)
        expect(src).not.toContain('idx >> 2u');
        expect(src).not.toContain('idx & 3u');
        expect(src).not.toContain('byte * 8u');
    });
});
