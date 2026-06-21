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
});
