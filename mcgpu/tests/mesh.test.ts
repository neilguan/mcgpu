// tests/mesh.test.ts
// bug_hunt_48: greedy mesh rect corner audit.
//
// Two layers of coverage:
//   1. Pure TS port of the greedy rect corner algorithm (spec) — verifies
//      cell_u/cell_v swap convention for faces {1, 2, 5} produces a planar
//      rectangle of correct dimensions with CCW outward winding matching
//      FACE_DIR[f]. Always passes after the fix; would fail if the TS port
//      drifts from the verified convention.
//   2. Source-level regression: mesh.wgsl must contain the swap_uv branch.
//      Fails on the pre-fix source (no swap → wrong corners on -X, +Y, -Z).
//
// Per AGENTS.md: pure functions get direct assertions; lookup tables +
// struct layouts are cross-language contracts checked against WGSL source.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const SHADERS = join(__dirname, '..', 'shaders');

interface Vec3 { x: number; y: number; z: number; }

const FACE_DIRS: Vec3[] = [
    { x: 1, y: 0, z: 0 }, { x: -1, y: 0, z: 0 },
    { x: 0, y: 1, z: 0 }, { x: 0, y: -1, z: 0 },
    { x: 0, y: 0, z: 1 }, { x: 0, y: 0, z: -1 },
];

// SHADER_FACE_CORNERS: verbatim mirror of mesh.wgsl's const FACE_CORNERS.
// If mesh.wgsl's table changes, this must be re-derived from
// tools/verify_face_geometry.py and updated in lock-step.
const SHADER_FACE_CORNERS: Vec3[] = [
    // +X (f=0): c0=origin, c1=+Y, c2=+Y+Z, c3=+Z
    { x: 1, y: 0, z: 0 }, { x: 1, y: 1, z: 0 }, { x: 1, y: 1, z: 1 }, { x: 1, y: 0, z: 1 },
    // -X (f=1): c0=origin, c1=+Z, c2=+Y+Z, c3=+Y ← c1 steps +Z not +Y!
    { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 }, { x: 0, y: 1, z: 1 }, { x: 0, y: 1, z: 0 },
    // +Y (f=2): c0=origin, c1=+Z, c2=+X+Z, c3=+X ← c1 steps +Z!
    { x: 0, y: 1, z: 0 }, { x: 0, y: 1, z: 1 }, { x: 1, y: 1, z: 1 }, { x: 1, y: 1, z: 0 },
    // -Y (f=3): c0=origin, c1=+X, c2=+X+Z, c3=+Z (canonical)
    { x: 0, y: 0, z: 0 }, { x: 1, y: 0, z: 0 }, { x: 1, y: 0, z: 1 }, { x: 0, y: 0, z: 1 },
    // +Z (f=4): c0=origin, c1=+X, c2=+X+Y, c3=+Y (canonical)
    { x: 0, y: 0, z: 1 }, { x: 1, y: 0, z: 1 }, { x: 1, y: 1, z: 1 }, { x: 0, y: 1, z: 1 },
    // -Z (f=5): c0=origin, c1=+Y, c2=+X+Y, c3=+X ← c1 steps +Y not +X!
    { x: 0, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 1, y: 1, z: 0 }, { x: 1, y: 0, z: 0 },
];

// bug_hunt_48 fix: on these faces, FACE_CORNERS[f*4+1] steps in axisVoxelCoord's
// v-direction (not u), so cell_u/cell_v must swap their w-extent/h-extent role.
const SWAP_FACES = new Set([1, 2, 5]);

function axisVoxelCoord(axis: number, ly: number, u: number, v: number): Vec3 {
    if (axis === 0) return { x: ly, y: u, z: v };
    if (axis === 1) return { x: u, y: ly, z: v };
    return { x: u, y: v, z: ly };
}

function cross(a: Vec3, b: Vec3): Vec3 {
    return {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    };
}

function sub(a: Vec3, b: Vec3): Vec3 {
    return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function setKey(v: Vec3): string {
    return `${v.x},${v.y},${v.z}`;
}

// Spec port of mesh.wgsl's greedy rect corner emission with the bug_hunt_48
// swap fix applied. Returns 4 world positions for corners c=0..3 of a merged
// rect (u0, v0, w, h) on face f at slice ly. Chunk base = origin.
function shaderRectCorners(f: number, ly: number, u0: number, v0: number, w: number, h: number): Vec3[] {
    const axis = Math.floor(f / 2);
    let cell_u: number[];
    let cell_v: number[];
    if (SWAP_FACES.has(f)) {
        // c1 (face-c1-direction = mask's v) advances h-extent in v.
        // c3 (face-c3-direction = mask's u) advances w-extent in u.
        cell_u = [u0, u0, u0 + w - 1, u0 + w - 1];
        cell_v = [v0, v0 + h - 1, v0 + h - 1, v0];
    } else {
        cell_u = [u0, u0 + w - 1, u0 + w - 1, u0];
        cell_v = [v0, v0, v0 + h - 1, v0 + h - 1];
    }
    const corners: Vec3[] = [];
    for (let c = 0; c < 4; c++) {
        const cellVoxel = axisVoxelCoord(axis, ly, cell_u[c], cell_v[c]);
        const off = SHADER_FACE_CORNERS[f * 4 + c];
        corners.push({
            x: cellVoxel.x + off.x,
            y: cellVoxel.y + off.y,
            z: cellVoxel.z + off.z,
        });
    }
    return corners;
}

// Geometric truth: 4 corners of rectangle (u0, v0, w, h) at slice ly of face f.
function expectedRectCorners(f: number, ly: number, u0: number, v0: number, w: number, h: number): Vec3[] {
    const axis = Math.floor(f / 2);
    const sign = (f % 2 === 0) ? +1 : -1;
    const uLo = u0, uHi = u0 + w, vLo = v0, vHi = v0 + h;
    const uvCorners: Array<[number, number]> = [
        [uLo, vLo], [uHi, vLo], [uHi, vHi], [uLo, vHi],
    ];
    return uvCorners.map(([u, v]) => {
        if (axis === 0) return { x: ly + (sign > 0 ? 1 : 0), y: u, z: v };
        if (axis === 1) return { x: u, y: ly + (sign > 0 ? 1 : 0), z: v };
        return { x: u, y: v, z: ly + (sign > 0 ? 1 : 0) };
    });
}

describe('bug_hunt_48: greedy mesh rect corners form correct CCW outward quad', () => {
    const testRects: Array<[number, number, number, number]> = [
        [2, 3, 4, 5],    // interior rect
        [0, 0, 16, 16],  // full-slice rect (edge of chunk)
        [5, 7, 1, 1],    // single voxel
        [3, 4, 8, 1],    // 1-tall strip
        [1, 2, 1, 9],    // 1-wide strip
    ];
    const lys = [0, 5, 15];

    for (let f = 0; f < 6; f++) {
        for (const [u0, v0, w, h] of testRects) {
            for (const ly of lys) {
                const label = `f=${f} ly=${ly} rect=(${u0},${v0},${w},${h})`;
                it(`corner set matches rect: ${label}`, () => {
                    const shader = shaderRectCorners(f, ly, u0, v0, w, h);
                    const expected = expectedRectCorners(f, ly, u0, v0, w, h);
                    const shaderSet = new Set(shader.map(setKey));
                    const expectedSet = new Set(expected.map(setKey));
                    expect(shaderSet).toEqual(expectedSet);
                });

                it(`winding outward matches FACE_DIR: ${label}`, () => {
                    const shader = shaderRectCorners(f, ly, u0, v0, w, h);
                    const c0 = shader[0], c1 = shader[1], c2 = shader[2];
                    const n = cross(sub(c1, c0), sub(c2, c0));
                    // Avoid div-by-zero on degenerate (1x1) rects — use sign of
                    // dominant component.
                    const expected = FACE_DIRS[f];
                    const maxComp = ['x', 'y', 'z'].reduce((a, k) =>
                        Math.abs((n as any)[k]) > Math.abs((n as any)[a]) ? k : a, 'x');
                    expect(Math.sign((n as any)[maxComp])).toBe(Math.sign((expected as any)[maxComp]));
                });
            }
        }
    }
});

// Source-level regression: mesh.wgsl MUST contain the bug_hunt_48 swap_uv fix.
// Without it, faces {1, 2, 5} produce corners outside the merged rect.
describe('bug_hunt_48: mesh.wgsl source has swap_uv fix', () => {
    const src = readFileSync(join(SHADERS, 'mesh.wgsl'), 'utf8');

    it('declares swap_uv branch gated on faces {1, 2, 5}', () => {
        expect(src).toContain('swap_uv');
        expect(src).toContain('f == 1u');
        expect(src).toContain('f == 2u');
        expect(src).toContain('f == 5u');
    });

    it('swap branch assigns cell_u with w-extent on corners 2,3 (not 1,2)', () => {
        const idx = src.indexOf('if (swap_uv)');
        expect(idx).toBeGreaterThan(-1);
        const blockEnd = src.indexOf('}', idx);
        const block = src.substring(idx, blockEnd);
        expect(block).toContain('u0 + w - 1u');
        expect(block).not.toContain('u0 + h - 1u');
        expect(block).toContain('v0 + h - 1u');
        expect(block).not.toContain('v0 + w - 1u');
    });
});

// bug_hunt_49: AO sampling must use AO_OFFSETS directly (no projectOffset).
// AO_OFFSETS are cube positions in (x,y,z) space, same as lp_corner (which
// axisVoxelCoord returns in xyz). Old working mesher added them directly.
// Greedy refactor mistakenly wrapped them with projectOffset(axis, ...) →
// shuffled offset components → samples wrong cubes → AO reads garbage.
describe('bug_hunt_49: AO_OFFSETS sampled in xyz space (no projection)', () => {
    // bug_hunt_53: AO moved from mesh (baked per-vertex) to frag (per-fragment).
    // Source of AO sampling is now frag.wgsl, not mesh.wgsl.
    const src = readFileSync(join(SHADERS, 'frag.wgsl'), 'utf8');

    it('AO_OFFSETS read directly (no projectOffset wrapper)', () => {
        // Pattern: `AO_OFFSETS[base + Nu]` (direct array read, no projection).
        expect(src).toMatch(/AO_OFFSETS\[base \+ \du\]/);
    });

    it('projectOffset function not in frag AO path', () => {
        // The buggy form: projectOffset(axis, AO_OFFSETS[...])
        expect(src).not.toMatch(/projectOffset\(.*AO_OFFSETS/);
    });
});

// bug_hunt_49: UV must scale by rect (w, h) so atlas tiles per-block, then
// fract() in fragment shader (one tile per block). Old mesher used FACE_UV
// (0..1 range) which stretched across the whole merged rect.
describe('bug_hunt_49: UV scaled by rect (w, h)', () => {
    const src = readFileSync(join(SHADERS, 'mesh.wgsl'), 'utf8');

    it('emits UV with w-extent on rect-u corner (non-swap) / rect-v corner (swap)', () => {
        // New form uses rect-extent (w, h) and assigns per swap_uv convention.
        expect(src).toMatch(/f32\(w\)|w\b.*uv/);
        expect(src).toMatch(/f32\(h\)|h\b.*uv/);
    });

    it('no longer samples FACE_UV const table in main', () => {
        // FACE_UV array is dead (was single-voxel-range 0..1).
        // Check the specific pattern that was the bug: `let uv = FACE_UV[f * 4u + c];`
        expect(src).not.toMatch(/let uv = FACE_UV\[f \* 4u \+ c\]/);
    });
});

describe('bug_hunt_49: frag.wgsl takes fract(uv) for per-block tiling', () => {
    const src = readFileSync(join(SHADERS, 'frag.wgsl'), 'utf8');

    it('applies fract() to in.uv before atlasUV()', () => {
        // Pattern: atlasUV(fract(...), tile) or `let uv = fract(in.uv); atlasUV(uv, tile)`.
        expect(src).toMatch(/fract\([^)]*in\.uv[^)]*\)/);
    });
});

// bug_hunt_50: packed_uv_face u8 (max 1.0) wraps greedy-mesh UV-w (>1.0) via
// &0xFFu. Result: UV always ~1.0 regardless of rect width → atlas sample
// stretches one tile across whole rect. Fix: bump to u16 (max 256, supports
// rects up to 256 cells wide — way past CHUNK_DIM=16). Move face/ao/blockId
// bits out of packed_uv_face, into the `light` field's upper bits (skylight
// only uses low 4 bits, leaves 28 bits free).
describe('bug_hunt_50: packed_uv_face uses u16 UV (max 256), not u8 (max 1.0)', () => {
    const meshSrc = readFileSync(join(SHADERS, 'mesh.wgsl'), 'utf8');
    const vertSrc = readFileSync(join(SHADERS, 'vert.wgsl'), 'utf8');

    it('mesh.wgsl packs UV with * 256.0 and & 0xFFFFu (u16, not u8)', () => {
        // u16 = 0xFFFF mask. Scale factor 256 (one atlas tile per UV-unit).
        expect(meshSrc).toMatch(/uv\.x\s*\*\s*256\.0/);
        expect(meshSrc).toMatch(/uv\.y\s*\*\s*256\.0/);
        expect(meshSrc).toMatch(/0xFFFFu/);
        // Old u8 packing (the bug) must be gone:
        expect(meshSrc).not.toMatch(/uv\.x\s*\*\s*255\.0/);
        expect(meshSrc).not.toMatch(/uv\.y\s*\*\s*255\.0/);
    });

    it('mesh.wgsl moves face/blockId out of packed_uv_face into light field', () => {
        // bug_hunt_53: ao removed (computed per-frag). New light layout:
        //   sky:4 | face:3 | blockId:8 | reserved:17
        // Require the NEW light-field shifts: face<<4u, blockId<<7u.
        expect(meshSrc).toMatch(/face.*<<\s*4u/);
        expect(meshSrc).toMatch(/blockId.*<<\s*7u/);
        // Old face/ao/blockId shifts in packed_uv_face MUST be gone:
        expect(meshSrc).not.toMatch(/<<\s*19u/);
        expect(meshSrc).not.toMatch(/<<\s*24u/);
        // bug_hunt_53: ao no longer packed into light:
        expect(meshSrc).not.toMatch(/ao.*<<\s*7u/);
    });

    it('vert.wgsl unpacks UV with / 256.0 from u16 (not / 255.0 from u8)', () => {
        expect(vertSrc).toMatch(/\/\s*256\.0/);
        expect(vertSrc).not.toMatch(/\/\s*255\.0/);
        // 16-bit mask shift for v-component:
        expect(vertSrc).toMatch(/>>\s*16u/);
        expect(vertSrc).toMatch(/0xFFFFu/);
    });

    it('vert.wgsl reads face/blockId from light field (no ao, no packed_uv_face)', () => {
        // bug_hunt_53: ao removed from light layout.
        // Require the source pattern: read light field, shift by new bits.
        expect(vertSrc).toMatch(/face\s*=\s*.*>>\s*4u/);
        expect(vertSrc).toMatch(/blockId\s*=\s*.*>>\s*7u/);
        expect(vertSrc).not.toMatch(/ao\s*=\s*.*>>\s*7u/);
    });
});

// bug_hunt_53: per-fragment AO. AO computed per-pixel in frag using voxelArena.
// bug_hunt_54: chunkIdx moved from ChunkVertex field to @builtin(instance_index).
// DrawCmd.firstInstance carries chunkIdx; vert reads it, passes to frag.
describe('bug_hunt_53: per-fragment AO via voxelArenaRO + chunkIdx', () => {
    const meshSrc = readFileSync(join(SHADERS, 'mesh.wgsl'), 'utf8');
    const fragSrc = readFileSync(join(SHADERS, 'frag.wgsl'), 'utf8');
    const vertSrc = readFileSync(join(SHADERS, 'vert.wgsl'), 'utf8');
    const commonSrc = readFileSync(join(SHADERS, 'common.wgsl'), 'utf8');
    const finalizeSrc = readFileSync(join(SHADERS, 'finalize.wgsl'), 'utf8');

    it('mesh.wgsl no longer bakes AO into packed_uv_face (drops ao from light field)', () => {
        // Old layout: light = sky:4 | face:3 | ao:4 | blockId:8
        // New layout: light = sky:4 | face:3 | blockId:8 (ao removed, computed in frag)
        expect(meshSrc).not.toMatch(/ao\s*&\s*0xFu.*<<\s*7u/);
        expect(meshSrc).not.toMatch(/<<\s*7u.*ao/);
    });

    it('common.wgsl: ChunkVertex struct 3 u32 (bug_hunt_55: pos packed u8)', () => {
        // bug_hunt_54: chunkIdx removed (5 u32). bug_hunt_55: x/y/z → packed_pos (3 u32).
        const start = commonSrc.indexOf('struct ChunkVertex');
        expect(start).toBeGreaterThan(-1);
        const end = commonSrc.indexOf('};', start);
        const structBody = commonSrc.substring(start, end);
        const fields = structBody.match(/^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*:\s*[a-z]/gm) || [];
        expect(fields.length).toBe(3);
    });

    it('common.wgsl: Ao_OFFSETS + FACE_DIR + cornerAO in common (shared mesh+frag)', () => {
        expect(commonSrc).toContain('AO_OFFSETS');
        expect(commonSrc).toContain('cornerAO');
    });

    it('common.wgsl: voxelArenaRO (read-only) declared for FRAGMENT stage', () => {
        expect(commonSrc).toMatch(/@group\(0\)\s*@binding\(13\)\s*var<storage,\s*read>\s*voxelArenaRO/);
    });

    it('common.wgsl: chunkTableRO (read-only) declared for FRAGMENT stage', () => {
        expect(commonSrc).toMatch(/@group\(0\)\s*@binding\(14\)\s*var<storage,\s*read>\s*chunkTableRO/);
    });

    it('frag.wgsl: per-fragment AO function samples voxelArenaRO via chunkIdx', () => {
        expect(fragSrc).toMatch(/chunkTableRO|voxelArenaRO/);
        expect(fragSrc).toContain('cornerAO');
    });

    it('vert.wgsl: receives chunkIdx via @builtin(instance_index)', () => {
        expect(vertSrc).toMatch(/@builtin\(instance_index\)/);
    });

    it('vert.wgsl: passes chunkIdx to frag via VsOut flat field', () => {
        expect(vertSrc).toMatch(/out\.chunkIdx\s*=/);
    });

    it('frag.wgsl: receives chunkIdx (flat) and uses it for AO lookup', () => {
        expect(fragSrc).toMatch(/in\.chunkIdx/);
    });

    it('finalize.wgsl: writes firstInstance = chunkIdx per DrawCmd', () => {
        // bug_hunt_54: DrawCmd.firstInstance carries chunkIdx. Was 0u, now
        // chunkIdx so vert shader can look up owning chunk in voxelArenaRO.
        expect(finalizeSrc).toMatch(/firstInstance\s*=\s*chunkIdx/);
    });

    it('mesh.wgsl: packVertex no longer takes chunkIdx parameter', () => {
        // bug_hunt_54: packVertex signature drops chunkIdx (passes via instance).
        const m = meshSrc.match(/fn packVertex\([^)]*\)/);
        expect(m).toBeTruthy();
        expect(m![0]).not.toContain('chunkIdx');
    });

    it('mesh.wgsl: packVertex call site no longer passes chunkIdx arg', () => {
        // Old call: packVertex(wpos, uv, f, blockId, chunkIdx)
        // New call: packVertex(wpos, uv, f, blockId)
        const m = meshSrc.match(/packVertex\([^)]+\)/g) || [];
        expect(m.length).toBeGreaterThan(0);
        for (const call of m) {
            if (call.startsWith('fn ')) { continue; }
            expect(call).not.toContain('chunkIdx');
        }
    });
});

// bug_hunt_55: position packed u8 chunk-local. Drops 3 × i32 (12B) → 1 u32
// (4B). ChunkVertex 20→12B → pool 10922 → RENDER_RADIUS 9→11.
describe('bug_hunt_55: position u8 chunk-local packing', () => {
    const meshSrc = readFileSync(join(SHADERS, 'mesh.wgsl'), 'utf8');
    const vertSrc = readFileSync(join(SHADERS, 'vert.wgsl'), 'utf8');
    const commonSrc = readFileSync(join(SHADERS, 'common.wgsl'), 'utf8');

    it('common.wgsl: ChunkVertex struct has packed_pos u32 (not separate x/y/z i32)', () => {
        const start = commonSrc.indexOf('struct ChunkVertex');
        expect(start).toBeGreaterThan(-1);
        const end = commonSrc.indexOf('};', start);
        const structBody = commonSrc.substring(start, end);
        expect(structBody).toContain('packed_pos');
        expect(structBody).not.toMatch(/^\s*x\s*:\s*i32/m);
        expect(structBody).not.toMatch(/^\s*y\s*:\s*i32/m);
        expect(structBody).not.toMatch(/^\s*z\s*:\s*i32/m);
        const fields = structBody.match(/^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*:\s*[a-z]/gm) || [];
        expect(fields.length).toBe(3);  // packed_pos, packed_uv_face, light
    });

    it('mesh.wgsl: packVertex writes x/y/z as u8 into packed_pos', () => {
        // Pattern: pack_pos = x | (y<<8) | (z<<16)
        expect(meshSrc).toMatch(/packed_pos\s*=/);
        expect(meshSrc).toMatch(/<<\s*8u/);
        expect(meshSrc).toMatch(/<<\s*16u/);
    });

    it('mesh.wgsl: packVertex writes chunk-local pos (worldBase subtracted before packing)', () => {
        // Packed u8 only holds 0..255, so vert pos must be chunk-local.
        // Mesh should subtract worldBase from world_pos before packing.
        expect(meshSrc).toMatch(/-.*worldBase|- worldBase|worldBase.*-/);
    });

    it('vert.wgsl: unpacks packed_pos u8 and adds back worldBase', () => {
        // Pattern: pack_pos & 0xFFu, (>>8u) & 0xFFu, (>>16u) & 0xFFu
        expect(vertSrc).toMatch(/packed_pos/);
        expect(vertSrc).toMatch(/&\s*0xFFu/);
        expect(vertSrc).toMatch(/>>\s*8u/);
        expect(vertSrc).toMatch(/>>\s*16u/);
    });

    it('vert.wgsl: looks up chunkTableRO for worldBase (chunkIdx via instance_index)', () => {
        // Reconstruct world position: chunkCoord * CHUNK_DIM + localPos.
        // chunkIdx from @builtin(instance_index). chunkTableRO binding visible to VERTEX.
        expect(vertSrc).toMatch(/chunkTableRO/);
        expect(vertSrc).toMatch(/coordX|coordY|coordZ/);
    });
});

// bug_hunt_73: AO_OFFSETS table must be in uniform [edge1, edge2, diagonal]
// order per corner. frag.wgsl's cornerAO(s1, s2, cc) treats s1/s2 as the two
// EDGE occluders (for the "if both sides solid → fully occluded" early-return)
// and cc as the diagonal. Old table had non-uniform intra-corner ordering →
// early-return fired on (diag, edge) pairs → wrong-position dark spots on
// asymmetric occlusion. Test re-derives the expected role of each occluder
// geometrically (compare tangent deltas to face-neighbor) and asserts each
// corner's k=2 slot holds the diagonal.
describe('bug_hunt_73: AO_OFFSETS uniform [edge, edge, diag] order', () => {
    const FACE_DIRS: Array<[number, number, number]> = [
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
    ];
    // Parse common.wgsl's AO_OFFSETS table into [number, number, number][72].
    const commonSrc = readFileSync(join(SHADERS, 'common.wgsl'), 'utf8');
    const m = commonSrc.match(/AO_OFFSETS\s*:\s*array<vec3<i32>,\s*72>\s*=\s*array<vec3<i32>,\s*72>\(([^;]+?)\);/s);
    expect(m).not.toBeNull();
    const body = m![1];
    const offs: Array<[number, number, number]> = [];
    for (const triple of body.matchAll(/vec3<i32>\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)/g)) {
        offs.push([parseInt(triple[1], 10), parseInt(triple[2], 10), parseInt(triple[3], 10)]);
    }
    expect(offs.length).toBe(72);

    // For each face/corner, classify each of the 3 occluders as edge vs diag.
    // Diagonal differs from face-neighbor (D, 0, 0) on BOTH tangent axes.
    for (let face = 0; face < 6; face++) {
        const D = FACE_DIRS[face];
        const axis = Math.floor(face / 2);
        const tangents = [0, 1, 2].filter(a => a !== axis);
        const neighbor = D;  // face-neighbor cube offset
        for (let c = 0; c < 4; c++) {
            it(`face ${face} corner ${c}: k=0 edge, k=1 edge, k=2 diagonal`, () => {
                const slots: Array<'edge' | 'diag'> = [];
                for (let k = 0; k < 3; k++) {
                    const o = offs[face * 12 + c * 3 + k];
                    const d_t1 = (o[tangents[0]] - neighbor[tangents[0]]) !== 0;
                    const d_t2 = (o[tangents[1]] - neighbor[tangents[1]]) !== 0;
                    slots.push(d_t1 && d_t2 ? 'diag' : 'edge');
                }
                expect(slots[0]).toBe('edge');
                expect(slots[1]).toBe('edge');
                expect(slots[2]).toBe('diag');
            });
        }
    }
});
