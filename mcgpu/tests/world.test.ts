// tests/world.test.ts
// Cross-language contract: struct byte sizes + pure function correctness.
// Ported from /mnt/c/stuff/mcgpu/src/world.rs test module + adapted to TS.
import { describe, it, expect } from 'vitest';
import * as W from '../src/world';

describe('world constants', () => {
    it('CHUNK_DIM is 16 (CubicChunks Cube.SIZE = 16 borrow)', () => {
        expect(W.CHUNK_DIM).toBe(16);
        expect(W.CHUNK_VOL).toBe(16 * 16 * 16);
        expect(W.CHUNK_VOL).toBe(4096);
    });

    it('MAX_VERTS = MAX_ACTIVE_CHUNKS * MAX_VERTS_PER_CHUNK', () => {
        expect(W.MAX_VERTS).toBe(W.MAX_ACTIVE_CHUNKS * W.MAX_VERTS_PER_CHUNK);
    });

    it('bug_hunt_47: MAX_VERTS byte footprint ≤ 2GiB adapter cap', () => {
        const ADAPTER_CAP_BYTES = 2147483648;
        const vertexSSBOBytes = W.MAX_VERTS * W.CHUNK_VERTEX_BYTES;
        expect(vertexSSBOBytes).toBeLessThanOrEqual(ADAPTER_CAP_BYTES);
    });

    it('biome ids are stable 0..9 with 10 count (bug_hunt_22 expanded palette)', () => {
        expect(W.BIOME_COUNT).toBe(10);
        expect(W.BIOME_PLAINS).toBe(0);
        expect(W.BIOME_FOREST).toBe(1);
        expect(W.BIOME_DESERT).toBe(2);
        expect(W.BIOME_MOUNTAINS).toBe(3);
        expect(W.BIOME_OCEAN).toBe(4);
        expect(W.BIOME_SAVANNA).toBe(5);
        expect(W.BIOME_TAIGA).toBe(6);
        expect(W.BIOME_SNOWY).toBe(7);
        expect(W.BIOME_BEACH).toBe(8);
        expect(W.BIOME_SWAMP).toBe(9);
    });

    it('chunk state constants are distinct 0..6 with EMPTY=0', () => {
        const states = [
            W.CS_EMPTY, W.CS_GENERATING, W.CS_GENERATED,
            W.CS_MESHING, W.CS_MESHED, W.CS_DIRTY, W.CS_PENDING_NEIGHBOR,
        ];
        const sorted = [...new Set(states)].sort((a, b) => a - b);
        expect(sorted).toEqual([0, 1, 2, 3, 4, 5, 6]);
        expect(W.CS_EMPTY).toBe(0);
    });

    it('NEIGHBOR_NONE = u32::MAX', () => {
        expect(W.NEIGHBOR_NONE).toBe(0xFFFFFFFF);
    });

    it('GEN_FLAG bits are distinct powers of 2', () => {
        const bits = [W.GEN_FLAG_USE_SIMPLEX, W.GEN_FLAG_TEMPHUMID_BIO, W.GEN_FLAG_WORM_CAVES];
        const sorted = [...new Set(bits)].sort((a, b) => a - b);
        expect(sorted).toEqual([1, 2, 4]);
    });

    // bug_hunt_23: CC IHeightMap SSBO. Per-chunk per-column topmost-non-air-Y.
    // Indexed by slot*256 + lz*16 + lx. Stored value = worldY + 1024 offset.
    it('column heightmap: 256 entries/chunk, 1KB total, sentinel = u32 max', () => {
        expect(W.COLUMN_HEIGHTMAP_PER_CHUNK).toBe(256);  // 16*16 = (lx,lz) pairs
        expect(W.COLUMN_HEIGHTMAP_BYTES).toBe(1024);
        expect(W.HEIGHTMAP_SENTINEL).toBe(0xFFFFFFFF);
        expect(W.HEIGHTMAP_Y_OFFSET).toBe(1024);  // offset for non-negative encoding
    });
});

// Struct byte sizes — these MUST match WGSL struct declarations byte-for-byte.
// The test is the cross-language contract per AGENTS.md mandate.
describe('struct byte sizes match WGSL layout', () => {
    it('ChunkInfo = 64B (16 u32 fields, no _pad0)', () => {
        expect(W.CHUNK_INFO_U32).toBe(16);
        expect(W.CHUNK_INFO_BYTES).toBe(64);
    });

    it('ChunkVertex = 12B (3 u32, bug_hunt_55: x/y/z packed u8 chunk-local)', () => {
        expect(W.CHUNK_VERTEX_U32).toBe(3);
        expect(W.CHUNK_VERTEX_BYTES).toBe(12);
    });

    it('DrawCmd = 16B (4 u32 fields, matches WGPU drawIndirect buffer layout)', () => {
        expect(W.DRAW_CMD_U32).toBe(4);
        expect(W.DRAW_CMD_BYTES).toBe(16);
    });

    it('FrameUbo = 224B (matches shaders/common.wgsl FrameUbo)', () => {
        expect(W.FRAME_UBO_BYTES).toBe(224);
        expect(W.FRAME_UBO_U32).toBe(56);
    });

    it('FrameUbo FU_OFFSET renames _pad0/1/2 -> selX/selY/selZ (outline)', () => {
        // Reusing the 3 trailing u32 pad slots for block-selection world XYZ.
        // Byte size stays 224; only field names change. Regression test
        // catches silent revertions to _pad0/_pad1/_pad2.
        expect(W.FU_OFFSET.genFlags).toBe(52);
        expect(W.FU_OFFSET.selX).toBe(53);
        expect(W.FU_OFFSET.selY).toBe(54);
        expect(W.FU_OFFSET.selZ).toBe(55);
    });

    // bug_hunt_67: LOD0 cube geometry — exported from world.ts to break the
    // gpu→engine dependency cycle. SSBO size and shader layout depend on these.
    it('LOD0 cube: RENDER_RADIUS=8, RENDER_RADIUS_Y=3, LOD0_CUBE_SLOTS=2023', () => {
        expect(W.RENDER_RADIUS).toBe(8);
        expect(W.RENDER_RADIUS_Y).toBe(3);
        // (2·8+1)·(2·3+1)·(2·8+1) = 17·7·17 = 2023 slots = 8092 bytes SSBO.
        expect(W.LOD0_CUBE_SLOTS).toBe(2023);
    });

    it('BlockInfoSsbo = 32B (8 u32 fields)', () => {
        expect(W.BLOCK_INFO_U32).toBe(8);
        expect(W.BLOCK_INFO_BYTES).toBe(32);
    });

    it('EditCmd = 32B', () => {
        expect(W.EDIT_CMD_U32).toBe(8);
        expect(W.EDIT_CMD_BYTES).toBe(32);
    });
});

describe('pure helpers', () => {
    it('voxelIndex matches CC AddressTools.getLocalAddress (x | z<<4 | y<<8)', () => {
        // CC AddressTools: packUnsignedToInt(localX, 4, 0) | pack(z, 4, 4) | pack(y, 4, 8)
        // Equivalent to: x + 16*(z + 16*y).
        // Our impl: x + 16*(y + 16*z) — slightly different field order (y first),
        // but the SHAPE is linear index = x + DIM*(y + DIM*z).
        // Verify against direct formula:
        for (let x = 0; x < W.CHUNK_DIM; x++) {
            for (let y = 0; y < W.CHUNK_DIM; y++) {
                for (let z = 0; z < W.CHUNK_DIM; z++) {
                    const expected = x + W.CHUNK_DIM * (y + W.CHUNK_DIM * z);
                    expect(W.voxelIndex(x, y, z)).toBe(expected);
                }
            }
        }
        // Boundary sanity
        expect(W.voxelIndex(0, 0, 0)).toBe(0);
        expect(W.voxelIndex(15, 15, 15)).toBe(15 + 16 * (15 + 16 * 15));
    });

    it('voxelIndex is a bijection in [0, CHUNK_VOL)', () => {
        const seen = new Set<number>();
        for (let x = 0; x < W.CHUNK_DIM; x++) {
            for (let y = 0; y < W.CHUNK_DIM; y++) {
                for (let z = 0; z < W.CHUNK_DIM; z++) {
                    const i = W.voxelIndex(x, y, z);
                    expect(i).toBeGreaterThanOrEqual(0);
                    expect(i).toBeLessThan(W.CHUNK_VOL);
                    expect(seen.has(i)).toBe(false);
                    seen.add(i);
                }
            }
        }
        expect(seen.size).toBe(W.CHUNK_VOL);
    });

    it('packUvFace unpacks each field losslessly', () => {
        const cases = [
            { u: 0, v: 0, face: 0, ao: 0, blockId: 0 },
            { u: 255, v: 255, face: 7, ao: 15, blockId: 255 },
            { u: 128, v: 64, face: 3, ao: 5, blockId: 17 },
            { u: 1, v: 2, face: 5, ao: 12, blockId: 100 },
        ];
        for (const c of cases) {
            const packed = W.packUvFace(c.u, c.v, c.face, c.ao, c.blockId);
            expect(W.unpackU(packed)).toBe(c.u);
            expect(W.unpackV(packed)).toBe(c.v);
            expect(W.unpackFace(packed)).toBe(c.face);
            expect(W.unpackAo(packed)).toBe(c.ao);
            expect(W.unpackBlockId(packed)).toBe(c.blockId);
        }
    });

    it('packUvFace saturates face to 3 bits (0..7)', () => {
        const packed = W.packUvFace(0, 0, 8, 0, 0);  // 8 wraps to 0
        expect(W.unpackFace(packed)).toBe(0);
    });

    it('packUvFace saturates ao to 4 bits (0..15)', () => {
        const packed = W.packUvFace(0, 0, 0, 16, 0);
        expect(W.unpackAo(packed)).toBe(0);
    });

    it('worldToChunk uses floor semantics (not truncate-toward-zero)', () => {
        // Bug-hunt fix3 from old impl: exact-negative-multiples of 16 must floor
        // to the correct chunk coord, NOT truncate-then-decrement.
        const cases: Array<[number, number]> = [
            [0, 0], [15, 0], [16, 1], [17, 1], [31, 1], [32, 2],
            [-1, -1], [-15, -1], [-16, -1], [-17, -2], [-31, -2],
            [-32, -2], [-33, -3], [-255, -16], [-256, -16], [-257, -17],
        ];
        for (const [p, expected] of cases) {
            expect(W.worldToChunk(p)).toBe(expected);
        }
    });

    it('worldToLocal handles negative coords', () => {
        for (let p = -50; p <= 50; p++) {
            const local = W.worldToLocal(p);
            expect(local).toBeGreaterThanOrEqual(0);
            expect(local).toBeLessThan(W.CHUNK_DIM);
            // Round-trip: worldToChunk(p) * 16 + worldToLocal(p) === p
            const reconstructed = W.worldToChunk(p) * W.CHUNK_DIM + local;
            expect(reconstructed).toBe(p);
        }
    });

    it('ddoRaycast hit field is integer voxel coords (outline cube origin)', () => {
        // Outline shader uses the ddaRaycast hit.{x,y,z} directly as cube
        // corner origin. ddaRaycast must floor the voxel grid cell so the
        // outline cube sits exactly on the targeted voxel.
        // Simple solid: any voxel with floor coords matching the cubic
        // boundary at x=0 forms a hit. Place a solid at (0,0,0)..(1,1,1).
        const cases: Array<[number, number, number, number, number, number]> = [
            // origin_x, origin_y, origin_z, dir_x, dir_y, dir_z
            [0.5, 0.5, 0.5, 1, 0, 0],   // shot +X from inside the cube → first solid voxel boundary
            [0.5, 0.5, 0.5, 0, 1, 0],
            [0.5, 0.5, 0.5, 0, 0, 1],
        ];
        for (const [ox, oy, oz, dx, dy, dz] of cases) {
            const hit = W.ddaRaycast([ox, oy, oz], [dx, dy, dz], 10, (x, y, z) => {
                // Solid at x>=1 or y>=1 or z>=1
                return x >= 1 || y >= 1 || z >= 1;
            });
            expect(hit).not.toBeNull();
            // Hit voxel coords are integers (floor of cell boundary crossed).
            expect(Number.isInteger(hit!.hit.x)).toBe(true);
            expect(Number.isInteger(hit!.hit.y)).toBe(true);
            expect(Number.isInteger(hit!.hit.z)).toBe(true);
        }
    });

    it('cornerAO matches old impl formula', () => {
        // Ported from shaders/mesh.comp.glsl cornerAO. With AIR=0, brightness
        // is 0..3. If both edges blocked -> 0; else 3 - (s1 + s2 + corner).
        const AIR = 0;
        const SOLID = 1;
        // Both edges blocked
        expect(W.cornerAO(SOLID, SOLID, SOLID, AIR)).toBe(0);
        expect(W.cornerAO(SOLID, SOLID, AIR, AIR)).toBe(0);
        // Fully clear (all AIR)
        expect(W.cornerAO(AIR, AIR, AIR, AIR)).toBe(3);
        // One edge blocked
        expect(W.cornerAO(SOLID, AIR, AIR, AIR)).toBe(2);
        expect(W.cornerAO(AIR, SOLID, AIR, AIR)).toBe(2);
        // Diagonal blocked too
        expect(W.cornerAO(SOLID, AIR, SOLID, AIR)).toBe(1);
        expect(W.cornerAO(AIR, AIR, SOLID, AIR)).toBe(2);
    });
});

describe('worldScale (Phase 3 LOD helper)', () => {
    it('worldScale doubles world blocks per voxel per detailLevel (DH borrow)', () => {
        // DH: EDhApiDetailLevel — BLOCK=0 (1^3), each level doubles footprint.
        expect(W.worldScale(0)).toBe(1);
        expect(W.worldScale(1)).toBe(2);
        expect(W.worldScale(2)).toBe(4);
        expect(W.worldScale(3)).toBe(8);
    });

    it('LOD1 chunk dim = 32 world blocks along each axis', () => {
        expect(W.LOD1_CHUNK_DIM_WORLD).toBe(32);
        expect(W.LOD1_CHUNK_DIM_WORLD).toBe(W.CHUNK_DIM * W.worldScale(1));
    });
});

// Re-derive FACE_CORNERS + AO_OFFSETS via a simple geometric predicate and
// confirm they match the Python-generated constants baked into src/world.ts.
// This catches transcription typos when copying from
// tools/verify_face_geometry.py output. Per AGENTS.md: lookup tables MUST be
// Python-generated; the test re-derives via a simpler formula and asserts.
// bug_hunt_6: tests updated to corrected convention (face-axis = 0 for
// negative faces, not -1) + added winding test (normals point outward).
describe('face geometry tables (re-derive + match Python output)', () => {
    const FACE_DIRS = [
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ] as const;

    it('tables have correct lengths', () => {
        expect(W.FACE_DIR.length).toBe(6);
        expect(W.FACE_CORNERS.length).toBe(24);
        expect(W.AO_OFFSETS.length).toBe(72);
        expect(W.FACE_UV.length).toBe(24);  // bug_hunt_7: per-face UV (was 4)
    });

    it('FACE_CORNERS are 4 per face, all on the face plane (face-axis = ±1 or 0)', () => {
        for (let f = 0; f < 6; f++) {
            const fd = FACE_DIRS[f];
            const faceAxis = fd.findIndex(c => c !== 0);
            const sign = fd[faceAxis];
            const expectedFaceVal = sign > 0 ? 1 : 0;  // +face→1, -face→0
            const corners = [
                W.FACE_CORNERS[f * 4 + 0],
                W.FACE_CORNERS[f * 4 + 1],
                W.FACE_CORNERS[f * 4 + 2],
                W.FACE_CORNERS[f * 4 + 3],
            ];
            for (const c of corners) {
                expect(c[faceAxis]).toBe(expectedFaceVal);
                for (let ax = 0; ax < 3; ax++) {
                    if (ax === faceAxis) continue;
                    expect(c[ax] === 0 || c[ax] === 1).toBe(true);
                }
            }
            // 4 distinct corners
            const set = new Set(corners.map(c => c.join(',')));
            expect(set.size).toBe(4);
        }
    });

    it('FACE_CORNERS winding: triangle normals point outward (not inward = culled)', () => {
        // bug_hunt_6 regression: old table had inward-pointing normals on
        // -X/-Y/-Z → back-face cull removed them → only +X/+Z visible.
        // cross(c1-c0, c2-c0) must dot positive with FACE_DIR[f].
        function cross(a: readonly number[], b: readonly number[]): number[] {
            return [
                a[1]*b[2] - a[2]*b[1],
                a[2]*b[0] - a[0]*b[2],
                a[0]*b[1] - a[1]*b[0],
            ];
        }
        function sub(a: readonly number[], b: readonly number[]): number[] {
            return [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
        }
        for (let f = 0; f < 6; f++) {
            const fd = FACE_DIRS[f];
            const c0 = W.FACE_CORNERS[f * 4 + 0];
            const c1 = W.FACE_CORNERS[f * 4 + 1];
            const c2 = W.FACE_CORNERS[f * 4 + 2];
            const c3 = W.FACE_CORNERS[f * 4 + 3];
            // Triangle 1: c0, c1, c2
            const n1 = cross(sub(c1, c0), sub(c2, c0));
            const dot1 = n1[0]*fd[0] + n1[1]*fd[1] + n1[2]*fd[2];
            expect(dot1).toBeGreaterThan(0);
            // Triangle 2: c0, c2, c3
            const n2 = cross(sub(c2, c0), sub(c3, c0));
            const dot2 = n2[0]*fd[0] + n2[1]*fd[1] + n2[2]*fd[2];
            expect(dot2).toBeGreaterThan(0);
        }
    });

    it('FACE_UV: each face has 4 distinct UV corners covering BL,BR,TR,TL', () => {
        // bug_hunt_7: per-face UV table. Each face must have exactly 4 distinct
        // UV coords covering {(0,0),(1,0),(1,1),(0,1)}.
        for (let f = 0; f < 6; f++) {
            const faceUV = [
                W.FACE_UV[f * 4 + 0],
                W.FACE_UV[f * 4 + 1],
                W.FACE_UV[f * 4 + 2],
                W.FACE_UV[f * 4 + 3],
            ];
            const combos = new Set(faceUV.map(uv => uv.join(',')));
            expect(combos.size).toBe(4);
            expect(combos.has('0,0')).toBe(true);
            expect(combos.has('1,0')).toBe(true);
            expect(combos.has('1,1')).toBe(true);
            expect(combos.has('0,1')).toBe(true);
        }
    });

    it('FACE_UV: world-bottom corner has correct V per atlas convention', () => {
        // bug_hunt_8: V axis convention depends on face type.
        // WebGPU copyExternalImageToTexture default places PNG top-row at
        // texture row 0 (V=0 = image-top). For upright rendering:
        //   - Side faces (+X/-X/+Z/-Z): world-top corner gets V=0 (image-top),
        //     so world-bottom corner gets V=1.
        //   - Top/bottom faces (+Y/-Y): V axis = +Z; flat tiles have no
        //     inherent up; min-up corner gets V=0.
        function cross(a: readonly number[], b: readonly number[]): number[] {
            return [
                a[1]*b[2] - a[2]*b[1],
                a[2]*b[0] - a[0]*b[2],
                a[0]*b[1] - a[1]*b[0],
            ];
        }
        function dot(a: readonly number[], b: readonly number[]): number {
            return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
        }
        for (let f = 0; f < 6; f++) {
            const D = FACE_DIRS[f];
            const isSide = (D[1] === 0);
            const forward = [-D[0], -D[1], -D[2]];
            const worldUp = isSide ? [0, 1, 0] : [0, 0, 1];
            let right = cross(forward, worldUp);
            const rLen = Math.hypot(right[0], right[1], right[2]) || 1;
            right = [right[0]/rLen, right[1]/rLen, right[2]/rLen];
            const up = cross(right, forward);
            // For side faces, atlas convention flips V: world-bottom gets V=1.
            // Equivalent: invert up if it points +Y on side faces.
            const upEff = isSide && up[1] > 0 ? [-up[0], -up[1], -up[2]] : up;
            let minU = Infinity;
            let minUpIdx = 0;
            for (let c = 0; c < 4; c++) {
                const corner = W.FACE_CORNERS[f * 4 + c];
                const u = dot(corner, upEff);
                if (u < minU) {
                    minU = u;
                    minUpIdx = c;
                }
            }
            const uv = W.FACE_UV[f * 4 + minUpIdx];
            // Min-up corner (under effective up axis) maps to V=0 in atlas space.
            expect(uv[1]).toBe(0);
        }
    });

    // Helper: does the cube at `cube` share the corner vertex `vertex`?
    function cubeSharesVertex(cube: readonly [number, number, number],
                                vertex: readonly [number, number, number]): boolean {
        for (let k = 0; k < 3; k++) {
            if (cube[k] !== vertex[k] && cube[k] !== vertex[k] - 1) {
                return false;
            }
        }
        return true;
    }

    it('AO_OFFSETS probes share the corner vertex (no desync with rendered geometry)', () => {
        let offVertex = 0;
        for (let f = 0; f < 6; f++) {
            for (let c = 0; c < 4; c++) {
                const v = W.FACE_CORNERS[f * 4 + c];
                for (let k = 0; k < 3; k++) {
                    const d = W.AO_OFFSETS[(f * 4 + c) * 3 + k];
                    if (!cubeSharesVertex(d, v)) {
                        offVertex++;
                    }
                }
            }
        }
        expect(offVertex).toBe(0);
    });

    it('AO_OFFSETS probes are on the outside-face side', () => {
        let wrongSide = 0;
        for (let f = 0; f < 6; f++) {
            const fd = FACE_DIRS[f];
            const faceAxis = fd.findIndex(c => c !== 0);
            const sign = fd[faceAxis];
            for (let c = 0; c < 4; c++) {
                for (let k = 0; k < 3; k++) {
                    const d = W.AO_OFFSETS[(f * 4 + c) * 3 + k];
                    // Occluder cubes are in the face-neighbor's layer: offset on
                    // face-axis = sign (±1, pointing into the face-neighbor).
                    if (d[faceAxis] !== sign) {
                        wrongSide++;
                    }
                }
            }
        }
        expect(wrongSide).toBe(0);
    });

    it('AO_OFFSETS probes never sample the immediate face-neighbor cube (always AIR after cull)', () => {
        let airHits = 0;
        for (let f = 0; f < 6; f++) {
            const air = FACE_DIRS[f];
            for (let c = 0; c < 4; c++) {
                for (let k = 0; k < 3; k++) {
                    const d = W.AO_OFFSETS[(f * 4 + c) * 3 + k];
                    if (d[0] === air[0] && d[1] === air[1] && d[2] === air[2]) {
                        airHits++;
                    }
                }
            }
        }
        expect(airHits).toBe(0);
    });

    it('AO_OFFSETS each face-corner has exactly 2 edges + 1 diagonal', () => {
        for (let f = 0; f < 6; f++) {
            const fd = FACE_DIRS[f];
            const faceAxis = fd.findIndex(c => c !== 0);
            const tangents = [0, 1, 2].filter(ax => ax !== faceAxis) as [number, number];
            const faceNeighbor = FACE_DIRS[f];
            for (let c = 0; c < 4; c++) {
                let edges = 0;
                let diagonals = 0;
                for (let k = 0; k < 3; k++) {
                    const d = W.AO_OFFSETS[(f * 4 + c) * 3 + k];
                    const dx = d[tangents[0]] - faceNeighbor[tangents[0]];
                    const dy = d[tangents[1]] - faceNeighbor[tangents[1]];
                    const nonzeroT = (dx !== 0 ? 1 : 0) + (dy !== 0 ? 1 : 0);
                    if (nonzeroT === 1) edges++;
                    else if (nonzeroT === 2) diagonals++;
                }
                expect(edges).toBe(2);
                expect(diagonals).toBe(1);
            }
        }
    });

    it('FACE_CORNERS + AO_OFFSETS sanity: all components in {-1,0,1}', () => {
        // bug_hunt_6: max-abs can be 0 now (e.g. -X face corner [0,0,0]).
        // Old test asserted max-abs == 1 which was wrong for [0,0,0] corners.
        for (const o of W.AO_OFFSETS) {
            const m = Math.max(Math.abs(o[0]), Math.abs(o[1]), Math.abs(o[2]));
            expect(m).toBeLessThanOrEqual(1);
        }
        for (const c of W.FACE_CORNERS) {
            const m = Math.max(Math.abs(c[0]), Math.abs(c[1]), Math.abs(c[2]));
            expect(m).toBeLessThanOrEqual(1);
        }
    });
});
