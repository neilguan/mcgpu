// tests/raycast.test.ts
// ddaRaycast pure function tests. No GPU, no Engine — verify the algorithm.
import { describe, it, expect } from 'vitest';
import { ddaRaycast, BLOCK_AIR } from '../src/world';

describe('ddaRaycast', () => {
    // Helper: build a flat voxel grid from a 3D array of block ids.
    // isSolid callback reads from this map. Each entry: blocks[z][y][x] = id.
    function makeIsSolid(grid: Record<string, number>) {
        return (x: number, y: number, z: number): boolean => {
            const k = `${x},${y},${z}`;
            const v = grid[k];
            return v !== undefined && v !== BLOCK_AIR;
        };
    }

    it('hits the block immediately in front of origin (unit +X dir)', () => {
        // Camera at (0.5, 0.5, 0.5) (center of voxel 0,0,0, which is air).
        // Looking +X. A solid block at (1, 0, 0). Should hit it.
        const grid: Record<string, number> = { '1,0,0': 1 };
        const hit = ddaRaycast([0.5, 0.5, 0.5], [1, 0, 0], 6, makeIsSolid(grid));
        expect(hit).not.toBeNull();
        expect(hit!.hit).toEqual({ x: 1, y: 0, z: 0 });
        expect(hit!.prev).toEqual({ x: 0, y: 0, z: 0 });
    });

    it('hits a block 5 voxels away along +Z', () => {
        // Camera at origin looking +Z. Solid block 5 voxels out.
        const grid: Record<string, number> = { '0,0,5': 1 };
        const hit = ddaRaycast([0.5, 0.5, 0.5], [0, 0, 1], 6, makeIsSolid(grid));
        expect(hit).not.toBeNull();
        expect(hit!.hit).toEqual({ x: 0, y: 0, z: 5 });
        expect(hit!.prev).toEqual({ x: 0, y: 0, z: 4 });
    });

    it('returns null when no solid within reach', () => {
        const grid: Record<string, number> = { '0,0,10': 1 };  // beyond reach=6
        const hit = ddaRaycast([0.5, 0.5, 0.5], [0, 0, 1], 6, makeIsSolid(grid));
        expect(hit).toBeNull();
    });

    it('hits nearest block when multiple are along the ray', () => {
        const grid: Record<string, number> = { '0,0,3': 1, '0,0,5': 1 };
        const hit = ddaRaycast([0.5, 0.5, 0.5], [0, 0, 1], 6, makeIsSolid(grid));
        expect(hit!.hit).toEqual({ x: 0, y: 0, z: 3 });
    });

    it('handles negative direction (-X)', () => {
        const grid: Record<string, number> = { '-3,0,0': 1 };
        const hit = ddaRaycast([0.5, 0.5, 0.5], [-1, 0, 0], 6, makeIsSolid(grid));
        expect(hit).not.toBeNull();
        expect(hit!.hit).toEqual({ x: -3, y: 0, z: 0 });
        expect(hit!.prev).toEqual({ x: -2, y: 0, z: 0 });
    });

    it('handles 0-component axis (dir.y=0, vertical wall)', () => {
        // Ray purely along +X, dir.y=0. Should never step in Y.
        const grid: Record<string, number> = { '3,0,0': 1 };
        const hit = ddaRaycast([0.5, 0.5, 0.5], [1, 0, 0], 6, makeIsSolid(grid));
        expect(hit).not.toBeNull();
        expect(hit!.hit.y).toBe(0);  // never moved in Y
    });

    it('handles diagonal direction (1,1,0) normalized', () => {
        // Looking diagonally +X +Y. Should hit whichever comes first.
        const grid: Record<string, number> = { '2,2,0': 1 };
        const dir = [1/Math.sqrt(2), 1/Math.sqrt(2), 0];
        const hit = ddaRaycast([0.5, 0.5, 0.5], dir as [number,number,number], 6, makeIsSolid(grid));
        expect(hit).not.toBeNull();
        // Should hit (2,2,0) — both axes step together.
        expect(hit!.hit).toEqual({ x: 2, y: 2, z: 0 });
    });

    it('terminates within MAX_STEPS even with degenerate input', () => {
        // No solids, very long reach. Should iterate to MAX_STEPS=256 then bail.
        const hit = ddaRaycast([0.5, 0.5, 0.5], [1, 0, 0], 10000, () => false);
        expect(hit).toBeNull();
    });
});
