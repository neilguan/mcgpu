// tests/column.test.ts
// CC: IColumn + IHeightMap borrow correctness.
import { describe, it, expect } from 'vitest';
import * as Col from '../src/column';

describe('Column (CC IColumn borrow)', () => {
    it('makeColumn initializes empty heightmap and cube stack', () => {
        const col = Col.makeColumn(3, -5);
        expect(col.cx).toBe(3);
        expect(col.cz).toBe(-5);
        expect(col.cubeHandles.size).toBe(0);
        expect(col.heightmap.length).toBe(256);
        for (let i = 0; i < 256; i++) {
            expect(col.heightmap[i]).toBe(Col.HEIGHTMAP_SENTINEL);
        }
    });

    it('columnKey is consistent for same coords', () => {
        expect(Col.columnKey(0, 0)).toBe('0,0');
        expect(Col.columnKey(-3, 7)).toBe('-3,7');
        expect(Col.columnKey(-3, 7)).toBe(Col.columnKey(-3, 7));
    });

    it('add + get cube roundtrip', () => {
        const col = Col.makeColumn(0, 0);
        Col.columnAddCube(col, 5, 42);
        Col.columnAddCube(col, -3, 100);
        expect(col.cubeHandles.size).toBe(2);
        expect(Col.columnGetCube(col, 5)).toBe(42);
        expect(Col.columnGetCube(col, -3)).toBe(100);
        expect(Col.columnGetCube(col, 10)).toBeUndefined();
    });

    it('remove cube', () => {
        const col = Col.makeColumn(0, 0);
        Col.columnAddCube(col, 5, 42);
        expect(Col.columnRemoveCube(col, 5)).toBe(true);
        expect(Col.columnRemoveCube(col, 5)).toBe(false);
        expect(Col.columnGetCube(col, 5)).toBeUndefined();
    });

    it('hasLoadedCubes tracks cube stack', () => {
        const col = Col.makeColumn(0, 0);
        expect(Col.columnHasLoadedCubes(col)).toBe(false);
        Col.columnAddCube(col, 0, 1);
        expect(Col.columnHasLoadedCubes(col)).toBe(true);
        Col.columnRemoveCube(col, 0);
        expect(Col.columnHasLoadedCubes(col)).toBe(false);
    });

    it('heightmap starts at sentinel and only increases', () => {
        const col = Col.makeColumn(0, 0);
        // Initially sentinel.
        expect(Col.columnGetHeight(col, 5, 7)).toBe(Col.HEIGHTMAP_SENTINEL);
        // Update to 64.
        Col.columnUpdateHeightmap(col, 5, 7, 64);
        expect(Col.columnGetHeight(col, 5, 7)).toBe(64);
        // Lower Y does NOT overwrite (top-most wins).
        Col.columnUpdateHeightmap(col, 5, 7, 30);
        expect(Col.columnGetHeight(col, 5, 7)).toBe(64);
        // Higher Y does overwrite.
        Col.columnUpdateHeightmap(col, 5, 7, 80);
        expect(Col.columnGetHeight(col, 5, 7)).toBe(80);
    });

    it('heightmap is per-(lx,lz) — updates do not bleed across columns', () => {
        const a = Col.makeColumn(0, 0);
        const b = Col.makeColumn(0, 1);
        Col.columnUpdateHeightmap(a, 3, 4, 50);
        expect(Col.columnGetHeight(a, 3, 4)).toBe(50);
        expect(Col.columnGetHeight(b, 3, 4)).toBe(Col.HEIGHTMAP_SENTINEL);
    });

    it('iter Cubes between Y range yields only loaded cubes in range', () => {
        const col = Col.makeColumn(0, 0);
        Col.columnAddCube(col, -2, 1);
        Col.columnAddCube(col, 0, 2);
        Col.columnAddCube(col, 5, 3);
        Col.columnAddCube(col, 10, 4);

        const collected: Array<[number, number]> = [];
        for (const e of Col.columnIterCubes(col, 0, 5)) collected.push(e);
        expect(collected.length).toBe(2);
        // Y=0 and Y=5 in range; Y=-2 and Y=10 out.
        const ys = collected.map(e => e[0]).sort((a, b) => a - b);
        expect(ys).toEqual([0, 5]);
    });

    it('iter Cubes handles reversed Y range', () => {
        const col = Col.makeColumn(0, 0);
        Col.columnAddCube(col, 3, 100);
        Col.columnAddCube(col, 7, 200);
        const collected: Array<[number, number]> = [];
        for (const e of Col.columnIterCubes(col, 7, 3)) collected.push(e);  // reversed
        expect(collected.length).toBe(2);
    });
});
