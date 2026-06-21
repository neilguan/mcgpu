// src/column.ts
// CC: IColumn + IHeightMap borrow.
// Per-XZ (per-chunk-column) data: vertical cube stack + heightmap of top-non-transparent-Y.
//
// CubicChunks' IColumn interface stores cubes per (cx, cz) and a heightmap
// tracking the topmost non-air Y (used for fast surface lookup + neighbor
// queries). We borrow the structural pattern: Map<"cx,cz", Column>, where
// Column.cubeHandles is Map<cy, chunkHandle>, and Column.heightmap is
// Int16Array(256) (one entry per (lx, lz) — 16*16=256).
//
// The heightmap is computed lazily by gpu.ts after a gen pass via a small
// compute shader OR by CPU readback of voxel data. For now (ponytail): the
// heightmap stays empty until the sky pass is implemented; the column just
// holds the cube stack for fast iteration (chunk_manager's per-XZ walk uses
// it to find neighbor Y-rings faster than the flat handle array).

export const HEIGHTMAP_SENTINEL = -32768;  // means "no top block"

export interface Column {
    cx: number;
    cz: number;
    // Map of cube Y coord -> chunk handle (index into chunkTable).
    cubeHandles: Map<number, number>;
    // Top non-air Y per (lx, lz). Length 256 = 16*16.
    // Index = lx + 16 * lz.
    heightmap: Int16Array;
}

export function makeColumn(cx: number, cz: number): Column {
    return {
        cx,
        cz,
        cubeHandles: new Map(),
        heightmap: new Int16Array(256).fill(HEIGHTMAP_SENTINEL),
    };
}

export function columnKey(cx: number, cz: number): string {
    return `${cx},${cz}`;
}

// Add a cube handle to the column.
export function columnAddCube(col: Column, cy: number, handle: number): void {
    col.cubeHandles.set(cy, handle);
}

// Remove a cube handle from the column (returns true if it existed).
export function columnRemoveCube(col: Column, cy: number): boolean {
    return col.cubeHandles.delete(cy);
}

// Get the cube handle at (cy) — returns undefined if not loaded.
export function columnGetCube(col: Column, cy: number): number | undefined {
    return col.cubeHandles.get(cy);
}

// Update the heightmap at (lx, lz) if `newY` is higher than the current entry
// (or the current entry is the sentinel). Used after a gen pass.
export function columnUpdateHeightmap(col: Column, lx: number, lz: number, newY: number): void {
    const idx = lx + 16 * lz;
    const cur = col.heightmap[idx];
    if (cur === HEIGHTMAP_SENTINEL || newY > cur) {
        col.heightmap[idx] = newY;
    }
}

// Read top-non-air Y at (lx, lz). Returns HEIGHTMAP_SENTINEL if unknown.
export function columnGetHeight(col: Column, lx: number, lz: number): number {
    return col.heightmap[lx + 16 * lz];
}

// Iterate loaded cubes in the column between [startY, endY] inclusive.
// Mirrors CubicChunks' IColumn.getLoadedCubes(startY, endY) iteration pattern.
export function* columnIterCubes(col: Column, startY: number, endY: number): Iterable<[number, number]> {
    const lo = Math.min(startY, endY);
    const hi = Math.max(startY, endY);
    for (const [cy, handle] of col.cubeHandles) {
        if (cy >= lo && cy <= hi) {
            yield [cy, handle];
        }
    }
}

// Has any loaded cube?
export function columnHasLoadedCubes(col: Column): boolean {
    return col.cubeHandles.size > 0;
}
