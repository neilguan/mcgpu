// src/engine.ts
// Frame loop. Per frame: allocate near chunks, build job lists, dispatch
// gen -> mesh -> finalize compute passes, then render pass with drawIndirect.
import * as W from './world';
import { RENDER_RADIUS, RENDER_RADIUS_Y } from './world';
import * as C from './camera';
import * as CM from './chunk_manager';
import * as G from './gpu';
// Phase 3 LOD: worldScale per detailLevel (DH: detailLevel naming).
// Each level N covers (1<<N)^3 world blocks per voxel. Level 0 = 1, level 1 = 2,
// level 2 = 4, etc. Shader mirrors this in gen.wgsl/mesh.wgsl/vert.wgsl.
export function worldScaleForDetailLevel(detailLevel: number): number {
    return 1 << detailLevel;
}

// Phase 3: should a chunk at LOD-relative offset (dx,dy,dz) be evicted?
// LOD0: evict if outside LOD0 cube (Chebyshev distance > cube radius).
// LOD1: evict if outside LOD1 cube. Donut-hole overlap is NOT an eviction
// trigger — skip-on-ANY render rule (buildActiveListSorted) skips the LOD1
// chunk once ANY of its 8 overlapping LOD0 chunks is MESHED, so eviction is
// redundant.
// bug_hunt_64: early donut-hole eviction carved a 1-chunk gap during LOD0
// cube Y crossings (new LOD0 chunk GENERATING while LOD1 fallback got freed).
export function shouldEvictLOD(dl: number, dx: number, dy: number, dz: number): boolean {
    if (dl === 0) {
        return Math.abs(dx) > RENDER_RADIUS
            || Math.abs(dy) > RENDER_RADIUS_Y
            || Math.abs(dz) > RENDER_RADIUS;
    }
    if (dl === 1) {
        return Math.abs(dx) > RENDER_RADIUS_LOD1
            || Math.abs(dy) > RENDER_RADIUS_Y_LOD1
            || Math.abs(dz) > RENDER_RADIUS_LOD1;
    }
    return true;
}

// Phase 3: donut hole — should LOD1 chunk at offset (dx,dy,dz) from LOD1 player
// chunk be allocated, or does it overlap the LOD0 cube (skip)?
// LOD0 cube covers ±(r * CHUNK_DIM) world blocks = ±128 for r=8.
// LOD1 chunk size = 32 world blocks; 128/32 = 4 LOD1 chunks per side.
// Y: LOD0 ry=3 covers ±48 world blocks; 48/32 = 1.5 → dy=1 still overlaps.
// Allocate only if any axis is OUTSIDE the LOD0 AABB overlap zone.
// Donut hole prevents inner LOD1 chunks from rendering as fallback while
// their LOD0 cube overlap chunks are still meshing (visible flicker at every
// LOD0 chunk crossing — coarse LOD1 surfaces blink through during LOD0 load).
// With donut hole, inner LOD1 chunks are never allocated → no fallback
// rendering, no flicker. Outer cube shape unchanged.
export function lod1InDonutHole(dx: number, dy: number, dz: number): boolean {
    // bug_hunt_63: off-by-one. LOD0 chunk coord ±r covers world ±((r+1)*16)
    // centers (chunk cx=+8 spans world 128..144). LOD1 chunk dx covers
    // dx*32..(dx+1)*32. We want to skip only LOD1 chunks FULLY inside LOD0
    // extent; chunks with partial overlap (filling 144..160 gap) must allocate.
    // Formula: skip dx if (dx+1)*32 ≤ (r+1)*16  →  dx ≤ ((r+1)*16 - 32) / 32
    // For r=8: (9*16 - 32)/32 = 112/32 = 3.5 → floor=3. Skip |dx| ≤ 3.
    //
    // Was: floor(r*16/32) = floor(128/32) = 4 → skipped dx=4 which fills the
    // 144..160 (16-block) empty ring.
    const LOD1_INNER_XZ = Math.floor(((RENDER_RADIUS + 1) * 16 - 32) / 32);
    const LOD1_INNER_Y  = Math.floor(((RENDER_RADIUS_Y + 1) * 16 - 32) / 32);
    return Math.abs(dx) <= LOD1_INNER_XZ
        && Math.abs(dz) <= LOD1_INNER_XZ
        && Math.abs(dy) <= LOD1_INNER_Y;
}

// Phase 3 LOD: LOD0 near-player + LOD1 outer ring (2:1 scale, detailLevel=1).
// LOD0 r=8 ry=3 = 17·7·17 = 2023 chunks (±128 blocks horiz).
// LOD1 r=15 ry=4 = 31·9·31 = 8649 chunks, each covers 32³ world (±480 blocks
// horiz ≈ 2.7x old r=11 = 176 blocks). Total 10672 ≤ MAX_ACTIVE_CHUNKS=10922.
// bug_hunt_67: RENDER_RADIUS/Y moved to world.ts to avoid gpu→engine cycle.
export { RENDER_RADIUS, RENDER_RADIUS_Y } from './world';
export const RENDER_RADIUS_LOD1 = 15;
export const RENDER_RADIUS_Y_LOD1 = 4;
export const LOD1_WORLD_SCALE = 2;  // 1 << detailLevel=1
// bug_hunt_62: LOD0 gen priority. While LOD0 has GENERATING backlog, LOD1 gen
// is fully blocked; once clear, LOD1 gets up to MAX_LOD1_PER_FRAME chunks/frame.
// Tunable — LOD1 covers 8x world volume per chunk, so 256/frame is plenty.
export const MAX_LOD1_GEN_PER_FRAME = 256;
export const MAX_LOD1_MESH_PER_FRAME = 256;
export const TECTONIC_BASE_SURFACE_WORLD = 0;
export const TECTONIC_SURFACE_HEADROOM = 100;
export const GEN_FLAGS_DEFAULT =
    W.GEN_FLAG_USE_SIMPLEX | W.GEN_FLAG_TEMPHUMID_BIO | W.GEN_FLAG_WORM_CAVES;
export const REACH = 6.0;

export interface PerfCounters {
    cpuFrameUs: number;
    allocUs: number;
    jobListUs: number;
    uploadUs: number;
    bindGroupUs: number;
    uboUs: number;
    encodeUs: number;
    submitUs: number;
    genChunks: number;
    meshChunks: number;
    activeChunks: number;
    drawCalls: number;
    drawVerts: number;
    // bug_hunt_62: per-LOD dispatched counts + caps. Diagnose LOD1 starving LOD0.
    genLOD0: number;
    genLOD1: number;
    genLOD1Cap: number;
    meshLOD0: number;
    meshLOD1: number;
    meshLOD1Cap: number;
    lod0GenPending: number;
    lod0MeshPending: number;
}

function emptyPerf(): PerfCounters {
    return {
        cpuFrameUs: 0, allocUs: 0, jobListUs: 0, uploadUs: 0,
        bindGroupUs: 0, uboUs: 0, encodeUs: 0, submitUs: 0,
        genChunks: 0, meshChunks: 0, activeChunks: 0,
        drawCalls: 0, drawVerts: 0,
        genLOD0: 0, genLOD1: 0, genLOD1Cap: 0,
        meshLOD0: 0, meshLOD1: 0, meshLOD1Cap: 0,
        lod0GenPending: 0, lod0MeshPending: 0,
    };
}

export class Engine {
    gpu: G.GpuResources;
    cm: CM.ChunkManager;
    camera: C.Camera;
    input: C.InputState;
    frameCounter = 0;
    depthTexture: GPUTexture | null = null;
    lastPlayerChunk: [number, number, number] = [0xFFFF, 0xFFFF, 0xFFFF];
    cpuVoxels: Map<number, Uint32Array> = new Map();
    pendingReadbacks: Set<number> = new Set();
    readonly MAX_INFLIGHT_READBACKS = 8;
    dirtyVoxels: Map<number, Uint32Array> = new Map();
    cpuHeightmaps: Map<number, Uint32Array> = new Map();
    pendingHeightmapReadbacks: Set<number> = new Set();
    readonly MAX_INFLIGHT_HEIGHTMAP_READBACKS = 16;
    playerSpawned = false;
    perf: PerfCounters = emptyPerf();
    // Chunk-gen throughput benchmark. cumGenChunks = chunks transitioned
    // GENERATING→GENERATED since benchStartMs. ponytail: CPU accumulators,
    // approximate (measures wall-clock backpressure from gen+mesh passes,
    // not pure GPU shader ms). Upgrade path: GPUQuerySet timestamp-query.
    cumGenChunks = 0;
    cumMeshChunks = 0;
    benchStartMs = 0;

    constructor(gpu: G.GpuResources, camera: C.Camera) {
        this.gpu = gpu;
        this.cm = new CM.ChunkManager();
        this.camera = camera;
        this.input = C.emptyInputState();
        this.benchStartMs = performance.now();
    }

    // Reset bench counters. Wire to KeyB in main.ts.
    resetBench(): void {
        this.benchStartMs = performance.now();
        this.cumGenChunks = 0;
        this.cumMeshChunks = 0;
    }

    // Throughput since last reset: chunks/sec for gen and mesh passes.
    benchReport(): { genPerSec: number; meshPerSec: number; elapsedMs: number; totalGen: number; totalMesh: number } {
        const elapsedMs = performance.now() - this.benchStartMs;
        if (elapsedMs <= 0) return { genPerSec: 0, meshPerSec: 0, elapsedMs: 0, totalGen: 0, totalMesh: 0 };
        const secs = elapsedMs / 1000;
        return {
            genPerSec: Math.round(this.cumGenChunks / secs),
            meshPerSec: Math.round(this.cumMeshChunks / secs),
            elapsedMs,
            totalGen: this.cumGenChunks,
            totalMesh: this.cumMeshChunks,
        };
    }

    scheduleReadback(handle: number): void {
        if (this.cpuVoxels.has(handle)) return;
        if (this.pendingReadbacks.size >= this.MAX_INFLIGHT_READBACKS) return;
        this.pendingReadbacks.add(handle);
        const dev = this.gpu.device;
        const bytes = W.CHUNK_VOL * 4;
        const staging = dev.createBuffer({
            size: bytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(this.gpu.voxelArena, handle * bytes, staging, 0, bytes);
        dev.queue.submit([enc.finish()]);
        staging.mapAsync(GPUMapMode.READ).then(() => {
            const view = staging.getMappedRange(0, bytes);
            const copy = new Uint32Array(view.slice(0));
            staging.unmap();
            staging.destroy();
            this.cpuVoxels.set(handle, copy);
            this.pendingReadbacks.delete(handle);
        }).catch((e) => {
            console.error(`[readback] h=${handle} failed:`, e);
            this.pendingReadbacks.delete(handle);
        });
    }

    ensureCpuVoxels(handle: number): Uint32Array | null {
        const v = this.cpuVoxels.get(handle);
        if (v) return v;
        this.scheduleReadback(handle);
        return null;
    }

    scheduleHeightmapReadback(handle: number): void {
        if (this.cpuHeightmaps.has(handle)) return;
        if (this.pendingHeightmapReadbacks.size >= this.MAX_INFLIGHT_HEIGHTMAP_READBACKS) return;
        this.pendingHeightmapReadbacks.add(handle);
        const dev = this.gpu.device;
        const bytes = W.COLUMN_HEIGHTMAP_BYTES;
        const staging = dev.createBuffer({
            size: bytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(this.gpu.columnHeightmaps, handle * bytes, staging, 0, bytes);
        dev.queue.submit([enc.finish()]);
        staging.mapAsync(GPUMapMode.READ).then(() => {
            const view = staging.getMappedRange(0, bytes);
            const copy = new Uint32Array(view.slice(0));
            staging.unmap();
            staging.destroy();
            this.cpuHeightmaps.set(handle, copy);
            this.pendingHeightmapReadbacks.delete(handle);
        }).catch((e) => {
            console.error(`[heightmap readback] h=${handle} failed:`, e);
            this.pendingHeightmapReadbacks.delete(handle);
        });
    }

    private writeVoxelChunk(handle: number): void {
        const vox = this.cpuVoxels.get(handle);
        if (!vox) return;
        this.dirtyVoxels.set(handle, vox);
        this.cm.markDirty(handle);
    }

    expectedChunkCount(): number {
        return (2 * RENDER_RADIUS + 1) * (2 * RENDER_RADIUS + 1) * (2 * RENDER_RADIUS_Y + 1);
    }

    spawnTargetInnerCore(): number {
        return 5 * 5 * 5;
    }

    countState(state: number): number {
        let n = 0;
        for (const [, h] of this.cm.coordToHandle) {
            if (this.cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state] === state) n++;
        }
        return n;
    }

    // bug_hunt_62: count chunks in GENERATING state per detailLevel (LOD0 backlog check).
    countPendingByLOD(detailLevel: number): number {
        let n = 0;
        for (const [, h] of this.cm.coordToHandle) {
            const b = h * W.CHUNK_INFO_U32;
            if (this.cm.chunks[b + W.CI_OFFSET.state] === W.CS_GENERATING
                && this.cm.chunks[b + W.CI_OFFSET.detailLevel] === detailLevel) n++;
        }
        return n;
    }

    // bug_hunt_62: count chunks in GENERATED/DIRTY state per detailLevel (mesh backlog check).
    countMeshingByLOD(detailLevel: number): number {
        let n = 0;
        for (const [, h] of this.cm.coordToHandle) {
            const b = h * W.CHUNK_INFO_U32;
            const s = this.cm.chunks[b + W.CI_OFFSET.state];
            if ((s === W.CS_GENERATED || s === W.CS_DIRTY)
                && this.cm.chunks[b + W.CI_OFFSET.detailLevel] === detailLevel) n++;
        }
        return n;
    }

    // bug_hunt_61: per-LOD chunk counts by state for F3 debug overlay.
    // Returns { dl0Gen, dl0Gened, dl0Meshed, dl0Dirty, dl1Gen, ... }
    countByLOD(): { dl0Pending: number; dl0Active: number; dl1Pending: number; dl1Active: number } {
        let dl0P = 0, dl0A = 0, dl1P = 0, dl1A = 0;
        for (const [, h] of this.cm.coordToHandle) {
            const s = this.cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state];
            const dl = this.cm.getDetailLevel(h);
            const pending = (s === W.CS_GENERATING || s === W.CS_GENERATED);
            const active = (s === W.CS_MESHED || s === W.CS_DIRTY || s === W.CS_MESHING);
            if (dl === 0) {
                if (pending) dl0P++;
                if (active)  dl0A++;
            } else if (dl === 1) {
                if (pending) dl1P++;
                if (active)  dl1A++;
            }
        }
        return { dl0Pending: dl0P, dl0Active: dl0A, dl1Pending: dl1P, dl1Active: dl1A };
    }

    // Allocate chunks within RENDER_RADIUS of the player's current chunk.
    // Evicts any chunk outside the render cube. Runs once per chunk crossing.
    maybeAllocateNearbyChunks(): void {
        const pcx = W.worldToChunk(this.camera.pos[0]);
        const pcy = W.worldToChunk(this.camera.pos[1]);
        const pcz = W.worldToChunk(this.camera.pos[2]);
        // bug_hunt_76 + bug_hunt_80: lastPlayerChunk stores the LOD0 cube
        // anchor (= pcy post-spawn) so buildLod0CubeMeshed + writeFrameUbo
        // see the same Y the allocator used.
        // bug_hunt_81: removed all `TECTONIC_BASE_SURFACE_WORLD`-derived Y
        // anchoring. Prior art:
        //   - sea-anchor `min(pcy, seaY)` (bug_hunt_78): locked LOD0 cube at
        //     y∈[-48,64) → "63-64 bug" + "above 64 always LOD1" (rays had no
        //     LOD0 to hit).
        //   - quantized `floor((pcy+rY)/(2rY+1))*(2rY+1)` (bug_hunt_79): step
        //     boundaries at pcy=4/11/... visibly unloaded whole cube at once.
        //   - LOD1 cube Y anchored to sea with ±rY1 chunks = ±128 world Y:
        //     flying above y≈128 left player vertically outside LOD1 cube →
        //     "above 112 unloads chunks" (lpcy>4 evicted, no LOD1 → top of
        //     LOD0 cube visibly sheared off where LOD1 was the only filler).
        // Final form: BOTH cube anchors follow player Y. No TECTONIC sea-
        // anchor anywhere in chunk allocation. Same Y crossings re-stream one
        // row (per LOD); same churn X/Z always had. Pre-spawn still uses seaY
        // so cube covers spawn area before player Y is set.
        const seaChunkYEarly = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        const anchorYEarly = this.playerSpawned ? pcy : seaChunkYEarly;

        if (pcx === this.lastPlayerChunk[0]
            && anchorYEarly === this.lastPlayerChunk[1]
            && pcz === this.lastPlayerChunk[2]) return;

        this.lastPlayerChunk = [pcx, anchorYEarly, pcz];

        const r = RENDER_RADIUS;
        const rY = RENDER_RADIUS_Y;
        const lodScale = LOD1_WORLD_SCALE;
        // LOD1 player chunk coord (each LOD1 chunk = 32 blocks along axis).
        const lpcx = Math.floor(this.camera.pos[0] / (W.CHUNK_DIM * lodScale));
        const lpcz = Math.floor(this.camera.pos[2] / (W.CHUNK_DIM * lodScale));
        const r1 = RENDER_RADIUS_LOD1;
        const rY1 = RENDER_RADIUS_Y_LOD1;
        // bug_hunt_81: LOD1 cube Y anchor = lpcy (player LOD1 Y, NOT sea).
        // Prior sea-anchor (anchorY1=0) capped LOD1 cube at world y∈[-128,
        // 160) — flying above ~112 visibly unloaded LOD1 (no fallback above
        // cube). Player-follow keeps LOD1 covering the player at any Y.
        // Cube Y membership now uses delta from lpcy (matches LOD0 pattern).
        const seaChunkY = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        const anchorY = this.playerSpawned ? pcy : seaChunkY;
        const anchorY1 = this.playerSpawned
            ? Math.floor(this.camera.pos[1] / (W.CHUNK_DIM * lodScale))
            : Math.floor(TECTONIC_BASE_SURFACE_WORLD / (W.CHUNK_DIM * lodScale));
        const quiet = new URLSearchParams(location.search).has('quiet');

        // Evict: free every allocated chunk outside its LOD's cube.
        // bug_hunt_59: also evict LOD1 chunks now in donut hole (moved into
        // overlap with LOD0 after player crossed).
        let freed = 0;
        const toFree: Array<{x: number; y: number; z: number; dl: number}> = [];
        for (const [key] of this.cm.coordToHandle) {
            // bug_hunt_57: key = `${dl}:${cx},${cy},${cz}`.
            const dlColon = key.indexOf(':');
            const dl = parseInt(key.slice(0, dlColon), 10);
            const rest = key.slice(dlColon + 1);
            const parts = rest.split(',');
            const cx = parseInt(parts[0], 10);
            const cy = parseInt(parts[1], 10);
            const cz = parseInt(parts[2], 10);
            // bug_hunt_57: offset is relative to the chunk's LOD player center.
            // LOD0 cube centered on pcx/pcz/pcy. LOD1 cube centered on lpcx/lpcz/anchorY1.
            const ecx = dl === 0 ? (cx - pcx) : (cx - lpcx);
            const ecy = dl === 0 ? (cy - anchorY) : (cy - anchorY1);
            const ecz = dl === 0 ? (cz - pcz) : (cz - lpcz);
            if (shouldEvictLOD(dl, ecx, ecy, ecz)) {
                toFree.push({x: cx, y: cy, z: cz, dl});
            }
        }
        for (const c of toFree) {
            if (this.cm.free({x: c.x, y: c.y, z: c.z}, c.dl)) freed++;
        }

        // Drop stale mirrors for freed chunks.
        const live = new Set<number>();
        for (const h of this.cm.coordToHandle.values()) live.add(h);
        for (const h of [...this.cpuVoxels.keys()])      if (!live.has(h)) this.cpuVoxels.delete(h);
        for (const h of [...this.cpuHeightmaps.keys()])  if (!live.has(h)) this.cpuHeightmaps.delete(h);
        for (const h of [...this.dirtyVoxels.keys()])    if (!live.has(h)) this.dirtyVoxels.delete(h);

        // Allocate new chunks within LOD0 cube.
        let alloced = 0;
        for (let dz = -r; dz <= r; dz++) {
            for (let dx = -r; dx <= r; dx++) {
                for (let dy = -rY; dy <= rY; dy++) {
                    const h = this.cm.allocate(
                        { x: pcx + dx, y: anchorY + dy, z: pcz + dz },
                        0, W.BIOME_PLAINS
                    );
                    if (h !== null) alloced++;
                }
            }
        }
        // LOD1 outer cube at detailLevel=1, LOD1 chunk coords centered on lpcx/lpcz.
        // Cube shape (Chebyshev eviction) preserved. Donut hole skips inner LOD1
        // chunks that overlap LOD0 cube — prevents fallback-render flicker while
        // their LOD0 overlap chunks are mid-meshing during boundary crossings.
        for (let dz = -r1; dz <= r1; dz++) {
            for (let dx = -r1; dx <= r1; dx++) {
                for (let dy = -rY1; dy <= rY1; dy++) {
                    if (lod1InDonutHole(dx, dy, dz)) continue;
                    const h = this.cm.allocate(
                        { x: lpcx + dx, y: anchorY1 + dy, z: lpcz + dz },
                        1, W.BIOME_PLAINS
                    );
                    if (h !== null) alloced++;
                }
            }
        }

        if (!quiet) {
            console.log(
                `[chunk-cross] player=${pcx},${pcy},${pcz} ` +
                `anchorY=${anchorY} freed=${freed} alloced=${alloced} ` +
                `final=${this.cm.coordToHandle.size}`);
        }
    }

    renderFrame(): void {
        const { gpu, cm, camera } = this;
        const device = gpu.device;
        const t0 = performance.now();
        const p = emptyPerf();

        let t = performance.now();
        this.maybeAllocateNearbyChunks();
        G.uploadChunkTable(gpu, cm);
        p.allocUs = (performance.now() - t) * 1000;

        this.prewarmVoxels();
        this.prewarmHeightmaps();

        t = performance.now();
        // bug_hunt_62: LOD0 gen priority. While LOD0 has GENERATING backlog,
        // block LOD1 gen. LOD1 chunks cover 8x world vol each; skipping a frame
        // costs distant terrain but LOD0 visible to player always finishes first.
        const lod0GenPending = this.countPendingByLOD(0);
        const lod1GenCap = lod0GenPending > 0 ? 0 : MAX_LOD1_GEN_PER_FRAME;
        const lod0MeshPending = this.countMeshingByLOD(0);
        const lod1MeshCap = lod0MeshPending > 0 ? 0 : MAX_LOD1_MESH_PER_FRAME;

        const lod0GenJobs = cm.buildJobListCapped(W.CS_GENERATING, 0, 1 << 30, [camera.pos[0], camera.pos[1], camera.pos[2]]);
        const lod1GenJobs = cm.buildJobListCapped(W.CS_GENERATING, 1, lod1GenCap, [camera.pos[0], camera.pos[1], camera.pos[2]]);
        const genJobs = lod0GenJobs.handles.concat(lod1GenJobs.handles);
        const genSsbo = new Uint32Array(W.MAX_ACTIVE_CHUNKS).fill(0xFFFFFFFF);
        genSsbo.set(genJobs);

        const camPos: [number, number, number] = [camera.pos[0], camera.pos[1], camera.pos[2]];
        const lod0MeshJobs = cm
            .buildJobListCapped(W.CS_GENERATED, 0, 1 << 30, camPos).handles
            .concat(cm.buildJobListCapped(W.CS_DIRTY, 0, 1 << 30, camPos).handles);
        const lod1MeshJobs = cm
            .buildJobListCapped(W.CS_GENERATED, 1, lod1MeshCap, camPos).handles
            .concat(cm.buildJobListCapped(W.CS_DIRTY, 1, lod1MeshCap, camPos).handles);
        const meshJobs = lod0MeshJobs.concat(lod1MeshJobs);
        const meshSsbo = new Uint32Array(W.MAX_ACTIVE_CHUNKS).fill(0xFFFFFFFF);
        meshSsbo.set(meshJobs);

        const activeJobs = cm.buildActiveListSorted([camera.pos[0], camera.pos[1], camera.pos[2]]);
        p.jobListUs = (performance.now() - t) * 1000;
        p.genChunks = genJobs.length;
        p.meshChunks = meshJobs.length;
        p.activeChunks = activeJobs.handles.length;
        p.genLOD0 = lod0GenJobs.handles.length;
        p.genLOD1 = lod1GenJobs.handles.length;
        p.genLOD1Cap = lod1GenCap;
        p.meshLOD0 = lod0MeshJobs.length;
        p.meshLOD1 = lod1MeshJobs.length;
        p.meshLOD1Cap = lod1MeshCap;
        p.lod0GenPending = lod0GenPending;
        p.lod0MeshPending = lod0MeshPending;
        this.cumGenChunks += p.genChunks;
        this.cumMeshChunks += p.meshChunks;

        if (!new URLSearchParams(location.search).has('quiet')
            && this.frameCounter < 10) {
            let counts = [0, 0, 0, 0, 0, 0, 0];
            for (const [_, h] of cm.coordToHandle) {
                const s = cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state];
                if (s < counts.length) counts[s]++;
            }
            console.log(
                `[f${this.frameCounter}] alloc=${cm.coordToHandle.size} ` +
                `gen l0=${lod0GenJobs.handles.length} l1=${lod1GenJobs.handles.length}/${lod1GenCap} (l0p=${lod0GenPending}) ` +
                `mesh l0=${lod0MeshJobs.length} l1=${lod1MeshJobs.length}/${lod1MeshCap} (l0p=${lod0MeshPending}) ` +
                `active=${activeJobs.handles.length} ` +
                `states[GEN,GENED,MESHED,DIRTY]=${counts[1]},${counts[2]},${counts[4]},${counts[5]}`);
        }

        t = performance.now();
        device.queue.writeBuffer(gpu.jobListGen, 0, genSsbo as unknown as BufferSource);
        device.queue.writeBuffer(gpu.jobListMesh, 0, meshSsbo as unknown as BufferSource);
        device.queue.writeBuffer(gpu.jobListActive, 0, activeJobs.ssbo as unknown as BufferSource);

        // bug_hunt_67: LOD0 cube meshed-state map for frag.wgsl LOD1 discard.
        // Player anchor = lastPlayerChunk (= LOD0 cube anchor; playerSpawned
        // path; pre-spawn uses TECTONIC_BASE_SURFACE_WORLD=0 → same chunk Y).
        const lod0Map = cm.buildLod0CubeMeshed(this.lastPlayerChunk);
        device.queue.writeBuffer(gpu.lod0CubeMeshed, 0, lod0Map as unknown as BufferSource);

        if (this.dirtyVoxels.size > 0) {
            const bytes = W.CHUNK_VOL * 4;
            for (const [handle, vox] of this.dirtyVoxels) {
                device.queue.writeBuffer(gpu.voxelArena, handle * bytes, vox as unknown as BufferSource);
            }
            this.dirtyVoxels.clear();
        }
        p.uploadUs = (performance.now() - t) * 1000;

        G.zeroDrawCount(gpu);
        // bug_hunt_46: was one writeBuffer per mesh job (N × ~50μs CPU = 300ms
        // at cube=6553). Batched into contiguous-run writes.
        G.zeroVertexCountsBatch(gpu, meshJobs);

        t = performance.now();
        const bgGen = device.createBindGroup({
            layout: gpu.bgLayout0,
            entries: [
                { binding: 0, resource: { buffer: gpu.voxelArena } },
                { binding: 1, resource: { buffer: gpu.chunkTable } },
                { binding: 2, resource: { buffer: gpu.vertexSSBO } },
                { binding: 3, resource: { buffer: gpu.drawBuf } },
                { binding: 4, resource: gpu.atlasSampler },
                { binding: 5, resource: { buffer: gpu.blockTableSsbo } },
                { binding: 6, resource: { buffer: gpu.jobListGen } },
                { binding: 7, resource: { buffer: gpu.chunkVertexCounts } },
                { binding: 9, resource: { buffer: gpu.columnHeightmaps } },
                { binding: 10, resource: { buffer: gpu.lod0CubeMeshed } },
                { binding: 11, resource: gpu.atlasTexture.createView() },
            ],
        });
        const bgMesh = device.createBindGroup({
            layout: gpu.bgLayout0,
            entries: [
                { binding: 0, resource: { buffer: gpu.voxelArena } },
                { binding: 1, resource: { buffer: gpu.chunkTable } },
                { binding: 2, resource: { buffer: gpu.vertexSSBO } },
                { binding: 3, resource: { buffer: gpu.drawBuf } },
                { binding: 4, resource: gpu.atlasSampler },
                { binding: 5, resource: { buffer: gpu.blockTableSsbo } },
                { binding: 6, resource: { buffer: gpu.jobListMesh } },
                { binding: 7, resource: { buffer: gpu.chunkVertexCounts } },
                { binding: 9, resource: { buffer: gpu.columnHeightmaps } },
                { binding: 10, resource: { buffer: gpu.lod0CubeMeshed } },
                { binding: 11, resource: gpu.atlasTexture.createView() },
            ],
        });
        const bgActive = device.createBindGroup({
            layout: gpu.bgLayout0,
            entries: [
                { binding: 0, resource: { buffer: gpu.voxelArena } },
                { binding: 1, resource: { buffer: gpu.chunkTable } },
                { binding: 2, resource: { buffer: gpu.vertexSSBO } },
                { binding: 3, resource: { buffer: gpu.drawBuf } },
                { binding: 4, resource: gpu.atlasSampler },
                { binding: 5, resource: { buffer: gpu.blockTableSsbo } },
                { binding: 6, resource: { buffer: gpu.jobListActive } },
                { binding: 7, resource: { buffer: gpu.chunkVertexCounts } },
                { binding: 9, resource: { buffer: gpu.columnHeightmaps } },
                { binding: 10, resource: { buffer: gpu.lod0CubeMeshed } },
                { binding: 11, resource: gpu.atlasTexture.createView() },
            ],
        });
        p.bindGroupUs = (performance.now() - t) * 1000;

        t = performance.now();
        const fovy = (70 * Math.PI) / 180;
        const canvas = gpu.context.canvas as HTMLCanvasElement;
        const aspect = canvas.width / canvas.height;
        const P = C.perspective(fovy, aspect, 0.1, 4000);
        const V = camera.viewMatrix();
        const viewProj = C.mat4Mul(P, V);
        const selWorld = this.castWorldHit();
        G.writeFrameUbo(
            gpu, viewProj, viewProj,
            camera.pos,
            [0.4, 0.9, 0.2],
            1.0,
            [0.6, 0.7, 0.85],
            this.frameCounter,
            [0.1, 4000],
            [canvas.width, canvas.height],
            this.frameCounter,
            this.lastPlayerChunk,
            GEN_FLAGS_DEFAULT,
            selWorld,
        );
        p.uboUs = (performance.now() - t) * 1000;

        t = performance.now();
        const encoder = device.createCommandEncoder();

        if (genJobs.length > 0) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(gpu.genPipeline);
            pass.setBindGroup(0, bgGen);
            pass.setBindGroup(1, gpu.bindGroup1);
            pass.dispatchWorkgroups(genJobs.length);
            pass.end();
            for (const h of genJobs) cm.setState(h, W.CS_GENERATED);
        }

        const meshSet = new Set<number>(meshJobs);
        if (meshSet.size > 0) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(gpu.meshPipeline);
            pass.setBindGroup(0, bgMesh);
            pass.setBindGroup(1, gpu.bindGroup1);
            pass.dispatchWorkgroups(meshSet.size);
            pass.end();
            for (const h of meshSet) cm.setState(h, W.CS_MESHED);
        }

        {
            // bug_hunt_45: dispatch ceil(N/64) wgs, not fixed 103. Each workgroup
            // runs 64 invocations; cheaper than always dispatching MAX_ACTIVE/64.
            const wgs = Math.max(1, Math.ceil(activeJobs.handles.length / 64));
            const pass = encoder.beginComputePass();
            pass.setPipeline(gpu.finalizePipeline);
            pass.setBindGroup(0, bgActive);
            pass.setBindGroup(1, gpu.bindGroup1);
            pass.dispatchWorkgroups(wgs);
            pass.end();
        }

        if (!this.depthTexture
            || this.depthTexture.width !== canvas.width
            || this.depthTexture.height !== canvas.height) {
            this.depthTexture?.destroy();
            this.depthTexture = device.createTexture({
                size: [canvas.width, canvas.height],
                format: 'depth24plus',
                usage: GPUTextureUsage.RENDER_ATTACHMENT,
            });
        }
        const renderPass = encoder.beginRenderPass({
            colorAttachments: [{
                view: gpu.context.getCurrentTexture().createView(),
                clearValue: { r: 0.6, g: 0.7, b: 0.85, a: 1 },
                loadOp: 'clear',
                storeOp: 'store',
            }],
            depthStencilAttachment: {
                view: this.depthTexture!.createView(),
                depthClearValue: 1.0,
                depthLoadOp: 'clear',
                depthStoreOp: 'store',
            },
        });
        // Per-chunk pipeline: LOD0 uses renderPipeline (no depth bias), LOD1
        // uses renderPipelineLOD1 (depthBias pushes fragments back so LOD0
        // wins z-fought shared voxels via depthCompare 'less'). activeJobs is
        // sorted by distance then by dl ascending (LOD0 wins ties), so the
        // dl flips at most once per frame — setPipeline called ≤2x.
        // ponytail: linear scan with per-iter getDetailLevel. O(active) ~2-8k
        // uint reads; negligible vs drawIndirect dispatch cost. Upgrade path:
        // cm.buildActiveListSorted could return handle+dl pairs to skip the
        // re-read; do only if profiler flags this loop.
        renderPass.setBindGroup(0, gpu.bgRender);
        renderPass.setBindGroup(1, gpu.bindGroup1);
        const drawCmdHeader = 16;
        p.drawCalls = activeJobs.handles.length;
        p.drawVerts = activeJobs.handles.length * W.MAX_VERTS_PER_CHUNK;
        let curPipeline: GPURenderPipeline | null = null;
        for (let i = 0; i < activeJobs.handles.length; i++) {
            const h = activeJobs.handles[i];
            const dl = cm.getDetailLevel(h);
            const pipe = dl === 1 ? gpu.renderPipelineLOD1 : gpu.renderPipeline;
            if (pipe !== curPipeline) {
                renderPass.setPipeline(pipe);
                curPipeline = pipe;
            }
            renderPass.drawIndirect(gpu.drawBuf, drawCmdHeader + i * W.DRAW_CMD_BYTES);
        }
        renderPass.setPipeline(gpu.outlinePipeline);
        renderPass.draw(24);
        renderPass.end();
        p.encodeUs = (performance.now() - t) * 1000;

        t = performance.now();
        device.queue.submit([encoder.finish()]);
        p.submitUs = (performance.now() - t) * 1000;
        p.cpuFrameUs = (performance.now() - t0) * 1000;
        this.perf = p;
        this.frameCounter++;
    }

    // ---- Block interaction ----

    raycastVoxel(): { hitHandle: number; hitLx: number; hitLy: number; hitLz: number;
                      prevHandle: number | null; prevLx: number; prevLy: number; prevLz: number } | null {
        const origin = this.camera.pos;
        const dir = this.camera.forward();
        const self = this;
        const hit = W.ddaRaycast(origin, dir, REACH, (wx, wy, wz) => {
            const cx = W.worldToChunk(wx);
            const cy = W.worldToChunk(wy);
            const cz = W.worldToChunk(wz);
            const h = self.cm.find({ x: cx, y: cy, z: cz });
            if (h === null) return false;
            const vox = self.cpuVoxels.get(h);
            if (!vox) return false;
            const lx = W.worldToLocal(wx);
            const ly = W.worldToLocal(wy);
            const lz = W.worldToLocal(wz);
            return vox[W.voxelIndex(lx, ly, lz)] !== W.BLOCK_AIR;
        });
        if (!hit) return null;
        const pcx = W.worldToChunk(hit.prev.x);
        const pcy = W.worldToChunk(hit.prev.y);
        const pcz = W.worldToChunk(hit.prev.z);
        const prevHandle = this.cm.find({ x: pcx, y: pcy, z: pcz });
        const hitCx = W.worldToChunk(hit.hit.x);
        const hitCy = W.worldToChunk(hit.hit.y);
        const hitCz = W.worldToChunk(hit.hit.z);
        const hitHandle = this.cm.find({ x: hitCx, y: hitCy, z: hitCz });
        if (hitHandle === null) return null;
        return {
            hitHandle,
            hitLx: W.worldToLocal(hit.hit.x),
            hitLy: W.worldToLocal(hit.hit.y),
            hitLz: W.worldToLocal(hit.hit.z),
            prevHandle,
            prevLx: W.worldToLocal(hit.prev.x),
            prevLy: W.worldToLocal(hit.prev.y),
            prevLz: W.worldToLocal(hit.prev.z),
        };
    }

    castWorldHit(): [number, number, number] | null {
        const origin = this.camera.pos;
        const dir = this.camera.forward();
        const self = this;
        const hit = W.ddaRaycast(origin, dir, REACH, (wx, wy, wz) => {
            const cx = W.worldToChunk(wx);
            const cy = W.worldToChunk(wy);
            const cz = W.worldToChunk(wz);
            const h = self.cm.find({ x: cx, y: cy, z: cz });
            if (h === null) return false;
            const vox = self.cpuVoxels.get(h);
            if (!vox) return false;
            const lx = W.worldToLocal(wx);
            const ly = W.worldToLocal(wy);
            const lz = W.worldToLocal(wz);
            return vox[W.voxelIndex(lx, ly, lz)] !== W.BLOCK_AIR;
        });
        if (!hit) return null;
        return [hit.hit.x, hit.hit.y, hit.hit.z];
    }

    breakBlock(): boolean {
        const hit = this.raycastVoxel();
        if (!hit) return false;
        const vox = this.ensureCpuVoxels(hit.hitHandle);
        if (!vox) return false;
        vox[W.voxelIndex(hit.hitLx, hit.hitLy, hit.hitLz)] = W.BLOCK_AIR;
        this.writeVoxelChunk(hit.hitHandle);
        this.markChunkAndNeighborsDirty(hit.hitHandle);
        return true;
    }

    placeBlock(blockId: number): boolean {
        const hit = this.raycastVoxel();
        if (!hit) return false;
        if (hit.prevHandle === null) return false;
        const vox = this.ensureCpuVoxels(hit.prevHandle);
        if (!vox) return false;
        const idx = W.voxelIndex(hit.prevLx, hit.prevLy, hit.prevLz);
        if (vox[idx] !== W.BLOCK_AIR) return false;
        vox[idx] = blockId;
        this.writeVoxelChunk(hit.prevHandle);
        this.markChunkAndNeighborsDirty(hit.prevHandle);
        return true;
    }

    private markChunkAndNeighborsDirty(handle: number): void {
        this.cm.markDirty(handle);
        const base = handle * W.CHUNK_INFO_U32;
        const ns = [
            this.cm.chunks[base + W.CI_OFFSET.neighbors_posX],
            this.cm.chunks[base + W.CI_OFFSET.neighbors_negX],
            this.cm.chunks[base + W.CI_OFFSET.neighbors_posY],
            this.cm.chunks[base + W.CI_OFFSET.neighbors_negY],
            this.cm.chunks[base + W.CI_OFFSET.neighbors_posZ],
            this.cm.chunks[base + W.CI_OFFSET.neighbors_negZ],
        ];
        for (const n of ns) {
            if (n !== W.NEIGHBOR_NONE) this.cm.markDirty(n);
        }
    }

    // bug_hunt_46: CPU frustum cull removed — caused flicker on camera rotate
    // (chunks at boundary flip visible/culled per frame as sphere center crosses
    // frustum plane). drawIndirect cost on empty cmd was acceptable pre-cull.
    // Re-add only with proper 8-corner AABB test + hysteresis margin.

    prewarmVoxels(): void {
        if (this.pendingReadbacks.size >= this.MAX_INFLIGHT_READBACKS) return;
        const cx = W.worldToChunk(this.camera.pos[0]);
        const cz = W.worldToChunk(this.camera.pos[2]);
        const cy = this.playerSpawned
            ? W.worldToChunk(this.camera.pos[1])
            : W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        for (let r = 0; r <= 3; r++) {
            for (let dy = -RENDER_RADIUS_Y; dy <= RENDER_RADIUS_Y; dy++) {
                for (let dx = -r; dx <= r; dx++) {
                    for (let dz = -r; dz <= r; dz++) {
                        if (this.pendingReadbacks.size >= this.MAX_INFLIGHT_READBACKS) return;
                        if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
                        const h = this.cm.find({ x: cx + dx, y: cy + dy, z: cz + dz });
                        if (h === null) continue;
                        if (this.cpuVoxels.has(h)) continue;
                        if (this.pendingReadbacks.has(h)) continue;
                        const st = this.cm.getState(h);
                        if (st !== W.CS_MESHED && st !== W.CS_DIRTY) continue;
                        this.scheduleReadback(h);
                    }
                }
            }
        }
    }

    prewarmHeightmaps(): void {
        if (this.pendingHeightmapReadbacks.size >= this.MAX_INFLIGHT_HEIGHTMAP_READBACKS) return;
        const cx = W.worldToChunk(this.camera.pos[0]);
        const cz = W.worldToChunk(this.camera.pos[2]);
        const cy = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        for (let dy = 0; dy <= RENDER_RADIUS_Y; dy++) {
            for (let dx = -2; dx <= 2; dx++) {
                for (let dz = -2; dz <= 2; dz++) {
                    if (this.pendingHeightmapReadbacks.size >= this.MAX_INFLIGHT_HEIGHTMAP_READBACKS) return;
                    const h = this.cm.find({ x: cx + dx, y: cy + dy, z: cz + dz });
                    if (h === null) continue;
                    if (this.cpuHeightmaps.has(h)) continue;
                    if (this.pendingHeightmapReadbacks.has(h)) continue;
                    const st = this.cm.getState(h);
                    if (st < W.CS_GENERATED) continue;
                    this.scheduleHeightmapReadback(h);
                }
            }
        }
    }

    findSpawnY(worldX: number, worldZ: number, radius: number = 2): number | null {
        const cx = W.worldToChunk(worldX);
        const cz = W.worldToChunk(worldZ);
        const surfaceAnchorY = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        let maxY: number | null = null;
        let scanned = 0, cold = 0, solidFound = 0;
        for (let dz = -radius; dz <= radius; dz++) {
            for (let dx = -radius; dx <= radius; dx++) {
                for (let dy = -RENDER_RADIUS_Y; dy <= RENDER_RADIUS_Y; dy++) {
                    const h = this.cm.find({ x: cx + dx, y: surfaceAnchorY + dy, z: cz + dz });
                    if (h === null) continue;
                    scanned++;
                    const vox = this.cpuVoxels.get(h);
                    if (!vox) { cold++; continue; }
                    for (let ly = W.CHUNK_DIM - 1; ly >= 0; ly--) {
                        for (let lz = 0; lz < W.CHUNK_DIM; lz++) {
                            for (let lx = 0; lx < W.CHUNK_DIM; lx++) {
                                if (vox[W.voxelIndex(lx, ly, lz)] !== W.BLOCK_AIR) {
                                    const worldY = (dy * W.CHUNK_DIM) + ly + 1;
                                    if (maxY === null || worldY > maxY) maxY = worldY;
                                    solidFound++;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (maxY === null) {
            console.log(`[spawn-debug] scan=${scanned} cold=${cold} solid=${solidFound} mirror=${this.cpuVoxels.size}`);
        }
        return maxY;
    }

    findSpawnYFromHeightmap(worldX: number, worldZ: number, radius: number = 2): number | null {
        const cx = W.worldToChunk(worldX);
        const cz = W.worldToChunk(worldZ);
        const surfaceAnchorY = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        let maxY: number | null = null;
        let scanned = 0, cold = 0, solidFound = 0;
        for (let dy = 0; dy <= RENDER_RADIUS_Y; dy++) {
            for (let dz = -radius; dz <= radius; dz++) {
                for (let dx = -radius; dx <= radius; dx++) {
                    const h = this.cm.find({ x: cx + dx, y: surfaceAnchorY + dy, z: cz + dz });
                    if (h === null) continue;
                    scanned++;
                    const hm = this.cpuHeightmaps.get(h);
                    if (!hm) { cold++; continue; }
                    for (let i = 0; i < W.COLUMN_HEIGHTMAP_PER_CHUNK; i++) {
                        const v = hm[i];
                        if (v === W.HEIGHTMAP_SENTINEL) continue;
                        const worldY = v - W.HEIGHTMAP_Y_OFFSET;
                        if (maxY === null || worldY > maxY) maxY = worldY;
                        solidFound++;
                    }
                }
            }
        }
        if (maxY === null) {
            console.log(`[spawn-HM] scan=${scanned} cold=${cold} solid=${solidFound} HMmirror=${this.cpuHeightmaps.size}`);
        }
        return maxY === null ? null : maxY + 1;
    }
}
