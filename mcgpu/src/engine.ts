// src/engine.ts
// Frame loop. Per frame: allocate near chunks, build job lists, dispatch
// gen -> mesh -> finalize compute passes, then render pass with drawIndirect.
//
// Sequence mirrors old impl's dispatch order (gen_writes_voxels -> mesh_reads
// voxels -> finalize_reads_verts -> render via draw_indirect).
import * as W from './world';
import * as C from './camera';
import * as CM from './chunk_manager';
import * as G from './gpu';

export const RENDER_RADIUS = 6;        // tier 0 cube radius around player (chunks)
// ponytail: r=6 (13² cols) × 17 vertical levels = 2873 ≤ MAX_ACTIVE_CHUNKS.
// bug_hunt_17: was r=8 → 4913 chunks * 16384 vpc * 20B = 1.6GiB vertex SSBO,
// exceeds adapter maxBufferSize (1GiB). Shrunk horizontal to fit budget;
// 16384 vpc preserved (bug_hunt_4: <16384 overflows silently). CubicChunks
// IColumn.borrow: dynamic Y allocation follows player once spawnResolved.
// Vertical window dy -8..+8 = 144 blocks each direction — covers mountains + caves.
export const TECTONIC_BASE_SURFACE_WORLD = 0;  // mirror of gen.wgsl TECTONIC_BASE_SURFACE
// Initial camera Y before spawn resolves. Must be above any terrain peak
// (valleys ~14, mean ~44, peaks ~94) so density-function water/ground never
// embeds the camera. findSpawnY scans chunks below this, snaps player to
// (max block Y + 1) once cpuVoxels mirror warms.
export const TECTONIC_SURFACE_HEADROOM = 100;
export const GEN_FLAGS_DEFAULT =
    W.GEN_FLAG_USE_SIMPLEX | W.GEN_FLAG_TEMPHUMID_BIO | W.GEN_FLAG_WORM_CAVES;
export const REACH = 6.0;  // block interaction distance (world units)

// Perf counters, updated each frame. CPU-side only via performance.now() —
// captures CPU encode/submit time, not GPU execution time (for that, use
// GPU timestamp queries; deferred — requires 'timestamp-query' feature).
export interface PerfCounters {
    cpuFrameUs: number;      // total renderFrame() wall time
    allocUs: number;        // maybeAllocateNearbyChunks
    jobListUs: number;      // buildJobList × 3 + active
    uploadUs: number;       // writeBuffer (chunk table + job lists + dirty voxels)
    bindGroupUs: number;    // createBindGroup × 3 (the per-frame BG rebuild)
    uboUs: number;          // writeFrameUbo
    encodeUs: number;       // command encoder (passes + drawIndirect calls)
    submitUs: number;       // device.queue.submit
    genChunks: number;      // chunks dispatched to gen pass this frame
    meshChunks: number;     // chunks dispatched to mesh pass
    activeChunks: number;   // chunks in active list (finalize + draw)
    drawCalls: number;      // drawIndirect calls issued
    drawVerts: number;      // sum of verts in active chunks (cap = MAX_VERTS_PER_CHUNK × N)
}

function emptyPerf(): PerfCounters {
    return {
        cpuFrameUs: 0, allocUs: 0, jobListUs: 0, uploadUs: 0,
        bindGroupUs: 0, uboUs: 0, encodeUs: 0, submitUs: 0,
        genChunks: 0, meshChunks: 0, activeChunks: 0,
        drawCalls: 0, drawVerts: 0,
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
    // CPU voxel mirror, populated lazily via GPU readback. Sparse: only chunks
    // touched by the player (or read by raycast) get mirrored. ponytail: keeps
    // memory + bandwidth low; full 32MB readback would tank perf.
    cpuVoxels: Map<number, Uint32Array> = new Map();
    // Concurrent readbacks (parallel pool, was 1). ponytail: Set allows N
    // in-flight mapAsync instead of serializing — fast mirror warmup. 8 is
    // conservative; bump if still slow.
    pendingReadbacks: Set<number> = new Set();
    readonly MAX_INFLIGHT_READBACKS = 8;
    dirtyVoxels: Map<number, Uint32Array> = new Map();  // pending GPU voxel writes
    // CC: IHeightMap borrow. CPU mirror of columnHeightmaps SSBO. Per chunk:
    // 256 u32 entries, one per (lx=0..15, lz=0..15) column. Value = worldY +
    // 1024 offset, or HEIGHTMAP_SENTINEL if column is all-air in this chunk.
    // bug_hunt_23: 1KB per chunk readback vs 16KB for voxel mirror — spawn
    // resolution 5x fewer bytes read = ~5x faster warmup.
    cpuHeightmaps: Map<number, Uint32Array> = new Map();
    pendingHeightmapReadbacks: Set<number> = new Set();
    readonly MAX_INFLIGHT_HEIGHTMAP_READBACKS = 16;  // smaller per-chunk bytes → more parallel
    // CubicChunks IColumn borrow: once player grounded, vertical allocation
    // window follows player Y. While false, anchor stays at surface for spawn.
    playerSpawned = false;
    // Perf counters — accessible from main.ts for F3 overlay.
    perf: PerfCounters = emptyPerf();

    constructor(gpu: G.GpuResources, camera: C.Camera) {
        this.gpu = gpu;
        this.cm = new CM.ChunkManager();
        this.camera = camera;
        this.input = C.emptyInputState();
    }

    // Schedule a chunk readback. ponytail: up to MAX_INFLIGHT_READBACKS in
    // flight (was 1) to parallelize mirror warmup — 125 chunks in <1s vs
    // 2+ seconds serial. Caller still retried next frame if pool full.
    scheduleReadback(handle: number): void {
        if (this.cpuVoxels.has(handle)) return;
        if (this.pendingReadbacks.size >= this.MAX_INFLIGHT_READBACKS) return;
        this.pendingReadbacks.add(handle);
        const dev = this.gpu.device;
        const bytes = W.CHUNK_VOL * 4;  // bug_hunt_10: 1 voxel per u32
        const staging = dev.createBuffer({
            size: bytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(
            this.gpu.voxelArena, handle * bytes,
            staging, 0,
            bytes,
        );
        dev.queue.submit([enc.finish()]);
        staging.mapAsync(GPUMapMode.READ).then(() => {
            const view = staging.getMappedRange(0, bytes);
            const copy = new Uint32Array(view.slice(0));  // detach from staging buffer
            staging.unmap();
            staging.destroy();
            this.cpuVoxels.set(handle, copy);
            this.pendingReadbacks.delete(handle);
        }).catch((e) => {
            // ponytail: surface silent readback failure — prior .catch(() => ...)
            // swallowed mapAsync rejections. Loader stuck at 100% was the symptom.
            console.error(`[readback] h=${handle} failed:`, e);
            this.pendingReadbacks.delete(handle);
        });
    }

    // Returns chunk handle if data is ready, else null (schedules readback).
    ensureCpuVoxels(handle: number): Uint32Array | null {
        const v = this.cpuVoxels.get(handle);
        if (v) return v;
        this.scheduleReadback(handle);
        return null;
    }

    // CC: IHeightMap readback — 1KB per chunk (vs 16KB voxel mirror). Used by
    // findSpawnYFromHeightmap fast path. ponytail: separate pool + per-chunk
    // staging buffer; smaller bytes = higher parallel ceiling (16 in flight).
    scheduleHeightmapReadback(handle: number): void {
        if (this.cpuHeightmaps.has(handle)) return;
        if (this.pendingHeightmapReadbacks.size >= this.MAX_INFLIGHT_HEIGHTMAP_READBACKS) return;
        this.pendingHeightmapReadbacks.add(handle);
        const dev = this.gpu.device;
        const bytes = W.COLUMN_HEIGHTMAP_BYTES;  // 1024
        const staging = dev.createBuffer({
            size: bytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(
            this.gpu.columnHeightmaps, handle * bytes,
            staging, 0,
            bytes,
        );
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

    // Mark chunk dirty + queue voxel slice write to GPU. Called by break/place.
    private writeVoxelChunk(handle: number): void {
        const vox = this.cpuVoxels.get(handle);
        if (!vox) return;
        this.dirtyVoxels.set(handle, vox);
        this.cm.markDirty(handle);
    }

    // Total chunks the engine wants allocated near the player (loader uses
    // for full progress %). Spawn only needs spawnTargetInnerCore().
    expectedChunkCount(): number {
        const r = RENDER_RADIUS;
        return (2 * r + 1) * (2 * r + 1) * 17;  // 17 = dy -8..8
    }

    // Spawn can resolve as soon as a small inner core of chunks is meshed.
    // ponytail: 5² cols × 5 levels = 125 chunks (was full 4913-chunk cube).
    // Outer chunks continue generating in background after player drops.
    spawnTargetInnerCore(): number {
        return 5 * 5 * 5;  // r=2 on XZ × dy -2..2 = 125
    }

    // Count chunks in a given state. Used for loader progress (meshed count).
    countState(state: number): number {
        let n = 0;
        for (const [, h] of this.cm.coordToHandle) {
            if (this.cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state] === state) n++;
        }
        return n;
    }

    // Allocate chunks within RENDER_RADIUS of the player's current chunk.
    maybeAllocateNearbyChunks(): void {
        const playerChunk: [number, number, number] = [
            W.worldToChunk(this.camera.pos[0]),
            W.worldToChunk(this.camera.pos[1]),
            W.worldToChunk(this.camera.pos[2]),
        ];
        if (playerChunk[0] === this.lastPlayerChunk[0]
            && playerChunk[1] === this.lastPlayerChunk[1]
            && playerChunk[2] === this.lastPlayerChunk[2]) {
            return;
        }
        this.lastPlayerChunk = playerChunk;
        const r = RENDER_RADIUS;
        // bug_hunt_41: Y alloc range (-8..8 = 17) didn't match evictR (6).
        // Chunks at dy=7,8 from anchor got allocated but outside evictR →
        // 4 Y-slabs × 13² = 676 "stuck" chunks stayed MESHED + rendered.
        // Fix: separate XZ evict radius (r=6) from Y evict radius (8, matching
        // the alloc loop's dy range). Cube is 13×17×13 (taller for underground+sky).
        const evictR_xz = r;
        const evictR_y = 8;
        const anchorY = this.playerSpawned ? playerChunk[1] : W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        const toFree: Array<{x: number; y: number; z: number}> = [];
        for (const [key] of this.cm.coordToHandle) {
            const [cx, cy, cz] = key.split(',').map(Number);
            const dx = Math.abs(cx - playerChunk[0]);
            const dz = Math.abs(cz - playerChunk[2]);
            const dy = Math.abs(cy - anchorY);
            if (dx > evictR_xz || dz > evictR_xz || dy > evictR_y) {
                toFree.push({x: cx, y: cy, z: cz});
            }
        }
        for (const c of toFree) {
            this.cm.free(c);
        }
        // bug_hunt_41: post-evict scan — verify free() actually removed chunks.
        // Any survivors indicate free() is being silently skipped (e.g. handle
        // not in coordToHandle but state still MESHED on CPU side).
        if (toFree.length > 0 && !new URLSearchParams(location.search).has('quiet')) {
            let survivors = 0;
            let sampleSurvivor = '';
            for (const [key] of this.cm.coordToHandle) {
                const [cx, cy, cz] = key.split(',').map(Number);
                const dx = Math.abs(cx - playerChunk[0]);
                const dz = Math.abs(cz - playerChunk[2]);
                const dy = Math.abs(cy - anchorY);
                if (dx > evictR || dz > evictR || dy > evictR) {
                    survivors++;
                    if (sampleSurvivor === '') sampleSurvivor = key;
                }
            }
            if (survivors > 0) {
                console.warn(
                    `[chunk-debug] ${survivors} chunks survived free() (sample: ${sampleSurvivor})`);
            }
        }
        // Drop cpuVoxels for freed chunks (copy keys to avoid mutate-during-iter)
        const liveChunks = new Set<number>();
        for (const h of this.cm.coordToHandle.values()) liveChunks.add(h);
        const staleMirrors: number[] = [];
        for (const h of this.cpuVoxels.keys()) {
            if (!liveChunks.has(h)) staleMirrors.push(h);
        }
        for (const h of staleMirrors) this.cpuVoxels.delete(h);
        // bug_hunt_23: also drop stale heightmap mirror entries on free.
        const staleHeightmaps: number[] = [];
        for (const h of this.cpuHeightmaps.keys()) {
            if (!liveChunks.has(h)) staleHeightmaps.push(h);
        }
        for (const h of staleHeightmaps) this.cpuHeightmaps.delete(h);
        for (const h of this.dirtyVoxels.keys()) {
            if (!liveChunks.has(h)) this.dirtyVoxels.delete(h);
        }

        // bug_hunt_13: Y allocation window must be anchored to surface, not
        // player Y, DURING spawn resolution — player hovers at y=100 while
        // waiting for chunks; anchoring to player Y would only allocate sky.
        // Once grounded (playerSpawned=true), anchor follows player Y so the
        // player can freely ascend mountains / descend caves without hitting a
        // fixed ceiling (CubicChunks IColumn borrow — per-XZ vertical cube stack).
        // bug_hunt_38: regression — line below used playerChunk[1] not
        // surfaceAnchorY, causing alloc dy=-8..+8 around camera y=250 (chunks
        // cy=7..23) → heightmap scan at cy=0..8 found 2 levels → spawn stuck.
        const surfaceAnchorY = this.playerSpawned ? playerChunk[1] : W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        for (let dz = -r; dz <= r; dz++) {
            for (let dx = -r; dx <= r; dx++) {
                // ponytail: -8..+8 = 17 vertical chunks (CubicChunks borrow).
                // Covers 144 blocks each direction = mountains (peaks ~94) +
                // caves (DEEP_FLOOR_Y = -200; deep chunks load on descent).
                for (let dy = -8; dy <= 8; dy++) {
                    this.cm.allocate(
                        { x: playerChunk[0] + dx, y: surfaceAnchorY + dy, z: playerChunk[2] + dz },
                        0,  // detailLevel 0 near player
                        W.BIOME_PLAINS
                    );
                }
            }
        }
    }

    // Per-frame dispatch.
    renderFrame(): void {
        const { gpu, cm, camera } = this;
        const device = gpu.device;
        const t0 = performance.now();
        const p = emptyPerf();

        // 0. Allocate + upload chunk table once per chunk-table mutation.
        let t = performance.now();
        this.maybeAllocateNearbyChunks();
        G.uploadChunkTable(gpu, cm);
        p.allocUs = (performance.now() - t) * 1000;

        // 0b. Prewarm cpuVoxels mirror — schedule readback for one nearby
        // chunk per frame. Without this, breakBlock/placeBlock never fire
        // the first readback (raycast returns null when mirror empty →
        // ensureCpuVoxels on the (null) hit never runs → chicken-and-egg).
        // ponytail: single in-flight readback due to scheduleReadback guard,
        // so prewarm tops out at ~60 chunks/s. 5x5x3 around cam = ~75 chunks
        // → full coverage in ~1.5s after chunk alloc.
        this.prewarmVoxels();
        // bug_hunt_23: heightmap mirror prewarm — 1KB/chunk readback for fast
        // spawn resolution. Separate pool (16 in flight) since bytes/chunk small.
        this.prewarmHeightmaps();

        // 1. Build job lists (state-filtered).
        t = performance.now();
        const genJobs = cm.buildJobList(W.CS_GENERATING);
        const meshJobs = cm.buildJobList(W.CS_GENERATED)
                          .handles.concat(cm.buildJobList(W.CS_DIRTY).handles);
        const activeJobs = cm.buildActiveList();
        p.jobListUs = (performance.now() - t) * 1000;
        p.genChunks = genJobs.handles.length;
        p.meshChunks = meshJobs.length;
        p.activeChunks = activeJobs.handles.length;

        // bug_hunt_41: activeJobs should track MESHED chunks within evictR
        // (max ~2873). If activeJobs > 2 * evictR allocation, chunks are
        // surviving free() or being kept in MESHED state past evictR.
        if (!new URLSearchParams(location.search).has('quiet')
            && this.frameCounter % 30 === 0) {
            const pcx = W.worldToChunk(this.camera.pos[0]);
            const pcy = W.worldToChunk(this.camera.pos[1]);
            const pcz = W.worldToChunk(this.camera.pos[2]);
            let outOfRange = 0;
            let oorSample = '';
            for (const h of activeJobs.handles) {
                const [cx, cy, cz] = cm.getCoord(h);
                if (Math.abs(cx - pcx) > RENDER_RADIUS
                    || Math.abs(cy - pcy) > RENDER_RADIUS
                    || Math.abs(cz - pcz) > RENDER_RADIUS) {
                    outOfRange++;
                    if (oorSample === '') oorSample = `${cx},${cy},${cz}`;
                }
            }
            if (outOfRange > 0) {
                console.warn(
                    `[active-debug] active=${activeJobs.handles.length} ` +
                    `outOfRange=${outOfRange} (sample: ${oorSample})`);
            }
        }

        // ponytail: per-frame diagnostic dump for first 10 frames. Disable via
        // ?quiet in URL. Reveals where in gen->mesh->finalize->draw chain the
        // pipeline stalls.
        if (!new URLSearchParams(location.search).has('quiet')
            && this.frameCounter < 10) {
            let counts = [0, 0, 0, 0, 0, 0, 0];
            for (const [_, h] of cm.coordToHandle) {
                const s = cm.chunks[h * W.CHUNK_INFO_U32 + W.CI_OFFSET.state];
                if (s < counts.length) counts[s]++;
            }
            console.log(
                `[f${this.frameCounter}] alloc=${cm.coordToHandle.size} ` +
                `gen=${genJobs.handles.length} mesh=${meshJobs.length} ` +
                `active=${activeJobs.handles.length} ` +
                `states[GEN,GENED,MESHED,DIRTY]=${counts[1]},${counts[2]},${counts[4]},${counts[5]}`);
        }

        t = performance.now();
        device.queue.writeBuffer(gpu.jobListGen, 0, genJobs.ssbo as unknown as BufferSource);
        device.queue.writeBuffer(gpu.jobListMesh, 0, new Uint32Array(meshJobs) as unknown as BufferSource);
        device.queue.writeBuffer(gpu.jobListActive, 0, activeJobs.ssbo as unknown as BufferSource);

        // 1b. Flush dirty CPU voxel writes back to GPU before mesh re-runs.
        // bug_hunt_10: 1 voxel per u32 — writeBuffer offset is handle*bytes,
        // upload size is CHUNK_VOL*4 bytes per chunk. Trivial overhead.
        if (this.dirtyVoxels.size > 0) {
            const bytes = W.CHUNK_VOL * 4;
            for (const [handle, vox] of this.dirtyVoxels) {
                device.queue.writeBuffer(
                    gpu.voxelArena,
                    handle * bytes,
                    vox as unknown as BufferSource,
                );
            }
            this.dirtyVoxels.clear();
        }
        p.uploadUs = (performance.now() - t) * 1000;

        // 2. Reset per-frame atomics: drawCount = 0; chunkVertexCounts = 0 for
        //    chunks about to mesh.
        G.zeroDrawCount(gpu);
        for (const h of meshJobs) { G.zeroVertexCount(gpu, h); }

        // 3. Build per-pass bind groups (binding 6 = job list buffer swap).
        //    Compute BGs: no binding 12 (would conflict with binding 2 rw on
        //    same buffer in same sync scope). Render pass uses gpu.bgRender
        //    which has binding 12 read-only and no binding 2.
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
                { binding: 11, resource: gpu.atlasTexture.createView() },
            ],
        });
        p.bindGroupUs = (performance.now() - t) * 1000;

        // 4. Frame UBO upload.
        t = performance.now();
        const fovy = (70 * Math.PI) / 180;
        const canvas = gpu.context.canvas as HTMLCanvasElement;
        const aspect = canvas.width / canvas.height;
        const P = C.perspective(fovy, aspect, 0.1, 4000);
        const V = camera.viewMatrix();
        const viewProj = C.mat4Mul(P, V);
        // Block outline: raycast each frame (cheap; isSolid closure reuses
        // cpuVoxels mirror). Result feeds the selX/selY/selZ UBO slots; the
        // outline shader clips verts offscreen when selX is NaN (= miss).
        // ponytail: duplicated raycast logic w/ raycastVoxel below — refactor
        // to a shared helper if more callers need world-coord hit. Currently
        // raycastVoxel returns local+handle only (for break/place), so we run
        // the DDA once more here to surface world XYZ for the shader.
        const selWorld = this.castWorldHit();
        G.writeFrameUbo(
            gpu, viewProj, viewProj,
            camera.pos,
            // ponytail: fixed sun direction (high noon-ish). Upgrade: day/night.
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

        // 5. Build + submit command buffer.
        t = performance.now();
        const encoder = device.createCommandEncoder();

        // GEN pass.
        if (genJobs.handles.length > 0) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(gpu.genPipeline);
            pass.setBindGroup(0, bgGen);
            pass.setBindGroup(1, gpu.bindGroup1);
            pass.dispatchWorkgroups(genJobs.handles.length);
            pass.end();
            // Mark state transitions for next frame (CPU tracks after GPU sync,
            // but in this minimal impl we assume single-frame completion).
            for (const h of genJobs.handles) cm.setState(h, W.CS_GENERATED);
        }

        // MESH pass (state GENERATED or DIRTY -> queued for mesh).
        const meshSet = new Set<number>(meshJobs);
        if (meshSet.size > 0) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(gpu.meshPipeline);
            pass.setBindGroup(0, bgMesh);
            pass.setBindGroup(1, gpu.bindGroup1);
            pass.dispatchWorkgroups(meshSet.size);
            pass.end();
            // Mark meshed chunks. CS_GENERATED -> CS_MESHING -> CS_MESHED (post-pass).
            for (const h of meshSet) cm.setState(h, W.CS_MESHED);
        }

        // FINALIZE pass — always dispatch over MAX_ACTIVE_CHUNKS workgroups.
        // Each invocation checks one slot in chunkJobs (out-of-bounds handled internally).
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(gpu.finalizePipeline);
            pass.setBindGroup(0, bgActive);
            pass.setBindGroup(1, gpu.bindGroup1);
            // ponytail: dispatch over MAX_ACTIVE_CHUNKS workgroups (64 invokers each).
            // Acceptable since most invocations early-out (no chunk job in slot).
            pass.dispatchWorkgroups(Math.ceil(W.MAX_ACTIVE_CHUNKS / 64));
            pass.end();
        }

        // RENDER pass.
        // Depth texture (re)create on size mismatch.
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
        renderPass.setPipeline(gpu.renderPipeline);
        renderPass.setBindGroup(0, gpu.bgRender);
        renderPass.setBindGroup(1, gpu.bindGroup1);
        // ponytail: WebGPU core has no multiDrawIndirect / drawIndirectCount
        // (Vulkan had vkCmdDrawIndirectCount). drawBuf layout: [drawCount:u32
        // atomic, _pad0, _pad1, _pad2, cmds...]. drawIndirect(drawBuf, 0) would
        // read header as DrawCmd{vertexCount=drawCount, instanceCount=0,...}
        // → instanceCount=0 → draws nothing → black screen.
        // Workaround: CPU knows active count (buildActiveList), step by
        // DRAW_CMD_BYTES from cmds[0] (offset 16). Finalize.wgsl writes cmds
        // in same order as activeJobs walk via atomicAdd cursor 0..N-1.
        // Ceiling: N drawIndirect calls per frame (~hundreds). Upgrade path:
        // request 'chromium-experimental-multi-draw' device feature when
        // widely available.
        const drawCmdHeader = 16;  // 4 u32: drawCount + 3 pad
        p.drawCalls = activeJobs.handles.length;
        // Approx total verts: each active chunk may have up to MAX_VERTS_PER_CHUNK
        // verts. Actual count lives in drawBuf (GPU), would need readback. Use the
        // capped budget as upper-bound indicator for F3 — good enough for spotting
        // draw-call explosion vs vertex-bottleneck patterns.
        p.drawVerts = activeJobs.handles.length * W.MAX_VERTS_PER_CHUNK;
        for (let i = 0; i < activeJobs.handles.length; i++) {
            renderPass.drawIndirect(gpu.drawBuf, drawCmdHeader + i * W.DRAW_CMD_BYTES);
        }
        // Block-outline wireframe: 12 cube edges = 24 verts (line-list). Same
        // render pass + same bound bgRender/bindGroup1; just swap pipeline and
        // issue a 24-vert non-indirect draw. Outline shader reads selX/selY/selZ
        // from the FrameUbo uploaded above; NaN sentinel = clip offscreen.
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

    // CPU-side raycast against cpuVoxels mirror. Returns hit chunk handle + local
    // voxel, plus the air voxel immediately before (for placement). Returns null
    // if no hit within REACH, or if any chunk along the ray lacks CPU voxels
    // (caller should retry next frame after readback finishes).
    raycastVoxel(): { hitHandle: number; hitLx: number; hitLy: number; hitLz: number;
                      prevHandle: number | null; prevLx: number; prevLy: number; prevLz: number } | null {
        const origin = this.camera.pos;
        const dir = this.camera.forward();
        // ponytail: closure captures `this` — needed because isSolid callback
        // must read cpuVoxels + chunk manager state per voxel queried.
        const self = this;
        const hit = W.ddaRaycast(origin, dir, REACH, (wx, wy, wz) => {
            const cx = W.worldToChunk(wx);
            const cy = W.worldToChunk(wy);
            const cz = W.worldToChunk(wz);
            const h = self.cm.find({ x: cx, y: cy, z: cz });
            if (h === null) return false;
            const vox = self.cpuVoxels.get(h);
            if (!vox) return false;  // no mirror yet; treat as air (raycast passes through)
            const lx = W.worldToLocal(wx);
            const ly = W.worldToLocal(wy);
            const lz = W.worldToLocal(wz);
            return vox[W.voxelIndex(lx, ly, lz)] !== W.BLOCK_AIR;
        });
        if (!hit) return null;
        // Resolve prev voxel's chunk handle (could differ from hit chunk if hit
        // is on a chunk boundary). prev may be null when the air block above
        // the hit is in an unallocated chunk (e.g. clicking top-of-world from
        // above — prev is y=64 in chunk dy=4, not allocated). breakBlock only
        // needs hitHandle; placeBlock checks prevHandle separately.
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

    // Returns the world-space block coords the camera is currently targeting,
    // or null if no hit / cpuVoxels mirror cold. Used by the block-outline
    // shader path (selX/selY/selZ FrameUbo slots). ponytail: DDA internally
    // floors hit coords to integer voxel indices — exactly what the outline
    // cube needs as its corner origin.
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

    // Break (mine) the block under the crosshair. Returns true if applied.
    // Returns false if raycast missed, or if CPU mirror not yet populated for
    // the target chunk (caller should retry next frame).
    breakBlock(): boolean {
        const hit = this.raycastVoxel();
        if (!hit) return false;
        const vox = this.ensureCpuVoxels(hit.hitHandle);
        if (!vox) return false;
        vox[W.voxelIndex(hit.hitLx, hit.hitLy, hit.hitLz)] = W.BLOCK_AIR;
        this.writeVoxelChunk(hit.hitHandle);
        // Neighbors may now have newly-exposed faces; mark them dirty too.
        this.markChunkAndNeighborsDirty(hit.hitHandle);
        return true;
    }

    // Place `blockId` at the air voxel just before the ray hit. Returns false
    // if no hit, no air-prev slot, or mirror unavailable.
    placeBlock(blockId: number): boolean {
        const hit = this.raycastVoxel();
        if (!hit) return false;
        if (hit.prevHandle === null) return false;  // air block above hit in unallocated chunk
        const vox = this.ensureCpuVoxels(hit.prevHandle);
        if (!vox) return false;
        // Don't overwrite existing solid (shouldn't happen since prev was an
        // air voxel by DDA construction, but defensive).
        const idx = W.voxelIndex(hit.prevLx, hit.prevLy, hit.prevLz);
        if (vox[idx] !== W.BLOCK_AIR) return false;
        vox[idx] = blockId;
        this.writeVoxelChunk(hit.prevHandle);
        this.markChunkAndNeighborsDirty(hit.prevHandle);
        return true;
    }

    // Mark chunk + up to 6 axis neighbors dirty (face culling edge case).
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

    // Prewarm mirror for chunks likely to be under the crosshair. Picks chunks
    // in expanding rings outward from camera chunk; prioritizes un-mirrored
    // already-meshed chunks. Calls scheduleReadback which self-gates (1 in
    // flight at a time). Walks in a toroidal spiral so all chunks eventually
    // get mirrored after a bounded number of frames at any camera position.
    prewarmVoxels(): void {
        if (this.pendingReadbacks.size >= this.MAX_INFLIGHT_READBACKS) return;
        const cx = W.worldToChunk(this.camera.pos[0]);
        const cz = W.worldToChunk(this.camera.pos[2]);
        // bug_hunt_15: Y anchor must be the surface, not player Y. Player hovers
        // at y=100 during spawn resolution (playerChunkY=6); chunks allocate
        // at surfaceAnchorY=0 (chunkY 0..-5..2). Prewarm searched player-y ring
        // and found nothing → mirror stayed cold → findSpawnY returned null
        // forever → loader stuck at 100%.
        const cy = this.playerSpawned
            ? W.worldToChunk(this.camera.pos[1])
            : W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        // bug_hunt_16: prewarm dy was -3..+3 (7 levels) but findSpawnY scans
        // dy -5..+2. Aligned: prewarm dy -8..+8 (17 levels) mirroring allocation.
        // Fill the parallel pool each frame (was: bail after first hit).
        for (let r = 0; r <= 3; r++) {
            for (let dy = -8; dy <= 8; dy++) {
                for (let dx = -r; dx <= r; dx++) {
                    for (let dz = -r; dz <= r; dz++) {
                        if (this.pendingReadbacks.size >= this.MAX_INFLIGHT_READBACKS) return;
                        // shell constraint applies to x/z only; dy is fixed
                        // 17-level range, not part of radius ring.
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

    // CC: IHeightMap prewarm — fill heightmap mirror for chunks in spawn scan
    // area (5x5 XZ at cy=0 surface level). bug_hunt_23: spawn from heightmap
    // resolves 5x faster than from voxel mirror (1KB readback/chunk vs 16KB).
    // Called from main loop while spawn unresolved.
    prewarmHeightmaps(): void {
        if (this.pendingHeightmapReadbacks.size >= this.MAX_INFLIGHT_HEIGHTMAP_READBACKS) return;
        const cx = W.worldToChunk(this.camera.pos[0]);
        const cz = W.worldToChunk(this.camera.pos[2]);
        const cy = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);  // surface chunks only for spawn
        // bug_hunt_37: was cy-only (1 level). New tectonic continent bands push
        // surface above sea level (mountain band scales 6-source sum × 1.5 +
        // weathering); surface worldY can reach 100+ → chunk cy=6+. Scan the
        // spawn-relevant slab (cy..cy+8) so HM mirror covers the full scan range.
        for (let dy = 0; dy <= 8; dy++) {
            for (let dx = -2; dx <= 2; dx++) {
                for (let dz = -2; dz <= 2; dz++) {
                    if (this.pendingHeightmapReadbacks.size >= this.MAX_INFLIGHT_HEIGHTMAP_READBACKS) return;
                    const h = this.cm.find({ x: cx + dx, y: cy + dy, z: cz + dz });
                    if (h === null) continue;
                    if (this.cpuHeightmaps.has(h)) continue;
                    if (this.pendingHeightmapReadbacks.has(h)) continue;
                    const st = this.cm.getState(h);
                    // Heightmap is written by gen.wgsl; safe to read once state >= GENERATED.
                    if (st < W.CS_GENERATED) continue;
                    this.scheduleHeightmapReadback(h);
                }
            }
        }
    }
    // Find highest solid block Y in a small area around (worldX, worldZ).
    // Scans cpuVoxels mirror for chunks within RADIUS chunks of (cx, cz).
    // Returns maxY of any solid found; null only if no chunk has solid yet.
    // ponytail: previously bailed (returned null) on ANY cold chunk in scan
    // area, requiring full mirror coverage of a 5x5x17 = 425-chunk ring before
    // spawn could resolve. Now skips cold chunks and returns what's available
    // — once ANY solid block is found, spawn resolves. Surface chunks warm
    // first (prewarm priority), so first chunk to warm = ground under player.
    findSpawnY(worldX: number, worldZ: number, radius: number = 2): number | null {
        const cx = W.worldToChunk(worldX);
        const cz = W.worldToChunk(worldZ);
        const surfaceAnchorY = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        let maxY: number | null = null;
        let scanned = 0, cold = 0, solidFound = 0;
        for (let dz = -radius; dz <= radius; dz++) {
            for (let dx = -radius; dx <= radius; dx++) {
                for (let dy = -8; dy <= 8; dy++) {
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
        // ponytail: diagnostic — surfaces why spawn isn't resolving.
        // Drop once spawn reliably picks up surface chunks.
        if (maxY === null) {
            console.log(`[spawn-debug] scan=${scanned} cold=${cold} solid=${solidFound} mirror=${this.cpuVoxels.size}`);
        }
        return maxY;
    }

    // CC: IHeightMap fast-path spawn. Reads cpuHeightmaps mirror (1KB/chunk)
    // for chunks at cy=0..+3 in a 5x5 area around (worldX, worldZ). Returns
    // worldY+1 of highest non-sentinel heightmap entry, or null if all cold.
    // bug_hunt_23: spawn resolves in 1-2 frames instead of 5-8 (8KB readback
    // for 8 surface chunks vs 16-256KB+ for voxel mirror of full column).
    // Caller (main.ts) calls this first; falls back to findSpawnY if null.
    findSpawnYFromHeightmap(worldX: number, worldZ: number, radius: number = 2): number | null {
        const cx = W.worldToChunk(worldX);
        const cz = W.worldToChunk(worldZ);
        const surfaceAnchorY = W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        let maxY: number | null = null;
        let scanned = 0, cold = 0, solidFound = 0;
        // Scan cy=0..+8 (9 levels): surface lives in chunk cy=0..3 (worldY 0..63)
        // since surfaceAnchorY=0 + ELEV_MULT=14 gives mean ~y=44 → worldY 44 ≈
        // chunk cy=2..3. bug_hunt_37: bumped from 4 (cy=0..3) to 9 levels —
        // continent-band mountain surfaces can push worldY above 63 (the old
        // cap) when CONTINENT_MOUNT_MULT=1.5 amplifies the 6-source sum.
        for (let dy = 0; dy <= 8; dy++) {
            for (let dz = -radius; dz <= radius; dz++) {
                for (let dx = -radius; dx <= radius; dx++) {
                    const h = this.cm.find({ x: cx + dx, y: surfaceAnchorY + dy, z: cz + dz });
                    if (h === null) continue;
                    scanned++;
                    const hm = this.cpuHeightmaps.get(h);
                    if (!hm) { cold++; continue; }
                    // Scan all 16x16 columns; pick max non-sentinel worldY.
                    for (let i = 0; i < W.COLUMN_HEIGHTMAP_PER_CHUNK; i++) {
                        const v = hm[i];
                        if (v === W.HEIGHTMAP_SENTINEL) continue;
                        // v = stored worldY + 1024 offset (gen.wgsl:HEIGHTMAP_Y_OFFSET).
                        // u32 → JS number implicit coercion; v is 512..1664 (always positive
                        // small integer for valid terrain Y range -512..640). Subtraction
                        // yields original worldY - 1024.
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
        return maxY === null ? null : maxY + 1;  // +1 = stand on top
    }
}
