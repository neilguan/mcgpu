// src/engine.ts
// Frame loop. Per frame: allocate near chunks, build job lists, dispatch
// gen -> mesh -> finalize compute passes, then render pass with drawIndirect.
import * as W from './world';
import * as C from './camera';
import * as CM from './chunk_manager';
import * as G from './gpu';
export const RENDER_RADIUS = 9;        // bug_hunt_53: kept (cube 19·15·19=5415 ≤ pool 5461).
export const RENDER_RADIUS_Y = 7;      // bug_hunt_53: 8→7 (ChunkVertex 24B shrunk pool 6553→5461).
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

    // Allocate chunks within RENDER_RADIUS of the player's current chunk.
    // Evicts any chunk outside the render cube. Runs once per chunk crossing.
    maybeAllocateNearbyChunks(): void {
        const pcx = W.worldToChunk(this.camera.pos[0]);
        const pcy = W.worldToChunk(this.camera.pos[1]);
        const pcz = W.worldToChunk(this.camera.pos[2]);

        if (pcx === this.lastPlayerChunk[0]
            && pcy === this.lastPlayerChunk[1]
            && pcz === this.lastPlayerChunk[2]) return;

        this.lastPlayerChunk = [pcx, pcy, pcz];

        const r = RENDER_RADIUS;
        const rY = RENDER_RADIUS_Y;
        const anchorY = this.playerSpawned ? pcy : W.worldToChunk(TECTONIC_BASE_SURFACE_WORLD);
        const quiet = new URLSearchParams(location.search).has('quiet');

        // Evict: free every allocated chunk outside the render cube.
        let freed = 0;
        const toFree: Array<{x: number; y: number; z: number}> = [];
        for (const [key] of this.cm.coordToHandle) {
            const parts = key.split(',');
            const cx = parseInt(parts[0], 10);
            const cy = parseInt(parts[1], 10);
            const cz = parseInt(parts[2], 10);
            if (Math.abs(cx - pcx) > r
                || Math.abs(cz - pcz) > r
                || Math.abs(cy - anchorY) > rY) {
                toFree.push({x: cx, y: cy, z: cz});
            }
        }
        for (const c of toFree) {
            if (this.cm.free(c)) freed++;
        }

        // Drop stale mirrors for freed chunks.
        const live = new Set<number>();
        for (const h of this.cm.coordToHandle.values()) live.add(h);
        for (const h of [...this.cpuVoxels.keys()])      if (!live.has(h)) this.cpuVoxels.delete(h);
        for (const h of [...this.cpuHeightmaps.keys()])  if (!live.has(h)) this.cpuHeightmaps.delete(h);
        for (const h of [...this.dirtyVoxels.keys()])    if (!live.has(h)) this.dirtyVoxels.delete(h);

        // Allocate new chunks within render cube.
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
        const genJobs = cm.buildJobList(W.CS_GENERATING);
        const meshJobs = cm.buildJobList(W.CS_GENERATED)
                          .handles.concat(cm.buildJobList(W.CS_DIRTY).handles);
        const activeJobs = cm.buildActiveList();
        p.jobListUs = (performance.now() - t) * 1000;
        p.genChunks = genJobs.handles.length;
        p.meshChunks = meshJobs.length;
        p.activeChunks = activeJobs.handles.length;
        // bench: cumulative chunks dispatched since benchStartMs.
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
                `gen=${genJobs.handles.length} mesh=${meshJobs.length} ` +
                `active=${activeJobs.handles.length} ` +
                `states[GEN,GENED,MESHED,DIRTY]=${counts[1]},${counts[2]},${counts[4]},${counts[5]}`);
        }

        t = performance.now();
        device.queue.writeBuffer(gpu.jobListGen, 0, genJobs.ssbo as unknown as BufferSource);
        device.queue.writeBuffer(gpu.jobListMesh, 0, new Uint32Array(meshJobs) as unknown as BufferSource);
        device.queue.writeBuffer(gpu.jobListActive, 0, activeJobs.ssbo as unknown as BufferSource);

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

        if (genJobs.handles.length > 0) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(gpu.genPipeline);
            pass.setBindGroup(0, bgGen);
            pass.setBindGroup(1, gpu.bindGroup1);
            pass.dispatchWorkgroups(genJobs.handles.length);
            pass.end();
            for (const h of genJobs.handles) cm.setState(h, W.CS_GENERATED);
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
        renderPass.setPipeline(gpu.renderPipeline);
        renderPass.setBindGroup(0, gpu.bgRender);
        renderPass.setBindGroup(1, gpu.bindGroup1);
        const drawCmdHeader = 16;
        p.drawCalls = activeJobs.handles.length;
        p.drawVerts = activeJobs.handles.length * W.MAX_VERTS_PER_CHUNK;
        for (let i = 0; i < activeJobs.handles.length; i++) {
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
