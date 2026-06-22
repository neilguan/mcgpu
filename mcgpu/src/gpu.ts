// src/gpu.ts
// WebGPU bootstrap + buffer allocation + pipelines + per-frame loop glue.
// Hosts all GPU resources; engine.ts drives the per-frame dispatch sequence.

import * as W from './world';
import * as C from './camera';
import * as CM from './chunk_manager';
import * as B from './blocks';
import { loadAtlasTexture } from './atlas';

// WGSL has no #include — concatenate preamble + parent.
import commonRaw from '../shaders/common.wgsl?raw';
import noiseRaw from '../shaders/noise.wgsl?raw';
import biomeRaw from '../shaders/biome.wgsl?raw';
import genRaw from '../shaders/gen.wgsl?raw';
import meshRaw from '../shaders/mesh.wgsl?raw';
import finalizeRaw from '../shaders/finalize.wgsl?raw';
import vertRaw from '../shaders/vert.wgsl?raw';
import fragRaw from '../shaders/frag.wgsl?raw';
import outlineRaw from '../shaders/outline.wgsl?raw';

const GEN_SHADER = `${commonRaw}\n${noiseRaw}\n${biomeRaw}\n${genRaw}`;
const MESH_SHADER = `${commonRaw}\n${meshRaw}`;
const FINALIZE_SHADER = `${commonRaw}\n${finalizeRaw}`;
const VERT_SHADER = `${commonRaw}\n${vertRaw}`;
const FRAG_SHADER = `${commonRaw}\n${fragRaw}`;
const OUTLINE_SHADER = `${commonRaw}\n${outlineRaw}`;

export interface GpuResources {
    device: GPUDevice;
    context: GPUCanvasContext;
    format: GPUTextureFormat;
    // SSBOs
    voxelArena: GPUBuffer;
    chunkTable: GPUBuffer;
    vertexSSBO: GPUBuffer;
    drawBuf: GPUBuffer;
    blockTableSsbo: GPUBuffer;
    jobListGen: GPUBuffer;
    jobListMesh: GPUBuffer;
    jobListActive: GPUBuffer;
    chunkVertexCounts: GPUBuffer;
    columnHeightmaps: GPUBuffer;  // bug_hunt_23: CC IHeightMap
    lod0CubeMeshed: GPUBuffer;     // bug_hunt_67: per-frag LOD1 discard lookup
    frameUbo: GPUBuffer;
    // Atlas
    atlasTexture: GPUTexture;
    atlasSampler: GPUSampler;
    // Bind group layouts
    bgLayout0: GPUBindGroupLayout;
    bgLayout1: GPUBindGroupLayout;
    bindGroup0: GPUBindGroup;
    bindGroup1: GPUBindGroup;
    bgRender: GPUBindGroup;  // render-pass-only BG: skips binding 2 (rw) to avoid sync-scope conflict with binding 12 (ro)
    // Pipelines
    genPipeline: GPUComputePipeline;
    meshPipeline: GPUComputePipeline;
    finalizePipeline: GPUComputePipeline;
    renderPipeline: GPURenderPipeline;
    renderPipelineLOD1: GPURenderPipeline;
    outlinePipeline: GPURenderPipeline;
    // Block registry
    blockRegistry: B.BlockRegistry;
}

export async function initGpu(canvas: HTMLCanvasElement): Promise<GpuResources> {
    if (!('gpu' in navigator)) {
        throw new Error('WebGPU not supported by this browser.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    // Log adapter.limits so user can verify GPU caps.
    // ponytail: requiredLimits asks adapter for at least these caps. Adapter
    // may grant more (always reports maximum-supported values via adapter.limits).
    const al = adapter.limits;
    console.log(
        `[gpu] adapter.limits: maxBufferSize=${al.maxBufferSize} (${(al.maxBufferSize / 1024 / 1024 / 1024).toFixed(2)}GiB) ` +
        `maxStorageBufferBindingSize=${al.maxStorageBufferBindingSize} (${(al.maxStorageBufferBindingSize / 1024 / 1024 / 1024).toFixed(2)}GiB)`);
    const vertexSSBOBytes = W.MAX_VERTS * W.CHUNK_VERTEX_BYTES;
    if (vertexSSBOBytes > al.maxBufferSize) {
        throw new Error(
            `vertexSSBO needs ${vertexSSBOBytes} bytes but adapter maxBufferSize=${al.maxBufferSize}. ` +
            `Lower MAX_ACTIVE_CHUNKS (currently ${W.MAX_ACTIVE_CHUNKS}) in src/world.ts.`);
    }
    if (vertexSSBOBytes > al.maxStorageBufferBindingSize) {
        throw new Error(
            `vertexSSBO needs ${vertexSSBOBytes} bytes but adapter maxStorageBufferBindingSize=${al.maxStorageBufferBindingSize}. ` +
            `Lower MAX_ACTIVE_CHUNKS (currently ${W.MAX_ACTIVE_CHUNKS}) in src/world.ts.`);
    }
    // bug_hunt_54: indirect-first-instance required for DrawCmd.firstInstance != 0
    // (chunkIdx flows via firstInstance → @builtin(instance_index)). Core spec
    // guarantees firstInstance=0 only; non-zero needs this feature.
    const hasIndirectFirstInstance = adapter.features.has('indirect-first-instance');
    if (!hasIndirectFirstInstance) {
        console.warn('[gpu] adapter lacks "indirect-first-instance" feature — chunkIdx via firstInstance will fail.');
    }
    const device = await adapter.requestDevice({
        requiredFeatures: hasIndirectFirstInstance ? ['indirect-first-instance'] : [],
        requiredLimits: {
            // vertexSSBO (~2GiB) is bound as storage in mesh pass; bump cap.
            maxStorageBufferBindingSize: vertexSSBOBytes,
            // Single largest buffer we create = vertexSSBO. Adapter cap = 2GiB.
            maxBufferSize: vertexSSBOBytes,
        },
    });

    const context = canvas.getContext('webgpu')!;
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
        device,
        format,
        alphaMode: 'opaque',
    });

    const blockRegistry = B.loadBlockRegistry();
    // bug_hunt_10: 1 voxel per u32 (was 4 packed per u32 → race erased 3 of 4
    // X-columns). 4x memory cost (2MB→8MB); trivial.
    const voxelArenaBytes = W.MAX_CHUNKS * W.CHUNK_VOL * 4;

    // SSBO allocations
    // bug_hunt_9: voxelArena needs COPY_SRC for break/place readback
    // (copyBufferToBuffer requires COPY_SRC on source buffer).
    const voxelArena = device.createBuffer({
        size: voxelArenaBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const chunkTable = device.createBuffer({
        size: W.MAX_CHUNKS * W.CHUNK_INFO_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const vertexSSBO = device.createBuffer({
        size: W.MAX_VERTS * W.CHUNK_VERTEX_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
    });
    const drawBuf = device.createBuffer({
        size: 4 * 4 + W.MAX_ACTIVE_CHUNKS * W.DRAW_CMD_BYTES,  // header (4 u32) + cmds
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
    const blockTableSsbo = device.createBuffer({
        size: blockRegistry.ssboData.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(blockTableSsbo, 0, blockRegistry.ssboData as unknown as BufferSource);

    // Job list buffers (one per pass). Use MAX_ACTIVE_CHUNKS u32 per buffer.
    const jobListBytes = W.MAX_ACTIVE_CHUNKS * 4;
    const jobListGen = device.createBuffer({ size: jobListBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const jobListMesh = device.createBuffer({ size: jobListBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const jobListActive = device.createBuffer({ size: jobListBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

    const chunkVertexCounts = device.createBuffer({
        size: W.MAX_CHUNKS * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // CC: IHeightMap SSBO. Per-chunk per-column topmost-non-air-Y.
    // bug_hunt_23: COPY_SRC so host can copyBufferToBuffer for spawn readback.
    const columnHeightmaps = device.createBuffer({
        size: W.MAX_CHUNKS * W.COLUMN_HEIGHTMAP_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // bug_hunt_67: LOD0 cube meshed-state map, ~8KB SSBO indexed by cube-relative
    // (dx,dy,dz) ∈ [-r,+r]³. CPU writes 1/0 per cube slot each frame after
    // allocation. frag.wgsl reads per-LOD1-frag; if corresponding LOD0 chunk is
    // meshed the frag discards (L0 covers the voxel; L1 coarse surface shouldn't
    // show through the LOD0 air pockets at the LOD0/LOD1 boundary).
    const lod0CubeMeshed = device.createBuffer({
        size: W.LOD0_CUBE_SLOTS * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(lod0CubeMeshed, 0, new Uint32Array(W.LOD0_CUBE_SLOTS));

    const frameUbo = device.createBuffer({
        size: W.FRAME_UBO_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Atlas texture + sampler
    const { texture: atlasTexture, sampler: atlasSampler } = await loadAtlasTexture(device);

    // ---- Bind group layouts ----
    // Group 0: storage SSBOs + atlas. Visibility set per-binding.
    const bgLayout0 = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },                          // voxelArena
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },                          // chunkTable
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // vertexSSBO (read_write, compute-only; vert stage uses binding 12 read-only mirror)
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },                          // drawBuf
            { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },                       // atlasSampler
            { binding: 5, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }, // blockTableSsbo
            // binding 6 swaps job list buffer per pass — see BindGroup entry below (jobListActive is the default; we override per-pass via dynamic binding? No — WebGPU bind groups are immutable; need 3 separate BGs.
            // ponytail: 3 separate bind groups for the 3 job-list passes, all sharing other bindings.
            // We'll create bindGroup0_gen (jobListGen), bindGroup0_mesh (jobListMesh), bindGroup0_active (jobListActive).
            // For now layout declares a generic storage binding 6 slot.
            { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },                 // chunkJobs (swap per pass)
            { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },                            // chunkVertexCounts
            // bug_hunt_23: CC IHeightMap SSBO. Written by gen.wgsl, read by
            // engine.findSpawnYFromHeightmap() via copyBufferToBuffer readback.
            { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },                            // columnHeightmaps (rw)
            // bug_hunt_67: LOD0 cube meshed-state map (read-only FRAGMENT-stage lookup).
            // Bound read-only here so compute pass sees consistent layout, but compute
            // shaders don't sample it — only frag.wgsl's lod0MeshedAt() reads.
            { binding: 10, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
            { binding: 11, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },                     // atlasTexture
        ],
    });
    const bgLayout1 = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ],
    });

    // Render pass bind group layout — sparse (WebGPU allows holes).
    // ponytail: separate layout avoids WebGPU sync-scope validation error
    // "Storage(read-write)|Storage(read-only) ... writable usage and another usage
    // in the same synchronization scope". If bgActive (which binds vertexSSBO at
    // binding 2 read_write) were also used in render pass alongside binding 12
    // read_only mirror of vertexSSBO, validation fails. Render pass only needs
    // Render pass only: atlasSampler(4), blockTableSsbo(5), atlasTexture(11),
    // vertexSSBOView(12). bug_hunt_53: voxelArenaRO(13)+chunkTableRO(14) for
    // per-frag AO (FRAGMENT stage reads voxel data).
    // bug_hunt_67: +lod0CubeMeshed(10) for LOD1 frag discard at LOD0 boundary.
    const bgLayout0Render = device.createBindGroupLayout({
        entries: [
            { binding: 4,  visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
            { binding: 5,  visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
            { binding: 10, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
            { binding: 11, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
            { binding: 12, visibility: GPUShaderStage.VERTEX,   buffer: { type: 'read-only-storage' } },
            { binding: 13, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
            { binding: 14, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        ],
    });

    // ---- Bind groups (one per pass due to job-list swap on binding 6) ----
    function makeBindGroup0(jobListBuffer: GPUBuffer): GPUBindGroup {
        return device.createBindGroup({
            layout: bgLayout0,
            entries: [
                { binding: 0, resource: { buffer: voxelArena } },
                { binding: 1, resource: { buffer: chunkTable } },
                { binding: 2, resource: { buffer: vertexSSBO } },
                { binding: 3, resource: { buffer: drawBuf } },
                { binding: 4, resource: atlasSampler },
                { binding: 5, resource: { buffer: blockTableSsbo } },
                { binding: 6, resource: { buffer: jobListBuffer } },
                { binding: 7, resource: { buffer: chunkVertexCounts } },
                { binding: 9, resource: { buffer: columnHeightmaps } },
                { binding: 10, resource: { buffer: lod0CubeMeshed } },
                { binding: 11, resource: atlasTexture.createView() },
            ],
        });
    }
    const bindGroup0 = makeBindGroup0(jobListActive);  // default; engine picks per-pass

    // Render pass bind group — no binding 2 (read_write) to avoid sync-scope conflict.
    // bug_hunt_53: bindings 13/14 = voxelArena + chunkTable, read-only for FRAGMENT.
    // bug_hunt_67: binding 10 = lod0CubeMeshed for LOD1 frag discard.
    const bgRender = device.createBindGroup({
        layout: bgLayout0Render,
        entries: [
            { binding: 4,  resource: atlasSampler },
            { binding: 5,  resource: { buffer: blockTableSsbo } },
            { binding: 10, resource: { buffer: lod0CubeMeshed } },
            { binding: 11, resource: atlasTexture.createView() },
            { binding: 12, resource: { buffer: vertexSSBO } },
            { binding: 13, resource: { buffer: voxelArena } },
            { binding: 14, resource: { buffer: chunkTable } },
        ],
    });

    const bindGroup1 = device.createBindGroup({
        layout: bgLayout1,
        entries: [{ binding: 0, resource: { buffer: frameUbo } }],
    });

    // ---- Pipelines ----
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bgLayout0, bgLayout1] });
    const pipelineLayoutRender = device.createPipelineLayout({ bindGroupLayouts: [bgLayout0Render, bgLayout1] });

    const genModule = device.createShaderModule({ code: GEN_SHADER });
    const meshModule = device.createShaderModule({ code: MESH_SHADER });
    const finalizeModule = device.createShaderModule({ code: FINALIZE_SHADER });
    // ponytail: vert + frag kept as separate modules (not concatenated) so each
    // can have its own `@vertex fn main` / `@fragment fn main` entry point.
    // VsOut struct is declared in common.wgsl so both see the same type.
    const vertModule = device.createShaderModule({ code: VERT_SHADER });
    const fragModule = device.createShaderModule({ code: FRAG_SHADER });
    const outlineModule = device.createShaderModule({ code: OUTLINE_SHADER });

    // Diagnostic: dump WGSL compilation errors/warnings to console.
    // ponytail: gate by query string ?debugshaders so prod is silent.
    const debugShaders = new URLSearchParams(location.search).has('debugshaders');
    if (debugShaders) {
        for (const [name, mod] of [
            ['gen', genModule], ['mesh', meshModule], ['finalize', finalizeModule],
            ['vert', vertModule], ['frag', fragModule], ['outline', outlineModule],
        ] as const) {
            const info = await mod.getCompilationInfo();
            for (const m of info.messages) {
                console.warn(`[shader ${name}] ${m.type}: ${m.message} @${m.lineNum}:${m.linePos}`);
            }
        }
    }

    const genPipeline = device.createComputePipeline({
        layout: pipelineLayout,
        compute: { module: genModule, entryPoint: 'main' },
    });
    const meshPipeline = device.createComputePipeline({
        layout: pipelineLayout,
        compute: { module: meshModule, entryPoint: 'main' },
    });
    const finalizePipeline = device.createComputePipeline({
        layout: pipelineLayout,
        compute: { module: finalizeModule, entryPoint: 'main' },
    });

    const renderPipeline = device.createRenderPipeline({
        layout: pipelineLayoutRender,
        vertex: { module: vertModule, entryPoint: 'main' },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
        fragment: { module: fragModule, entryPoint: 'main', targets: [{ format }] },
    });

    // LOD1 render pipeline: same shaders as LOD0 but with depthBias pushing
    // fragments slightly back. LOD0+LOD1 meshes share exact vertex NDC Z on
    // overlapping voxels (same vertex world positions, same projection) →
    // standard depth test alternates per pixel = z-fight. Bias on LOD1 makes
    // its fragments lose the depthCompare 'less' test wherever LOD0 already
    // wrote → LOD0 always wins shared pixels, LOD1 still fills the voxels
    // LOD0 doesn't cover (boundary gap). Draw order-independent (works whether
    // sort puts LOD0 first via dl tiebreak or LOD1 first).
    // ponytail: depthBias 1 + slopeScale 1.0 covers both flat (coplanar)
    // and steep surfaces; values are depth24plus integer units (~2^-24 NDC
    // per unit) so bias=1 is sub-millimeter at game scale. Upgrade path: if
    // large LOD1 surfaces still poke through at grazing angles, raise bias
    // to 2-4 — but visible LOD1/LOD0 transition is the cue, not assumption.
    const renderPipelineLOD1 = device.createRenderPipeline({
        layout: pipelineLayoutRender,
        vertex: { module: vertModule, entryPoint: 'main' },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: {
            format: 'depth24plus',
            depthWriteEnabled: true,
            depthCompare: 'less',
            depthBias: 1,
            depthBiasSlopeScale: 1.0,
            depthBiasClamp: 4,
        },
        fragment: { module: fragModule, entryPoint: 'main', targets: [{ format }] },
    });

    // Outline pipeline: line-list, no cull, depthCompare 'less-equal' so the
    // wireframe shows even at equal depth (slightly inflated cube edges
    // overlap terrain depth but still pass 'lequal'). depthWriteEnabled=false
    // so outline doesn't pollute depth for later passes.
    // Shares pipelineLayoutRender / bgRender so the same bind groups bound for
    // the world pipeline satisfy outline — outline only reads FrameUbo.
    const outlinePipeline = device.createRenderPipeline({
        layout: pipelineLayoutRender,
        vertex: { module: outlineModule, entryPoint: 'vs' },
        primitive: { topology: 'line-list' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
        fragment: { module: outlineModule, entryPoint: 'fs', targets: [{ format }] },
    });

    // Depth texture for render pass.
    // ponytail: stored on context.canvas size; recreated on resize in main.ts.

    return {
        device, context, format,
        voxelArena, chunkTable, vertexSSBO, drawBuf, blockTableSsbo,
        jobListGen, jobListMesh, jobListActive, chunkVertexCounts, columnHeightmaps, lod0CubeMeshed, frameUbo,
        atlasTexture, atlasSampler,
    bgLayout0, bgLayout1,
    bindGroup0, bindGroup1, bgRender,
    genPipeline, meshPipeline, finalizePipeline, renderPipeline, renderPipelineLOD1, outlinePipeline,
    blockRegistry,
    };
}

// ---- Frame UBO upload ----
// row-major mat4 stored as 16-element Float32Array. WGSL mat4x4 is column-major;
// we transpose on the way to the GPU buffer by writing column-major via DataView.
export function writeFrameUbo(
    gpu: GpuResources,
    viewProj: C.Mat4,
    invViewProj: C.Mat4,
    camPos: [number, number, number],
    sunDir: [number, number, number],
    sunIntensity: number,
    fogColor: [number, number, number],
    fogFrameIndex: number,
    nearFar: [number, number],
    viewport: [number, number],
    frameCounter: number,
    playerChunk: [number, number, number],
    genFlags: number,
    selected: [number, number, number] | null,
): void {
    const buf = new ArrayBuffer(W.FRAME_UBO_BYTES);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);

    // Transpose row-major mat4 to column-major for WGSL.
    function writeMat4(offset: number, m: C.Mat4) {
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                f32[offset + c * 4 + r] = m[r * 4 + c];
            }
        }
    }
    writeMat4(W.FU_OFFSET.viewProj, viewProj);
    writeMat4(W.FU_OFFSET.invViewProj, invViewProj);
    f32[W.FU_OFFSET.camPos + 0] = camPos[0];
    f32[W.FU_OFFSET.camPos + 1] = camPos[1];
    f32[W.FU_OFFSET.camPos + 2] = camPos[2];
    f32[W.FU_OFFSET.camPos + 3] = performance.now() / 1000;  // gameTime
    f32[W.FU_OFFSET.sunDir + 0] = sunDir[0];
    f32[W.FU_OFFSET.sunDir + 1] = sunDir[1];
    f32[W.FU_OFFSET.sunDir + 2] = sunDir[2];
    f32[W.FU_OFFSET.sunDir + 3] = sunIntensity;
    f32[W.FU_OFFSET.fogColor_frame + 0] = fogColor[0];
    f32[W.FU_OFFSET.fogColor_frame + 1] = fogColor[1];
    f32[W.FU_OFFSET.fogColor_frame + 2] = fogColor[2];
    f32[W.FU_OFFSET.fogColor_frame + 3] = fogFrameIndex;
    f32[W.FU_OFFSET.nearFar + 0] = nearFar[0];
    f32[W.FU_OFFSET.nearFar + 1] = nearFar[1];
    f32[W.FU_OFFSET.viewport + 0] = viewport[0];
    f32[W.FU_OFFSET.viewport + 1] = viewport[1];
    u32[W.FU_OFFSET.frameCounter] = frameCounter;
    u32[W.FU_OFFSET.playerChunkX] = playerChunk[0];
    u32[W.FU_OFFSET.playerChunkY] = playerChunk[1];
    u32[W.FU_OFFSET.playerChunkZ] = playerChunk[2];
    u32[W.FU_OFFSET.genFlags] = genFlags;
    // Selection coords: 1e9 sentinel when no hit (outline shader clips verts).
    // ponytail: WGSL has no isnan() builtin; use finite sentinel large enough
    // to be unreachable by any valid world coord (far-plane is 4000).
    if (selected === null) {
        f32[W.FU_OFFSET.selX] = 1.0e9;
        f32[W.FU_OFFSET.selY] = 1.0e9;
        f32[W.FU_OFFSET.selZ] = 1.0e9;
    } else {
        f32[W.FU_OFFSET.selX] = selected[0];
        f32[W.FU_OFFSET.selY] = selected[1];
        f32[W.FU_OFFSET.selZ] = selected[2];
    }

    gpu.device.queue.writeBuffer(gpu.frameUbo, 0, buf);
}

// Upload chunk manager arena (whole struct array) to GPU.
export function uploadChunkTable(gpu: GpuResources, cm: CM.ChunkManager): void {
    gpu.device.queue.writeBuffer(gpu.chunkTable, 0, cm.chunks as unknown as BufferSource);
}

// Zero the chunkVertexCounts slot for the given handle (before mesh runs).
export function zeroVertexCount(gpu: GpuResources, handle: number): void {
    const zero = new Uint32Array(1);
    gpu.device.queue.writeBuffer(gpu.chunkVertexCounts, handle * 4, zero);
}

// bug_hunt_46: batched version. Was one writeBuffer per mesh job (=N calls ×
// ~50μs CPU overhead = 300+ms at cube=6553). Single writeBuffer of N u32s at
// the same offsets via Uint32Array.then('sparse write'). ponytail: WebGPU
// queue.writeBuffer needs contiguous range — but chunkVertexCounts is indexed
// by handle (slot index), handles are non-contiguous. So this batches by sort-
// +contiguous-run detection. For typical frame (meshJobs[] handles clustered
// by allocation order), runs are long. Worst case (scattered handles) falls
// back to per-handle, same as before.
export function zeroVertexCountsBatch(gpu: GpuResources, handles: number[]): void {
    if (handles.length === 0) return;
    // Sort + find contiguous runs to write in one call.
    const sorted = handles.slice().sort((a, b) => a - b);
    let runStart = sorted[0];
    let runLen = 1;
    const flush = (start: number, len: number) => {
        const zeros = new Uint32Array(len);
        gpu.device.queue.writeBuffer(gpu.chunkVertexCounts, start * 4, zeros);
    };
    for (let i = 1; i < sorted.length; i++) {
        if (sorted[i] === sorted[i - 1] + 1) {
            runLen++;
        } else {
            flush(runStart, runLen);
            runStart = sorted[i];
            runLen = 1;
        }
    }
    flush(runStart, runLen);
}

// Zero the ENTIRE drawBuf (header + all cmd slots) before finalize runs.
// bug_hunt_43: was only zeroing the 16-byte header. Stale DrawCmd entries
// from last frame persisted in slots N..activeCount-1 when finalize wrote
// fewer commands this frame → CPU drawIndirect loop rendered stale chunks.
// Zeroing all cmds means stale slots have vertexCount=0 → drawIndirect draws
// nothing. Cost: 46KB write/frame (trivial).
export function zeroDrawCount(gpu: GpuResources): void {
    const totalU32 = 4 + W.MAX_ACTIVE_CHUNKS * (W.DRAW_CMD_BYTES / 4);
    const zero = new Uint32Array(totalU32);
    gpu.device.queue.writeBuffer(gpu.drawBuf, 0, zero);
}
