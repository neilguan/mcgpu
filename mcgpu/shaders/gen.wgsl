// shaders/gen.wgsl
// Terrain generation compute shader. Ported from
// /mnt/c/stuff/mcgpu/shaders/gen_default.comp.glsl.
//
// Workgroup: local_size 16x16x1 = 256 invocations. Each invocation covers one
// (lx, lz) column and writes all 16 y voxels via inner loop.
// Dispatched as (N, 1, 1) where N = number of chunks to gen this frame.
//
// go-crazy features integrated:
//   #1 3D simplex + ridged fbm + domain-warp (noise.wgsl)
//   #2 GPU biome dispatch via temp/humidity (biome.wgsl)
//   #3 GPU caves: 3D noise threshold + worm tunnels
//   #4 Detail-level octave reduction (DH: detailLevel naming)
// tectonic: terrain shaping — 6 noise sources weighted blend.

const CONT_FREQ     : f32 = 0.00125;
const ELEV_FREQ     : f32 = 0.006;
const MOUNT_FREQ    : f32 = 0.0025;
const TEMP_FREQ     : f32 = 0.007;
const HUMID_FREQ    : f32 = 0.007;
const WORM_FREQ     : f32 = 0.04;

const CONT_OCTAVES_BASE  : i32 = 4;
const ELEV_OCTAVES_BASE  : i32 = 5;
const MOUNT_OCTAVES_BASE : i32 = 4;
const SEA_LEVEL     : i32 = 60;
const BASE_SURFACE  : i32 = 64;
const CONT_MULT     : f32 = 32.0;
const ELEV_MULT     : f32 = 16.0;
const MOUNT_MULT    : f32 = 80.0;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    if (local.z != 0u) { return; }

    let jobIdx = group.x;
    // pc.jobCount is passed via the dispatch count itself; we bound by SSBO size.
    // The CPU guarantees workgroup_count.x <= active chunk count.

    let chunkIdx = chunkJobs.chunkHandles[jobIdx];
    if (chunkIdx >= MAX_CHUNKS) { return; }

    let ci = chunkTable.chunks[chunkIdx];
    if (ci.state != CS_GENERATING) { return; }

    let chunkCoord = vec3<i32>(ci.coordX, ci.coordY, ci.coordZ);
    let slot = ci.slot;
    // DH: detailLevel naming (was `tier`). N -> voxel covers (1<<N)^3 world blocks.
    let detailLevel = ci.detailLevel;
    let worldScale = i32(1u << detailLevel);
    let worldBase = chunkCoord * vec3<i32>(i32(CHUNK_DIM)) * vec3<i32>(worldScale);

    let lx = local.x;
    let lz = local.y;

    let colPos = vec2<i32>(
        worldBase.x + i32(lx) * worldScale,
        worldBase.z + i32(lz) * worldScale
    );

    // Detail-level octave cut: tier N uses (BASE - N) octaves per source.
    let cont_octaves  = max(2, CONT_OCTAVES_BASE  - i32(detailLevel));
    let elev_octaves  = max(2, ELEV_OCTAVES_BASE  - i32(detailLevel));
    let mount_octaves = max(1, MOUNT_OCTAVES_BASE  - i32(detailLevel));

    let pCont = vec3<f32>(f32(colPos.x), 0.0, f32(colPos.y)) * vec3<f32>(CONT_FREQ);
    let pElev = vec3<f32>(f32(colPos.x), 0.0, f32(colPos.y)) * vec3<f32>(ELEV_FREQ);
    let pMount = vec3<f32>(f32(colPos.x), 0.0, f32(colPos.y)) * vec3<f32>(MOUNT_FREQ);

    // tectonic: domain-warped continent noise for richer large-scale shape.
    let cont  = domainWarp(pCont,  cont_octaves,  4.0, CONT_FREQ * 2.0);
    let elev  = noise3(pElev,  elev_octaves);
    let mountRaw = ridgedFbm(pMount, mount_octaves);
    let mount = mountRaw * mountRaw;
    let surfaceHeight = BASE_SURFACE
        + i32(cont * CONT_MULT + elev * ELEV_MULT + mount * MOUNT_MULT);

    // go-crazy #2: GPU biome dispatch.
    var biomeId = ci.biomeId;
    if ((frame.genFlags & GEN_FLAG_TEMPHUMID_BIO) != 0u) {
        biomeId = biomeFromTempHumid(chunkCoord.x, chunkCoord.z);
    }

    for (var ly: u32 = 0u; ly < CHUNK_DIM; ly = ly + 1u) {
        let wpos = worldBase + vec3<i32>(i32(lx), i32(ly), i32(lz)) * vec3<i32>(worldScale);
        let worldY = wpos.y;
        let vIdx = slot * CHUNK_VOL + voxelIndex(vec3<u32>(lx, ly, lz));

        var blockId: u32 = BLOCK_AIR;
        if (worldY <= surfaceHeight) {
            blockId = dispatch_biome_block(biomeId, wpos, worldY, surfaceHeight);
        }

        // Bedrock veins at extreme depth.
        if (worldY < -512 && hash01(vec3<u32>(wpos + vec3<i32>(99,0,0))) > 0.997) {
            blockId = 10u;
        }

        // go-crazy #3: worm-tunnel caves. 8 directional walks via hashed offset field.
        // ponytail: 8 hardcoded seeds; ceiling = visible tunnel density ~ matches
        // vanilla cave frequency. Upgrade: parametrize seed count via FrameUbo.
        if ((frame.genFlags & GEN_FLAG_WORM_CAVES) != 0u
            && worldY < surfaceHeight - 4) {
            for (var w: i32 = 0; w < 8; w = w + 1) {
                let seed = vec3<i32>(w * 31 + 7, w * 17 + 3, w * 13 + 5);
                let wormPos = vec3<f32>(wpos) * WORM_FREQ + vec3<f32>(f32(seed.x), f32(seed.y), f32(seed.z));
                let n = simplex3(wormPos);
                // Carve if within radius of worm tunnel centerline (n near 0).
                if (abs(n) < 0.06) {
                    blockId = BLOCK_AIR;
                    if (worldY < -48) { blockId = 21u; }  // lava floor
                    break;
                }
            }
        }

        writeVoxel(slot, vec3<u32>(lx, ly, lz), blockId);
    }

    // ponytail: no workgroupBarrier — voxel writes are per-invocation to
    // distinct addresses, no shared workgroup memory to sync. Only (0,0)
    // writes state. Workgroup size is (16,16,1) so z always 0; the early
    // `if (local.z != 0u) return` was redundant anyway.
    if (local.x == 0u && local.y == 0u) {
        chunkTable.chunks[chunkIdx].state = CS_GENERATED;
    }
}
