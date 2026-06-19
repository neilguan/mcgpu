// shaders/gen.comp.glsl
// GPU chunk terrain generation. Writes voxel ids into the voxel arena SSBO.
// One workgroup per chunk (local_size 16x16x1 = 256 invocations, each writes 16 z-cells).
// Dispatched as (N, 1, 1) where N = number of chunks to gen this frame.
// Each workgroup reads its chunk handle from chunkJobs.chunkHandles[gl_WorkGroupID.x].
//
// Stage transitions:
//   CPU sets state=GENERATING and pushes handle into chunkJobs.
//   GPU gen shader sees state=GENERATING, runs, on exit atomics state=GENERATED.
//
// Depth bands (in world Y):
//   worldY > 0     : surface (grass/dirt/stone) with caves & ores
//   worldY < 0      : deepslate band
//   worldY < -64    : bigger caves, more ores, magma veins
//   worldY < -256   : bedrock-veined deep core + netherrack pockets

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_shader_8bit_storage  : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_nonuniform_qualifier : enable
#include "common.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(push_constant) uniform PC {
    uint jobCount;
    uint jobOffset;
} pc;

// Hash
uint hash3(uvec3 p) {
    p = ((p >> 16u) ^ p) * uvec3(0x45d9f3bu);
    p = ((p >> 16u) ^ p) * uvec3(0x45d9f3bu);
    p = (p >> 16u) ^ p;
    return p.x ^ (p.y * 1973u) ^ (p.z * 9277u);
}
float hash01(uvec3 p) {
    return float(hash3(p) & 0x00ffffffu) / 16777215.0;
}

vec3 grad3(uvec3 i) {
    uint h = hash3(i) & 15u;
    float f = float(h & 1u) * 2.0 - 1.0;
    if (h < 4u)        return vec3(f, 0, 0);
    else if (h < 8u)   return vec3(0, f, 0);
    else               return vec3(0, 0, f);
}

float fade(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

float perlin3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = vec3(fade(f.x), fade(f.y), fade(f.z));
    float n000 = dot(grad3(uvec3(i+vec3(0,0,0))), f-vec3(0,0,0));
    float n100 = dot(grad3(uvec3(i+vec3(1,0,0))), f-vec3(1,0,0));
    float n010 = dot(grad3(uvec3(i+vec3(0,1,0))), f-vec3(0,1,0));
    float n110 = dot(grad3(uvec3(i+vec3(1,1,0))), f-vec3(1,1,0));
    float n001 = dot(grad3(uvec3(i+vec3(0,0,1))), f-vec3(0,0,1));
    float n101 = dot(grad3(uvec3(i+vec3(1,0,1))), f-vec3(1,0,1));
    float n011 = dot(grad3(uvec3(i+vec3(0,1,1))), f-vec3(0,1,1));
    float n111 = dot(grad3(uvec3(i+vec3(1,1,1))), f-vec3(1,1,1));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

float fbm(vec3 p, int octaves, float lacunarity, float gain) {
    float sum = 0.0, amp = 0.5, freq = 1.0;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * perlin3(p * freq);
        freq *= lacunarity;
        amp  *= gain;
    }
    return sum;
}

float ridgedFbm(vec3 p, int octaves) {
    float sum = 0.0, amp = 0.5, freq = 1.0;
    for (int i = 0; i < octaves; ++i) {
        float n = 1.0 - abs(perlin3(p * freq));
        sum += amp * n * n;
        freq *= 2.0;
        amp  *= 0.5;
    }
    return sum;
}

uint8_t pickOre(ivec3 wpos, bool deep) {
    float oreNoise = hash01(uvec3(wpos + 1337));
    if (deep) {
        if      (oreNoise > 0.9990) return uint8_t(52); // deepslate diamond
        else if (oreNoise > 0.997)  return uint8_t(51); // deepslate gold
        else if (oreNoise > 0.993)  return uint8_t(55); // deepslate redstone
        else if (oreNoise > 0.986)  return uint8_t(50); // deepslate iron
        else if (oreNoise > 0.978)  return uint8_t(49); // deepslate coal
        else if (oreNoise > 0.968)  return uint8_t(54); // deepslate lapis
        else if (oreNoise > 0.962)  return uint8_t(56); // deepslate copper
        else if (oreNoise > 0.958)  return uint8_t(53); // deepslate emerald
    } else {
        if      (oreNoise > 0.9985) return uint8_t(42); // diamond
        else if (oreNoise > 0.996)  return uint8_t(41); // gold
        else if (oreNoise > 0.990)  return uint8_t(45); // redstone
        else if (oreNoise > 0.980)  return uint8_t(40); // iron
        else if (oreNoise > 0.970)  return uint8_t(39); // coal
        else if (oreNoise > 0.960)  return uint8_t(44); // lapis
        else if (oreNoise > 0.955)  return uint8_t(46); // copper
        else if (oreNoise > 0.950)  return uint8_t(43); // emerald
    }
    return uint8_t(0);
}

void main() {
    uvec3 local = gl_LocalInvocationID.xyz;
    if (local.z != 0) return;  // 2D workgroup; each invocation writes 16 z-cells.

    uint jobIdx = gl_WorkGroupID.x;
    if (jobIdx >= pc.jobCount) return;

    uint chunkIdx = chunkJobs.chunkHandles[pc.jobOffset + jobIdx];
    if (chunkIdx >= MAX_CHUNKS) return;

    ChunkInfo ci = chunkTable.chunks[chunkIdx];
    if (ci.state != CS_GENERATING) return;

    ivec3 chunkCoord = ci.coord;
    uint slot = ci.slot;
    ivec3 worldBase = chunkCoord * ivec3(CHUNK_DIM);

    uint lx = local.x;
    uint lz = local.y;

    vec2 colPos = vec2(worldBase.x + int(lx), worldBase.z + int(lz));
    float cont  = fbm(vec3(colPos * 0.00125, 0.0), 4, 2.0, 0.5);
    float elev  = fbm(vec3(colPos * 0.006, 0.0), 5, 2.0, 0.5);
    float mount = ridgedFbm(vec3(colPos * 0.0025, 0.0), 4);

    int surfaceHeight = 64 + int(cont * 32.0 + elev * 16.0 + mount * mount * 80.0);

    for (uint ly = 0; ly < CHUNK_DIM; ++ly) {
        ivec3 wpos = worldBase + ivec3(lx, ly, lz);
        int  worldY = wpos.y;
        uint vIdx = slot * CHUNK_VOL + voxelIndex(uvec3(lx, ly, lz));

        uint8_t blockId = uint8_t(BLOCK_AIR);

        int depthBelowSurface = surfaceHeight - worldY;

        if (worldY <= surfaceHeight) {
            // Surface
            if (depthBelowSurface == 0) {
                int seaLevel = 60;
                if (worldY <= seaLevel)        blockId = uint8_t(5);  // sand
                else if (worldY > 110)         blockId = uint8_t(25); // snow
                else                           blockId = uint8_t(3);  // grass_block
            }
            else if (depthBelowSurface <= 3) {
                blockId = uint8_t(2); // dirt
            }
            else {
                if (worldY > 0)               blockId = uint8_t(1);  // stone
                else                          blockId = uint8_t(47); // deepslate
                // Deep core accents (very deep)
                if (worldY < -256) {
                    if (hash01(uvec3(wpos)) > 0.997)        blockId = uint8_t(57); // netherrack
                    else if (hash01(uvec3(wpos+7)) > 0.995) blockId = uint8_t(58); // magma
                }
            }

            // Caves
            float caveScale = 0.025 + max(0.0, float(-worldY)) * 0.00012;
            float caveNoise = ridgedFbm(vec3(wpos) * caveScale, 3);
            float caveThreshold = 0.55 + max(0.0, float(-worldY)) * 0.0007;
            if (caveNoise > caveThreshold && depthBelowSurface > 0) {
                blockId = uint8_t(BLOCK_AIR);
                // Lava fill at depth.
                if (worldY < -48 && depthBelowSurface > 8) {
                    blockId = uint8_t(21); // lava
                }
            }

            // Ores
            if (blockId == uint8_t(1) || blockId == uint8_t(47)) {
                uint8_t ore = pickOre(wpos, worldY < 0);
                if (ore != uint8_t(0)) blockId = ore;
            }
        }

        // Bedrock veins at extreme depth.
        if (worldY < -512 && hash01(uvec3(wpos + 99)) > 0.997) {
            blockId = uint8_t(10);
        }

        voxelArena.voxels[vIdx] = blockId;
    }

    barrier();

    // First invocation of workgroup flips chunk state to GENERATED.
    if (local.x == 0 && local.y == 0) {
        atomicExchange(chunkTable.chunks[chunkIdx].state, CS_GENERATED);
    }
}
