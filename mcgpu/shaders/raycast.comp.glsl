// shaders/raycast.comp.glsl
// DDA voxel raycast from camera position along forward vector. Writes the first
// solid voxel hit (and its face normal) into the raycast result SSBO.
//
// Dispatched with a single workgroup of 1 invocation per frame.
// All math is integer DDA so we never have to chase floating-point edge cases.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_shader_8bit_storage  : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_nonuniform_qualifier  : enable
#include "common.glsl"

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

// Maximum ray length in voxels (≈ reach distance).
const uint MAX_RAY_STEPS = 256;

// ChunkInfo has slot + coord; we need to find a chunk by coordinate.
// For v1, the raycast walks linearly through chunkTable looking for a chunk with
// matching coord. This is slow but acceptable for a single ray per frame.
// (A future optimization: add a coord→handle hashmap SSBO.)
uint findChunkByCoord(in ivec3 coord, out ChunkInfo found) {
    for (uint i = 0; i < MAX_ACTIVE_CHUNKS; ++i) {
        ChunkInfo ci = chunkTable.chunks[i];
        if (ci.state == CS_EMPTY) continue;
        if (ci.coord.x == coord.x && ci.coord.y == coord.y && ci.coord.z == coord.z) {
            found = ci;
            return i;
        }
    }
    return 0xFFFFFFFFu;
}

// Sample a world voxel: returns (block_id << 8) | (did_find_chunk).
// If the chunk is not loaded, returns 0 (treat as empty).
uint8_t sampleWorldVoxel(ivec3 wpos) {
    ivec3 chunkCoord = wpos / ivec3(CHUNK_DIM);
    if (wpos.x < 0) chunkCoord.x -= 1;
    if (wpos.y < 0) chunkCoord.y -= 1;
    if (wpos.z < 0) chunkCoord.z -= 1;
    ivec3 local = wpos - chunkCoord * ivec3(CHUNK_DIM);

    ChunkInfo ci;
    uint h = findChunkByCoord(chunkCoord, ci);
    if (h == 0xFFFFFFFFu) return uint8_t(0);
    if (ci.state < CS_GENERATED) return uint8_t(0);

    return voxelArena.voxels[ci.slot * CHUNK_VOL + voxelIndex(uvec3(local))];
}

void main() {
    // Initialize result as "no hit".
    raycastBuf.r.didHit    = 0u;
    raycastBuf.r.chunkIdx  = 0xFFFFFFFFu;
    raycastBuf.r.voxelX    = 0u;
    raycastBuf.r.voxelY    = 0u;
    raycastBuf.r.voxelZ    = 0u;
    raycastBuf.r.normal    = 0xFFFFFFFFu;
    raycastBuf.r.blockId   = 0u;

    vec3 origin = frame.camPos.xyz;
    // Reconstruct world-space forward direction by unprojecting the near and far
    // plane centers. Vulkan depth range is [0, 1].
    vec4 nearH = frame.invViewProj * vec4(0.0, 0.0, 0.0, 1.0);
    vec4 farH  = frame.invViewProj * vec4(0.0, 0.0, 1.0, 1.0);
    vec3 near = nearH.xyz / nearH.w;
    vec3 far  = farH.xyz / farH.w;
    vec3 forward = normalize(far - near);

    // Fast voxel DDA traversal.
    ivec3 p = ivec3(floor(origin));
    vec3 rayDir = forward;
    ivec3 step;
    vec3 tMax;
    vec3 tDelta;
    for (int i = 0; i < 3; ++i) {
        if (rayDir[i] > 0.0) {
            step[i] = 1;
            tMax[i] = (float(p[i]) + 1.0 - origin[i]) / rayDir[i];
        } else if (rayDir[i] < 0.0) {
            step[i] = -1;
            tMax[i] = (float(p[i]) - origin[i]) / rayDir[i];
        } else {
            step[i] = 0;
            tMax[i] = 1.0e30;
        }
        tDelta[i] = abs(1.0 / rayDir[i]);
    }

    uint lastStepAxis = 3;  // 0/1/2 = last step axis; 3 = none yet.
    for (uint i = 0; i < MAX_RAY_STEPS; ++i) {
        uint8_t block = sampleWorldVoxel(p);
        if (block != uint8_t(BLOCK_AIR)) {
            // Hit! Find the chunk owning this voxel and write the result.
            ivec3 chunkCoord = p / ivec3(CHUNK_DIM);
            if (p.x < 0) chunkCoord.x -= 1;
            if (p.y < 0) chunkCoord.y -= 1;
            if (p.z < 0) chunkCoord.z -= 1;
            ivec3 local = p - chunkCoord * ivec3(CHUNK_DIM);

            ChunkInfo ci;
            uint h = findChunkByCoord(chunkCoord, ci);
            raycastBuf.r.didHit    = 1u;
            raycastBuf.r.chunkIdx  = h;
            raycastBuf.r.voxelX    = uint(local.x);
            raycastBuf.r.voxelY    = uint(local.y);
            raycastBuf.r.voxelZ    = uint(local.z);
            raycastBuf.r.normal    = lastStepAxis == 3 ? 0xFFFFFFFFu : (lastStepAxis * 2u + (uint(step[lastStepAxis]) > 0u ? 0u : 1u));
            raycastBuf.r.blockId   = uint(block);
            return;
        }

        // Advance to next voxel.
        if (tMax.x < tMax.y && tMax.x < tMax.z) {
            p.x += step.x;
            tMax.x += tDelta.x;
            lastStepAxis = 0;
        } else if (tMax.y < tMax.z) {
            p.y += step.y;
            tMax.y += tDelta.y;
            lastStepAxis = 1;
        } else {
            p.z += step.z;
            tMax.z += tDelta.z;
            lastStepAxis = 2;
        }
    }
    // No hit; result stays as initialized above.
}
