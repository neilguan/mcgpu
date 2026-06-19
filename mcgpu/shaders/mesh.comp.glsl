// shaders/mesh.comp.glsl
// Mesher: per-face cull, one quad (4 verts) per exposed face, baked per-vertex AO.
// One workgroup per chunk (16x16x16 = 4096 invocations), dispatched as (N, 1, 1)
// where N = number of chunks to mesh this frame. Each workgroup reads its chunk
// handle from chunkJobs.chunkHandles[gl_WorkGroupID.x].
//
// Border culling uses the neighbor chunk's voxel data via chunks[idx].neighbors[f].
//
// Each invocation processes one voxel (local x,y,z) and may emit up to 6 quads,
// reserving vertices atomically from the chunk's per-chunk vert budget.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : enable
#extension GL_EXT_shader_8bit_storage  : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#include "common.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(push_constant) uniform PC {
    uint jobCount;
    uint jobOffset;
} pc;

// Block table SSBO: indexed by block id.
struct BlockInfoSsbo {
    uint top;
    uint bottom;
    uint side;
    uint flags;
};
layout(set = 0, binding = 5, scalar) readonly buffer BlockTableSSBO {
    BlockInfoSsbo entries[];
} blockTable;

const ivec3 FACE_DIRS[6] = ivec3[6](
    ivec3( 1, 0, 0),
    ivec3(-1, 0, 0),
    ivec3( 0, 1, 0),
    ivec3( 0,-1, 0),
    ivec3( 0, 0, 1),
    ivec3( 0, 0,-1)
);

// Per-face corner offsets (CCW viewed from outside).
const ivec3 FACE_CORNERS[6][4] = ivec3[6][4](
    ivec3[4](ivec3(1,0,1), ivec3(1,0,0), ivec3(1,1,0), ivec3(1,1,1)),
    ivec3[4](ivec3(0,0,0), ivec3(0,0,1), ivec3(0,1,1), ivec3(0,1,0)),
    ivec3[4](ivec3(0,1,1), ivec3(1,1,1), ivec3(1,1,0), ivec3(0,1,0)),
    ivec3[4](ivec3(0,0,0), ivec3(1,0,0), ivec3(1,0,1), ivec3(0,0,1)),
    ivec3[4](ivec3(1,0,1), ivec3(1,1,1), ivec3(1,1,0), ivec3(0,1,0)),
    ivec3[4](ivec3(0,0,0), ivec3(0,1,0), ivec3(1,1,0), ivec3(1,0,0))
);

const vec2 FACE_UV[4] = vec2[4](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 1.0)
);

// Per-face, per-corner AO sample offsets (s1, s2, corner) relative to voxel.
const ivec3 AO_OFFSETS[6][4][3] = ivec3[6][4][3](
    ivec3[4][3](
        ivec3[3](ivec3(1,0,1),  ivec3(1,-1,0), ivec3(1,-1,1)),
        ivec3[3](ivec3(1,0,-1), ivec3(1,-1,0), ivec3(1,-1,-1)),
        ivec3[3](ivec3(1,1,-1), ivec3(1,2,0),  ivec3(1,2,-1)),
        ivec3[3](ivec3(1,1,1),  ivec3(1,2,0),  ivec3(1,2,1))
    ),
    ivec3[4][3](
        ivec3[3](ivec3(0,0,-1), ivec3(0,-1,0), ivec3(0,-1,-1)),
        ivec3[3](ivec3(0,0,1),  ivec3(0,-1,0), ivec3(0,-1,1)),
        ivec3[3](ivec3(0,1,1),  ivec3(0,2,0),  ivec3(0,2,1)),
        ivec3[3](ivec3(0,1,-1), ivec3(0,2,0),  ivec3(0,2,-1))
    ),
    ivec3[4][3](
        ivec3[3](ivec3(0,1,1),  ivec3(-1,1,0), ivec3(-1,1,1)),
        ivec3[3](ivec3(1,1,1),  ivec3(2,1,0),  ivec3(2,1,1)),
        ivec3[3](ivec3(1,1,0),  ivec3(2,1,0),  ivec3(2,1,-1)),
        ivec3[3](ivec3(0,1,0),  ivec3(-1,1,0), ivec3(-1,1,-1))
    ),
    ivec3[4][3](
        ivec3[3](ivec3(0,0,0),  ivec3(-1,0,0), ivec3(-1,0,-1)),
        ivec3[3](ivec3(1,0,0),  ivec3(2,0,0),  ivec3(2,0,-1)),
        ivec3[3](ivec3(1,0,1),  ivec3(2,0,0),  ivec3(2,0,1)),
        ivec3[3](ivec3(0,0,1),  ivec3(-1,0,0), ivec3(-1,0,1))
    ),
    ivec3[4][3](
        ivec3[3](ivec3(1,0,1),  ivec3(1,-1,1), ivec3(1,-1,1)),
        ivec3[3](ivec3(1,1,1),  ivec3(1,2,1),  ivec3(1,2,1)),
        ivec3[3](ivec3(0,1,1),  ivec3(-1,2,1), ivec3(-1,2,1)),
        ivec3[3](ivec3(0,0,1),  ivec3(-1,-1,1),ivec3(-1,-1,1))
    ),
    ivec3[4][3](
        ivec3[3](ivec3(0,0,0),  ivec3(-1,-1,0), ivec3(-1,-1,0)),
        ivec3[3](ivec3(0,1,0),  ivec3(-1,2,0),  ivec3(-1,2,0)),
        ivec3[3](ivec3(1,1,0),  ivec3(2,2,0),   ivec3(2,2,0)),
        ivec3[3](ivec3(1,0,0),  ivec3(2,-1,0),  ivec3(2,-1,0))
    )
);

uint8_t sampleVoxelLocal(uint slot, ivec3 lp) {
    if (lp.x < 0 || lp.x >= int(CHUNK_DIM) ||
        lp.y < 0 || lp.y >= int(CHUNK_DIM) ||
        lp.z < 0 || lp.z >= int(CHUNK_DIM)) {
        return uint8_t(BLOCK_AIR);
    }
    return voxelArena.voxels[slot * CHUNK_VOL + voxelIndex(uvec3(lp))];
}

// Samples a voxel from this chunk OR its neighbor, using chunks[idx].neighbors[f].
uint8_t sampleVoxelOrNeighbor(ChunkInfo ci, ivec3 lp, ivec3 offset) {
    ivec3 target = lp + offset;
    if (target.x >= 0 && target.x < int(CHUNK_DIM) &&
        target.y >= 0 && target.y < int(CHUNK_DIM) &&
        target.z >= 0 && target.z < int(CHUNK_DIM)) {
        return sampleVoxelLocal(ci.slot, target);
    }
    // Determine which neighbor chunk to read from.
    uint face;
    if      (target.x < 0)               face = 1; // -X
    else if (target.x >= int(CHUNK_DIM)) face = 0; // +X
    else if (target.y < 0)               face = 3; // -Y
    else if (target.y >= int(CHUNK_DIM)) face = 2; // +Y
    else if (target.z < 0)               face = 5; // -Z
    else                                  face = 4; // +Z

    uint neighborHandle = ci.neighbors[face];
    if (neighborHandle == 0xFFFFFFFFu) {
        return uint8_t(BLOCK_AIR);  // neighbor not loaded; treat as air (will draw seam)
    }
    ChunkInfo nc = chunkTable.chunks[neighborHandle];
    // Wrap target coordinates into the neighbor chunk's local frame.
    ivec3 nLocal = (target + int(CHUNK_DIM)) % int(CHUNK_DIM);
    return sampleVoxelLocal(nc.slot, nLocal);
}

uint cornerAO(uint8_t side1, uint8_t side2, uint8_t corner) {
    bool s1 = (side1 != uint8_t(BLOCK_AIR));
    bool s2 = (side2 != uint8_t(BLOCK_AIR));
    bool c  = (corner != uint8_t(BLOCK_AIR));
    if (s1 && s2) return 0u;
    return 3u - (uint(s1) + uint(s2) + uint(c));
}

ChunkVertex packVertex(ivec3 world_pos, vec2 uv, uint face, uint ao, uint blockId) {
    ChunkVertex v;
    v.x = world_pos.x;
    v.y = world_pos.y;
    v.z = world_pos.z;
    v.packed_uv_face =
        (uint(uv.x * 255.0)         & 0xFFu)
      | ((uint(uv.y * 255.0) & 0xFFu) << 8)
      | ((face     & 0x7u)            << 16)
      | ((ao       & 0xFu)            << 19)
      | ((blockId  & 0xFFu)           << 24);
    v.light = 0u;
    return v;
}

void main() {
    // local_size_x=16, local_size_y=16, local_size_z=1 (256 invocations; NVIDIA cap is 1024).
    // Each invocation handles one (x,z) column of the chunk and loops over y internally.
    uvec2 lid = gl_LocalInvocationID.xy;
    uint jobIdx = gl_WorkGroupID.x;
    if (jobIdx >= pc.jobCount) return;

    uint chunkIdx = chunkJobs.chunkHandles[pc.jobOffset + jobIdx];
    if (chunkIdx >= MAX_CHUNKS) return;

    ChunkInfo ci = chunkTable.chunks[chunkIdx];
    if (ci.state != CS_MESHING && ci.state != CS_DIRTY) return;

    uint slot = ci.slot;
    ivec3 chunkCoord = ci.coord;
    ivec3 worldBase = chunkCoord * ivec3(CHUNK_DIM);

    for (uint ly = 0; ly < CHUNK_DIM; ++ly) {
        uvec3 lid3 = uvec3(lid.x, ly, lid.y);
        ivec3 lp = ivec3(lid3);
        uint vIdx = slot * CHUNK_VOL + voxelIndex(lid3);
        uint8_t here = voxelArena.voxels[vIdx];
        if (here == uint8_t(BLOCK_AIR)) continue;

        for (uint f = 0; f < 6; ++f) {
            uint8_t neighbor = sampleVoxelOrNeighbor(ci, lp, FACE_DIRS[f]);
            if (neighbor != uint8_t(BLOCK_AIR)) continue;

            // Emit 6 vertices = 2 triangles for this quad:
            //   tri1: corners[0], corners[1], corners[2]
            //   tri2: corners[0], corners[2], corners[3]
            // (TRIANGLE_LIST topology needs 6 verts per quad, not 4.)
            ChunkInfo live = chunkTable.chunks[chunkIdx];
            if (live.vertexCount + 6u >= MAX_VERTS_PER_CHUNK) {
                return;
            }

            uint baseVertIdx = ci.vertexOffset + atomicAdd(chunkTable.chunks[chunkIdx].vertexCount, 6u);
            if (baseVertIdx + 6u >= MAX_VERTS) {
                return;
            }

            // Compute AO + UV for each of the 4 corners.
            ChunkVertex corners[4];
            for (uint c = 0; c < 4; ++c) {
                uint8_t s1 = sampleVoxelOrNeighbor(ci, lp, AO_OFFSETS[f][c][0]);
                uint8_t s2 = sampleVoxelOrNeighbor(ci, lp, AO_OFFSETS[f][c][1]);
                uint8_t ccv = sampleVoxelOrNeighbor(ci, lp, AO_OFFSETS[f][c][2]);
                uint ao = cornerAO(s1, s2, ccv);
                vec2 uv = FACE_UV[c];
                ivec3 wpos = worldBase + lp + FACE_CORNERS[f][c];
                corners[c] = packVertex(wpos, uv, f, ao, uint(here));
            }

            // Triangle 1: 0, 1, 2
            vertexSSBO.v[baseVertIdx + 0u] = corners[0];
            vertexSSBO.v[baseVertIdx + 1u] = corners[1];
            vertexSSBO.v[baseVertIdx + 2u] = corners[2];
            // Triangle 2: 0, 2, 3
            vertexSSBO.v[baseVertIdx + 3u] = corners[0];
            vertexSSBO.v[baseVertIdx + 4u] = corners[2];
            vertexSSBO.v[baseVertIdx + 5u] = corners[3];
        }
    }

    barrier();

    // First invocation in workgroup flips state to MESHED.
    if (lid.x == 0u && lid.y == 0u) {
        atomicExchange(chunkTable.chunks[chunkIdx].state, CS_MESHED);
    }
}
