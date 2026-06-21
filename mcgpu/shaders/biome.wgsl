// shaders/biome.wgsl
// Per-biome block-selection functions. Ported verbatim from
// /mnt/c/stuff/mcgpu/shaders/biomes/default_biomes.glsl.
//
// go-crazy feature #2: GPU biome dispatch (temperature/humidity noise -> biome).
// When GEN_FLAG_TEMPHUMID_BIO is set, gen.wgsl passes biomeId from per-chunk
// temp/humidity noise; otherwise biomeId is the per-chunk hash the CPU assigned.

// Per-voxel probabilistic ore picker. `deep` selects deepslate variants.
fn pickOre(wpos: vec3<i32>, deep: bool) -> u32 {
    let oreNoise = hash01(vec3<u32>(wpos + vec3<i32>(1337, 0, 0)));
    if (deep) {
        if      (oreNoise > 0.9990) { return 52u; }  // deepslate diamond
        else if (oreNoise > 0.997)  { return 51u; }  // deepslate gold
        else if (oreNoise > 0.993)  { return 55u; }  // deepslate redstone
        else if (oreNoise > 0.986)  { return 50u; }  // deepslate iron
        else if (oreNoise > 0.978)  { return 49u; }  // deepslate coal
        else if (oreNoise > 0.968)  { return 54u; }  // deepslate lapis
        else if (oreNoise > 0.962)  { return 56u; }  // deepslate copper
        else if (oreNoise > 0.958)  { return 53u; }  // deepslate emerald
    } else {
        if      (oreNoise > 0.9985) { return 42u; }  // diamond
        else if (oreNoise > 0.996)  { return 41u; }  // gold
        else if (oreNoise > 0.990)  { return 45u; }  // redstone
        else if (oreNoise > 0.980)  { return 40u; }  // iron
        else if (oreNoise > 0.970)  { return 39u; }  // coal
        else if (oreNoise > 0.960)  { return 44u; }  // lapis
        else if (oreNoise > 0.955)  { return 46u; }  // copper
        else if (oreNoise > 0.950)  { return 43u; }  // emerald
    }
    return 0u;
}

// bug_hunt_22: per-biome biome_* functions removed (biome_plains, biome_forest,
// biome_desert, biome_mountains, biome_ocean). Strata layering now unified
// via strataBlock() + dispatch_biome_block() — one shared switch with per-biome
// stratum tuples. Old fns were 90% boilerplate repetition (pickOre + cave carve
// + stratum copy-paste). Less code = less drift.

// bug_hunt_22: expanded biome palette. Strata borrow from CubicChunks
// IHeightMap pattern: per-column surfaceTop + layer subsurface + stone + deepslate
// + bedrock veins. Each biome customizes the surf/subsurf/stratum block.
// ponytail: switch-statement instead of N-function repetition; shares ore
// pick + cave carve body across all biomes.

// tectonic: strata layering. depthBelowSurface==0 → surface block.
// 1..STRATA_SUB_DEPTH → subsurface (dirt/sand/sandstone). Below that →
// stone at y>0, deepslate at y<=0, with bedrock veins at extreme depth.
// Each biome picks (surf, subsurf, stratum) tuples. ponytail: not a
// virtual fn table — WGSL has no vtable. Explicit dispatch below.
fn strataBlock(biomeId: u32, wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    let depthBelowSurface = surfY - worldY;

    // Default strata: grass/dirt/stone/deepslate.
    var surf:    u32 = 3u;  // grass_block
    var subsurf: u32 = 2u;  // dirt
    var STRATA_SUB_DEPTH: i32 = 3;

    switch (biomeId) {
        case BIOME_FOREST: {
            surf = 3u;
            subsurf = 2u;
        }
        case BIOME_DESERT: {
            surf = 5u;   // sand
            subsurf = 34u;  // sandstone
            STRATA_SUB_DEPTH = 4;
        }
        case BIOME_SAVANNA: {
            surf = 5u;   // sand (dry grass)
            subsurf = 2u;
            STRATA_SUB_DEPTH = 2;
        }
        case BIOME_TAIGA: {
            surf = 3u;  // (snow-dusted grass visual via top texture)
            subsurf = 2u;
        }
        case BIOME_SNOWY: {
            surf = 25u;  // snow surface
            subsurf = 2u;
        }
        case BIOME_BEACH: {
            surf = 5u;   // sand
            subsurf = 34u;  // sandstone
            STRATA_SUB_DEPTH = 2;
        }
        case BIOME_SWAMP: {
            surf = 3u;
            subsurf = 2u;
        }
        case BIOME_JUNGLE: {
            // bug_hunt_40: jungle — lush grass + mossy cobble subsurface.
            // Distinct from plains/forest via Mossy Cobblestone (block 48).
            surf = 3u;       // grass (jungle variant via temp/humid)
            subsurf = 48u;   // mossy_cobblestone
            STRATA_SUB_DEPTH = 4;
        }
        case BIOME_MESA: {
            // bug_hunt_40: mesa — terracotta strata. Block 24 = orange
            // terracotta; layered with red sand (12) subsurface. Visible
            // color bands on cliff faces — signature mesa look.
            surf = 24u;      // orange_terracotta
            subsurf = 12u;   // red_sand
            STRATA_SUB_DEPTH = 6;
        }
        case BIOME_MOUNTAINS: {
            // Mountain: rock cap above y=70, grass below.
            if (worldY > 70) {
                surf = 1u;  // stone surface
                subsurf = 1u;
                STRATA_SUB_DEPTH = 1;
            } else if (worldY <= 60) {
                surf = 5u;
                subsurf = 34u;
            } else {
                surf = 3u;
                subsurf = 2u;
            }
        }
        case BIOME_OCEAN, default: {
            // surf/subsurf handled by biome_ocean's separate path.
        }
    }

    // Snowy peaks above y=110 in any biome.
    if (worldY > 110 && biomeId != BIOME_DESERT && biomeId != BIOME_SAVANNA) {
        surf = 25u;  // snow cap
    }

    if (depthBelowSurface == 0) {
        // bug_hunt_40: probabilistic surface features for variety.
        // Cactus in desert/savanna (~2% of surface cols), log stumps in
        // jungle/forest (~3%). Single-voxel only (no tree geometry yet) —
        // visual cue that biome differs even at distance.
        let featN = hash01(vec3<u32>(wpos + vec3<i32>(7, 13, 19)));
        if ((biomeId == BIOME_DESERT || biomeId == BIOME_SAVANNA) && featN > 0.98) {
            return 26u;  // cactus
        }
        if ((biomeId == BIOME_JUNGLE || biomeId == BIOME_FOREST) && featN > 0.97) {
            return 17u;  // jungle_log / oak_log
        }
        return surf;
    }
    if (depthBelowSurface <= STRATA_SUB_DEPTH) { return subsurf; }

    // Stratum: stone (y>0) or deepslate (y<=0).
    var blockId: u32 = 1u;
    if (worldY <= 0) { blockId = 47u; }

    // Nether veins at extreme depth.
    if (worldY < -256) {
        if      (hash01(vec3<u32>(wpos))                         > 0.997) { blockId = 57u; }  // netherrack
        else if (hash01(vec3<u32>(wpos + vec3<i32>(7,0,0)))     > 0.995) { blockId = 58u; }  // magma
    }
    // Bedrock floor at extreme depth.
    if (worldY < -512 && hash01(vec3<u32>(wpos + vec3<i32>(99,0,0))) > 0.997) {
        blockId = 10u;  // bedrock
    }
    return blockId;
}

// Main biome dispatch: strata layering (surface/subsurf/stone) + cave carve
// + ore veins. Returns AIR if (a) above-surface + above sea level, (b) inside
// a cave pass less than depthBelowSurface=16 (surface-stable cave threshold).
fn dispatch_biome_block(biomeId: u32, wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    let depthBelowSurface = surfY - worldY;

    var blockId: u32 = BLOCK_AIR;
    if (depthBelowSurface >= 0) {
        // At or below surface: strata picks surf/subsurf/stratum.
        blockId = strataBlock(biomeId, wpos, worldY, surfY);

        // Cave carve: REMOVED from biome dispatch (bug_hunt_40). Was a third
        // independent 3D ridged-noise carve that stacked with gen.wgsl's
        // worm-tunnels + cheese carve → 45% of underground voxels were air
        // (Swiss cheese). Cheese carve in gen.wgsl now handles all caves
        // centrally with one tightened threshold (-0.70 → ~1% carve).
        // ponytail: one cave system, not three. Re-enable here ONLY if
        // biome-specific cave styles (e.g., lush caves in jungle) are added.

        // Ore veins in stone/deepslate.
        if (blockId == 1u || blockId == 47u) {
            let ore = pickOre(wpos, worldY < 0);
            if (ore != 0u) { blockId = ore; }
        }
    } else if (worldY <= 62) {
        // Below sea level + not solid → water.
        blockId = 9u;
    }
    return blockId;
}

// tectonic: biome picker via temperature + humidity noise (2D fBm).
// Returns BIOME_* id. When GEN_FLAG_TEMPHUMID_BIO is off, callers should use
// whatever biomeId was assigned per-chunk by the CPU (BiomePlains for spawn).
// bug_hunt_22: expanded from quadrant to 5x5 grid (savanna/taiga/snowy/beach/swamp).
// bug_hunt_40: +2 biomes (jungle, mesa). Humid hot → jungle; dry very-hot → mesa.
// Mapping follows tectonic climate parameter concept (temperature + vegetation
// noise from __constants/noise/{temperature,vegetation}.json — both xz_scale=0.25).
// ponytail: beach is special — detected by proximity to sea level, not temp/humid.
fn biomeFromTempHumid(chunkCoordX: i32, chunkCoordZ: i32) -> u32 {
    let p = vec3<f32>(
        f32(chunkCoordX) * 0.007,
        0.0,
        f32(chunkCoordZ) * 0.007
    );
    let temp = noise3(p, 4);              // -1..1
    let humid = noise3(p + vec3<f32>(113.0, 0.0, 0.0), 4);

    // tectonic: temperature bands (cold/temperate/hot) × humidity bands (dry/normal/wet).
    // Map to MC-equivalent biomes. Coastal band (|temp| < 0.15, near sea level)
    // handled separately — caller passes chunkCoordY for sea-level check.

    // Hot band (temp > 0.3):
    if (temp > 0.3) {
        if (humid < -0.4) { return BIOME_MESA; }    // very dry hot → mesa
        if (humid < -0.2) { return BIOME_DESERT; }
        if (humid < 0.0)  { return BIOME_SAVANNA; }
        if (humid > 0.3)  { return BIOME_JUNGLE; }   // wet hot → jungle
        return BIOME_PLAINS;
    }

    // Cold band (temp < -0.3):
    if (temp < -0.3) {
        if (humid > 0.2)  { return BIOME_TAIGA; }
        return BIOME_SNOWY;
    }

    // Temperate band (|temp| <= 0.3):
    if (humid > 0.3)  { return BIOME_SWAMP; }    // wet temperate
    if (humid > 0.1)  { return BIOME_FOREST; }
    if (humid < -0.3) { return BIOME_OCEAN; }   // dry temperate → inland ocean
    return BIOME_PLAINS;
}
