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

fn biome_plains(wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    let depthBelowSurface = surfY - worldY;
    var blockId: u32 = BLOCK_AIR;

    if (depthBelowSurface == 0) {
        if      (worldY <= 60)  { blockId = 5u;  }  // sand
        else if (worldY > 110)  { blockId = 25u; }  // snow
        else                   { blockId = 3u;  }  // grass_block
    } else if (depthBelowSurface <= 3) {
        blockId = 2u;  // dirt
    } else {
        if (worldY > 0)   { blockId = 1u;  }  // stone
        else             { blockId = 47u; }  // deepslate
        if (worldY < -256) {
            if      (hash01(vec3<u32>(wpos))         > 0.997) { blockId = 57u; }  // netherrack
            else if (hash01(vec3<u32>(wpos + vec3<i32>(7,0,0))) > 0.995) { blockId = 58u; }  // magma
        }
    }

    // go-crazy feature #3 (partial): cave threshold (ridged 3D noise > 0.80).
    // Worm tunnels added in gen.wgsl after primary block-set.
    let caveNoise = ridgedFbm(vec3<f32>(wpos) * 0.018, 3);
    if (caveNoise > 0.80 && depthBelowSurface > 16) {
        blockId = BLOCK_AIR;
        if (worldY < -48 && depthBelowSurface > 8) { blockId = 21u; }  // lava
    }

    if (blockId == 1u || blockId == 47u) {
        let ore = pickOre(wpos, worldY < 0);
        if (ore != 0u) { blockId = ore; }
    }
    return blockId;
}

fn biome_forest(wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    let depthBelowSurface = surfY - worldY;
    var blockId: u32 = BLOCK_AIR;

    if (depthBelowSurface == 0) {
        if (hash01(vec3<u32>(wpos)) > 0.995 && worldY > 60) {
            blockId = 17u;  // oak_log
        } else {
            blockId = 3u;   // grass_block
        }
    } else if (depthBelowSurface <= 3) {
        blockId = 2u;
    } else {
        if (worldY > 0)   { blockId = 1u;  }
        else             { blockId = 47u; }
        if (worldY < -256) {
            if      (hash01(vec3<u32>(wpos))         > 0.997) { blockId = 57u; }
            else if (hash01(vec3<u32>(wpos + vec3<i32>(7,0,0))) > 0.995) { blockId = 58u; }
        }
    }

    let caveNoise = ridgedFbm(vec3<f32>(wpos) * 0.018, 3);
    if (caveNoise > 0.80 && depthBelowSurface > 16) {
        blockId = BLOCK_AIR;
        if (worldY < -48 && depthBelowSurface > 8) { blockId = 21u; }
    }

    if (blockId == 1u || blockId == 47u) {
        let ore = pickOre(wpos, worldY < 0);
        if (ore != 0u) { blockId = ore; }
    }
    return blockId;
}

fn biome_desert(wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    let depthBelowSurface = surfY - worldY;
    var blockId: u32 = BLOCK_AIR;

    if (depthBelowSurface == 0) {
        blockId = 5u;  // sand surface
    } else if (depthBelowSurface <= 4) {
        blockId = 34u;  // sandstone
    } else {
        if (worldY > 0)   { blockId = 1u;  }
        else             { blockId = 47u; }
    }

    let caveNoise = ridgedFbm(vec3<f32>(wpos) * 0.022, 3);
    if (caveNoise > 0.86 && depthBelowSurface > 16) {
        blockId = BLOCK_AIR;
    }

    if (blockId == 1u || blockId == 47u) {
        let ore = pickOre(wpos, worldY < 0);
        if (ore != 0u) { blockId = ore; }
    }
    return blockId;
}

fn biome_mountains(wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    let depthBelowSurface = surfY - worldY;
    var blockId: u32 = BLOCK_AIR;

    if (depthBelowSurface == 0) {
        if      (worldY > 90)  { blockId = 25u; }  // snow
        else if (worldY > 70)  { blockId = 1u;  }  // stone
        else if (worldY <= 60) { blockId = 5u;  }  // sand
        else                  { blockId = 3u;  }  // grass
    } else if (depthBelowSurface <= 2) {
        if (worldY > 70)   { blockId = 1u;  }
        else              { blockId = 2u;  }
    } else {
        if (worldY > 0)    { blockId = 1u;  }
        else              { blockId = 47u; }
        if (worldY < -256) {
            if      (hash01(vec3<u32>(wpos))         > 0.997) { blockId = 57u; }
            else if (hash01(vec3<u32>(wpos + vec3<i32>(7,0,0))) > 0.995) { blockId = 58u; }
        }
    }

    let caveNoise = ridgedFbm(vec3<f32>(wpos) * 0.018, 3);
    if (caveNoise > 0.76 && depthBelowSurface > 16) {
        blockId = BLOCK_AIR;
        if (worldY < -48 && depthBelowSurface > 8) { blockId = 21u; }
    }

    if (blockId == 1u || blockId == 47u) {
        let ore = pickOre(wpos, worldY < 0);
        if (ore != 0u) { blockId = ore; }
    }
    return blockId;
}

fn biome_ocean(wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    var blockId: u32 = BLOCK_AIR;
    if (worldY <= surfY) {
        let depthBelowSurface = surfY - worldY;
        if (depthBelowSurface == 0) {
            blockId = 5u;  // sand seabed
        } else if (depthBelowSurface <= 4) {
            blockId = 34u;
        } else {
            if (worldY > 0)  { blockId = 1u;  }
            else            { blockId = 47u; }
        }
        if (depthBelowSurface > 16) {
            let caveNoise = ridgedFbm(vec3<f32>(wpos) * 0.018, 3);
            if (caveNoise > 0.80) {
                blockId = BLOCK_AIR;
                if (worldY < -48) { blockId = 21u; }
            }
        }
        if (blockId == 1u || blockId == 47u) {
            let ore = pickOre(wpos, worldY < 0);
            if (ore != 0u) { blockId = ore; }
        }
    } else if (worldY <= 62) {
        blockId = 9u;  // water
    }
    return blockId;
}

fn dispatch_biome_block(biomeId: u32, wpos: vec3<i32>, worldY: i32, surfY: i32) -> u32 {
    if (biomeId == BIOME_FOREST)         { return biome_forest(wpos, worldY, surfY); }
    else if (biomeId == BIOME_DESERT)    { return biome_desert(wpos, worldY, surfY); }
    else if (biomeId == BIOME_MOUNTAINS) { return biome_mountains(wpos, worldY, surfY); }
    else if (biomeId == BIOME_OCEAN)     { return biome_ocean(wpos, worldY, surfY); }
    return biome_plains(wpos, worldY, surfY);
}

// tectonic: biome picker via temperature + humidity noise (2D fBm).
// Returns BIOME_* id. When GEN_FLAG_TEMPHUMID_BIO is off, callers should use
// whatever biomeId was assigned per-chunk by the CPU (BiomePlains for spawn).
fn biomeFromTempHumid(chunkCoordX: i32, chunkCoordZ: i32) -> u32 {
    let p = vec3<f32>(
        f32(chunkCoordX) * 0.007,
        0.0,
        f32(chunkCoordZ) * 0.007
    );
    let temp = noise3(p, 4);              // -1..1
    let humid = noise3(p + vec3<f32>(113.0, 0.0, 0.0), 4);

    // Quadrant mapping. Old impl hashed random per-chunk; this is tectonic-style.
    if (temp > 0.3) {
        // hot
        if (humid < -0.2) { return BIOME_DESERT; }
        return BIOME_PLAINS;
    } else if (temp < -0.3) {
        // cold
        return BIOME_MOUNTAINS;
    } else {
        if (humid > 0.2)  { return BIOME_FOREST; }
        if (humid < -0.3) { return BIOME_OCEAN; }
        return BIOME_PLAINS;
    }
}
