// tests/continent_bands.test.ts
// Cross-language contract: continent-band + cave cheese + mountain weathering
// constants in gen.wgsl must match tools/verify_continent_bands.py output
// (AGENTS.md mandate: numeric tables Python-generated + tested for parity).
//
// Strategy mirrors tests/tectonic.test.ts: run python script, scrape WGSL
// const lines, compare against shader source. Catches typos + manual edits.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { execSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

function readShader(name: string): string {
    return readFileSync(join(ROOT, 'shaders', name), 'utf8');
}

function pythonOutput(): string {
    return execSync('python3 tools/verify_continent_bands.py', {
        cwd: ROOT,
        encoding: 'utf8',
        stdio: ['pipe', 'pipe', 'pipe'],
    });
}

function scrapeConsts(wgsl: string): Map<string, string> {
    const out = new Map<string, string>();
    const re = /^const\s+(\w+)\s*:\s*\w+\s*=\s*([^;]+);/gm;
    let m: RegExpExecArray | null;
    while ((m = re.exec(wgsl)) !== null) {
        out.set(m[1], m[2].trim());
    }
    return out;
}

describe('continent banding cross-language parity', () => {
    const keys = [
        'CONTINENT_FREQ', 'CONTINENT_DEEP_OCEAN_T', 'CONTINENT_OCEAN_T',
        'CONTINENT_LAND_T', 'CONTINENT_OCEAN_FLOOR', 'CONTINENT_DEEP_OCEAN_FLOOR',
        'CONTINENT_MOUNT_MULT',
        'CHEESE_FREQ', 'CHEESE_Y_SCALE', 'CHEESE_ADDITIVE', 'CHEESE_THRESH',
        'CHEESE_MIN_DEPTH',
        'WEATHERING_FREQ', 'WEATHERING_MULT', 'WEATHERING_THRESH',
        'BAND_DEEP_OCEAN', 'BAND_OCEAN', 'BAND_LAND', 'BAND_MOUNTAIN',
    ];

    it('tools/verify_continent_bands.py runs without error', () => {
        expect(() => pythonOutput()).not.toThrow();
    });

    it('each const in gen.wgsl matches python derivation', () => {
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        const pyConsts = scrapeConsts(pythonOutput());
        for (const name of keys) {
            const inShader = wgslConsts.get(name);
            const fromPython = pyConsts.get(name);
            expect(inShader, `${name} missing from gen.wgsl`).toBeDefined();
            expect(fromPython, `${name} missing from python output`).toBeDefined();
            // ponytail: float-compare (not string-eq) — tolerate format drift
            // like 0.025 vs 0.025000 across python's :.3f / :.6f spec lines.
            const a = parseFloat(inShader!);
            const b = parseFloat(fromPython!);
            const isInt = /^(?:-?\d+u?)$/.test(inShader!.replace(/u$/, ''));
            if (isInt) {
                expect(a).toBe(b);
            } else {
                expect(a).toBeCloseTo(b, 5);
            }
        }
    });

    it('continentBand function defined in gen.wgsl', () => {
        const src = readShader('gen.wgsl');
        expect(src).toContain('fn continentBand(c: f32) -> i32');
        // All 4 bands referenced.
        expect(src).toContain('BAND_DEEP_OCEAN');
        expect(src).toContain('BAND_OCEAN');
        expect(src).toContain('BAND_LAND');
        expect(src).toContain('BAND_MOUNTAIN');
    });

    it('weatheringOffset function defined in gen.wgsl (mod mountain_ridges borrow)', () => {
        const src = readShader('gen.wgsl');
        expect(src).toContain('fn weatheringOffset(c: f32, band: i32) -> f32');
        // Must early-out for non-mountain bands (mountain-only weathering).
        expect(src).toMatch(/band != BAND_MOUNTAIN/i);
    });

    it('continent band pins ocean floor below sea level (62)', () => {
        // tectonic raw_continents + ocean_offset borrow: ocean floor MUST sit
        // below SEA_LEVEL so biome dispatch_biome_block fills water above it.
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        const oceanFloor = parseInt(wgslConsts.get('CONTINENT_OCEAN_FLOOR')!);
        const deepOceanFloor = parseInt(wgslConsts.get('CONTINENT_DEEP_OCEAN_FLOOR')!);
        expect(oceanFloor).toBeLessThan(0);
        expect(deepOceanFloor).toBeLessThan(0);
        expect(deepOceanFloor).toBeLessThan(oceanFloor);  // deep ocean deeper
    });

    it('continent freq = CONT_FREQ / 2 (smoother band boundaries)', () => {
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        const contFreq = parseFloat(wgslConsts.get('CONT_FREQ')!);
        const continentFreq = parseFloat(wgslConsts.get('CONTINENT_FREQ')!);
        expect(continentFreq).toBeCloseTo(contFreq * 0.5, 6);
    });

    it('mountain band scales surface sources up (mult >= 1)', () => {
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        const mult = parseFloat(wgslConsts.get('CONTINENT_MOUNT_MULT')!);
        expect(mult).toBeGreaterThanOrEqual(1.0);
    });

    it('cave cheese carve y_scale = 2/3 (tectonic cave/cheese.json parity)', () => {
        // Vanilla tectonic cave_cheese noise uses y_scale 0.666 (2/3) so caves
        // are wider than tall. Regression guard against accidental 1.0.
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        const ys = parseFloat(wgslConsts.get('CHEESE_Y_SCALE')!);
        expect(ys).toBeCloseTo(0.666, 2);
    });

    it('cheese additive + threshold consistent with tectonic cave/cheese.json', () => {
        // tectonic __constants/cave/cheese_additive.json = 0.27.
        // CHEESE_THRESH < CHEESE_ADDITIVE (thresh below additive → carve the
        // cave region of the noise distribution, not the whole noise field).
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        const add = parseFloat(wgslConsts.get('CHEESE_ADDITIVE')!);
        const thr = parseFloat(wgslConsts.get('CHEESE_THRESH')!);
        expect(add).toBeCloseTo(0.27, 5);
        expect(thr).toBeLessThan(add);
        // Sanity: cheese carve only fires below surface-stable depth so plains
        // don't become Swiss cheese.
        const minDepth = parseInt(wgslConsts.get('CHEESE_MIN_DEPTH')!);
        expect(minDepth).toBeGreaterThan(0);
    });

    it('gen.wgsl: continent band selector drives surfaceHeight (4 bands)', () => {
        // Regression guard: surfaceHeight must branch on band value, not just
        // linear-sum 6 sources. Catches accidental revert to pre-tectonic-band
        // path.
        const src = readShader('gen.wgsl');
        expect(src).toContain('let band = continentBand(cRaw);');
        expect(src).toContain('if (band == BAND_DEEP_OCEAN)');
        expect(src).toContain('if (band == BAND_OCEAN)');
        expect(src).toContain('if (band == BAND_MOUNTAIN)');
    });

    it('gen.wgsl: weatheringOffset applied to surfaceHeight', () => {
        const src = readShader('gen.wgsl');
        expect(src).toContain('surfaceHeight + i32(weatheringOffset(cRaw, band))');
    });

    it('gen.wgsl: 3D cheese cave carve present (cave/cheese.json borrow)', () => {
        const src = readShader('gen.wgsl');
        // Cheese carve samples 3D perlin with y_scale squash.
        expect(src).toContain('CHEESE_Y_SCALE');
        expect(src).toContain('CHEESE_ADDITIVE');
        expect(src).toContain('CHEESE_THRESH');
        expect(src).toContain('CHEESE_MIN_DEPTH');
        // Gated by same flag as worm-tunnel (cave features gate).
        expect(src).toMatch(/GEN_FLAG_WORM_CAVES.*CHEESE_THRESH/s);
    });
});
