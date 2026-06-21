// tests/tectonic.test.ts
// Cross-language contract: tectonic source table in gen.wgsl must match the
// derivation from tools/verify_tectonic_sources.py (AGENTS.md mandate:
// numeric tables are Python-generated + tested for cross-language parity).
//
// Strategy: re-run the python script + scrape its WGSL output, then compare
// each `KEY_FREQ : f32 = <val>;` line against the same KEY_FREQ line in
// shaders/gen.wgsl. Any drift (typo, manual edit, parameter swap) fails.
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
    // Run the derivation script. Ponytail: spawn each call (cheap: <50ms).
    // Reuse cached output if it ran recently by re-running every test call:
    // fine for CI (<1s overhead).
    return execSync('python3 tools/verify_tectonic_sources.py', {
        cwd: ROOT,
        encoding: 'utf8',
        stdio: ['pipe', 'pipe', 'pipe'],
    });
}

// Scrape `const KEY_NAME : T = VALUE;` lines from a WGSL source string.
function scrapeConsts(wgsl: string): Map<string, string> {
    const out = new Map<string, string>();
    const re = /^const\s+(\w+)\s*:\s*\w+\s*=\s*([^;]+);/gm;
    let m: RegExpExecArray | null;
    while ((m = re.exec(wgsl)) !== null) {
        out.set(m[1], m[2].trim());
    }
    return out;
}

describe('tectonic source table cross-language parity', () => {
    const keys = ['CONT', 'ELEV', 'HILL', 'RIDGE', 'VALLEY', 'MOUNT'];

    it('tools/verify_tectonic_sources.py runs without error', () => {
        expect(() => pythonOutput()).not.toThrow();
    });

    it('each KEY_{FREQ,OCTAVES,MULT,OFFSET} in gen.wgsl matches python output', () => {
        const wgsl = readShader('gen.wgsl');
        const wgslConsts = scrapeConsts(wgsl);
        const pyConsts = scrapeConsts(pythonOutput());

        for (const key of keys) {
            for (const field of ['FREQ', 'OCTAVES', 'MULT', 'OFFSET']) {
                const name = `${key}_${field}`;
                const inShader = wgslConsts.get(name);
                const fromPython = pyConsts.get(name);
                expect(inShader, `${name} missing from gen.wgsl`).toBeDefined();
                expect(fromPython, `${name} missing from python output`).toBeDefined();
                expect(inShader).toBe(fromPython);
            }
        }
    });

    it('TECTONIC_SOURCE_COUNT = 6 in both gen.wgsl and python output', () => {
        const wgsl = readShader('gen.wgsl');
        const wgslConsts = scrapeConsts(wgsl);
        const pyConsts = scrapeConsts(pythonOutput());
        expect(wgslConsts.get('TECTONIC_SOURCE_COUNT')).toBe('6u');
        expect(pyConsts.get('TECTONIC_SOURCE_COUNT')).toBe('6u');
    });

    it('TECTONIC_HEIGHT_MIN/MAX match between shader + python (raising ceiling)', () => {
        const wgsl = readShader('gen.wgsl');
        const wgslConsts = scrapeConsts(wgsl);
        const pyConsts = scrapeConsts(pythonOutput());
        expect(wgslConsts.get('TECTONIC_HEIGHT_MIN')).toBe(pyConsts.get('TECTONIC_HEIGHT_MIN'));
        expect(wgslConsts.get('TECTONIC_HEIGHT_MAX')).toBe(pyConsts.get('TECTONIC_HEIGHT_MAX'));
        // tectonic mod raises vanilla MC ceiling from 320 → 640; HEIGHT_MAX must
        // be 640, not the old 320. Catches accidental revert to vanilla height.
        expect(pyConsts.get('TECTONIC_HEIGHT_MAX')).toBe('640');
    });

    it('verify_tectonic_sources.py surface bound sanity: floor >= HEIGHT_MIN, peak <= HEIGHT_MAX', () => {
        // The python script's verify_table() prints a "Surface bounds:" line;
        // the script exits non-zero on assertion failure. Running it at all
        // verifies the table passes the bounds check.
        // ponytail: don't parse the print; rely on exit code via the wrapper.
        expect(() => pythonOutput()).not.toThrow();
    });
});

// ---- tectonic terrain shaping (slope_lower/upper, erosion, rivers) ----
// bug_hunt_21: new constants ported via tools/verify_tectonic_shaping.py.
// Cross-language contract: WGSL must match Python-derived values exactly.

function pythonShapingOutput(): string {
    return execSync('python3 tools/verify_tectonic_shaping.py', {
        cwd: ROOT,
        encoding: 'utf8',
        stdio: ['pipe', 'pipe', 'pipe'],
    });
}

describe('tectonic terrain shaping cross-language parity', () => {
    const shapingKeys = [
        'SLOPE_LOWER_FROM_Y', 'SLOPE_LOWER_TO_Y', 'SLOPE_LOWER_FROM_V', 'SLOPE_LOWER_TO_V',
        'SLOPE_UPPER_FROM_Y', 'SLOPE_UPPER_TO_Y', 'SLOPE_UPPER_FROM_V', 'SLOPE_UPPER_TO_V',
        'EROSION_FREQ', 'EROSION_MULT', 'EROSION_THRESH',
        'RIVER_FREQ', 'RIVER_WIDTH', 'RIVER_DEPTH',
    ];

    it('tools/verify_tectonic_shaping.py runs without error', () => {
        expect(() => pythonShapingOutput()).not.toThrow();
    });

    it('each shaping const in gen.wgsl matches python derivation', () => {
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        const pyConsts = scrapeConsts(pythonShapingOutput());
        for (const name of shapingKeys) {
            const inShader = wgslConsts.get(name);
            const fromPython = pyConsts.get(name);
            expect(inShader, `${name} missing from gen.wgsl`).toBeDefined();
            expect(fromPython, `${name} missing from python output`).toBeDefined();
            expect(inShader).toBe(fromPython);
        }
    });

    it('slopeLower ramps from 0 at y=-64 to 1 at y=-48 (tectonic canonical)', () => {
        // y_clamped_gradient: linear ramp clamped outside [from_y, to_y].
        // tectonic __constants/slope_lower.json: from_y=-64, to_y=-48, 0→1.
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        expect(parseInt(wgslConsts.get('SLOPE_LOWER_FROM_Y')!)).toBe(-64);
        expect(parseInt(wgslConsts.get('SLOPE_LOWER_TO_Y')!)).toBe(-48);
        expect(parseFloat(wgslConsts.get('SLOPE_LOWER_FROM_V')!)).toBeCloseTo(0.0, 5);
        expect(parseFloat(wgslConsts.get('SLOPE_LOWER_TO_V')!)).toBeCloseTo(1.0, 5);
    });

    it('slopeUpper ramps from 1 at y=290 to 0 at y=310 (tectonic height ceiling)', () => {
        // tectonic __constants/slope_upper.json: from_y=290, to_y=310, 1→0.
        // Combined with TECTONIC_HEIGHT_MAX=640 fade region prevents hard cliff.
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        expect(parseInt(wgslConsts.get('SLOPE_UPPER_FROM_Y')!)).toBe(290);
        expect(parseInt(wgslConsts.get('SLOPE_UPPER_TO_Y')!)).toBe(310);
        expect(parseFloat(wgslConsts.get('SLOPE_UPPER_FROM_V')!)).toBeCloseTo(1.0, 5);
        expect(parseFloat(wgslConsts.get('SLOPE_UPPER_TO_V')!)).toBeCloseTo(0.0, 5);
    });

    it('erosion freq derived from tectonic xz_scale=0.25 (1 block in 4 of noise)', () => {
        // tectonic __constants/noise/erosion.json xz_scale=0.25.
        // WGSL freq = xz_scale / CHUNK_DIM = 0.25 / 16 = 0.015625.
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        expect(parseFloat(wgslConsts.get('EROSION_FREQ')!)).toBeCloseTo(0.015625, 7);
    });

    it('river constants are positive sensible values', () => {
        // Sanity guard: river carve must be negative density; RIVER_DEPTH > 0,
        // RIVER_WIDTH > 0, RIVER_FREQ > 0. Catches negative-value typo that
        // would invert river behavior (carve becomes fill).
        const wgslConsts = scrapeConsts(readShader('gen.wgsl'));
        expect(parseFloat(wgslConsts.get('RIVER_FREQ')!)).toBeGreaterThan(0);
        expect(parseInt(wgslConsts.get('RIVER_WIDTH')!)).toBeGreaterThan(0);
        expect(parseFloat(wgslConsts.get('RIVER_DEPTH')!)).toBeGreaterThan(0);
    });
});
