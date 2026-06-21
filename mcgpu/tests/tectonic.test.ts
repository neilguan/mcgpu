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
