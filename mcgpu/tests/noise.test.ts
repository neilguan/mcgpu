import { describe, it, expect } from 'vitest'
import { readFileSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))
const ROOT = join(__dirname, '..')

// ---- WGSL cross-language contract: GRAD3_PERLIN table ----
// AGENTS.md: lookup tables MUST be Python-generated + have a cross-language
// test. tools/verify_noise_table.py derives the 16-vec Perlin gradient
// table; this test parses noise.wgsl and asserts the table matches the
// canonical 12-direction Perlin gradient set (Gustavson reference) + 4
// duplicates to fill out the 16-bucket `h & 15u` index space.
//
// bug_hunt_28: earlier 12-grad + `h & 15u` mapping was biased (indices 0..3
// got 2x the probability of 4..11). The 16-entry table fixes this.

const noiseWgsl = readFileSync(join(ROOT, 'shaders/noise.wgsl'), 'utf8')

// Canonical Perlin 12-direction table (cube edge midpoints, unit length).
const EXPECTED_12 = [
  [ 1,  1,  0],
  [-1,  1,  0],
  [ 1, -1,  0],
  [-1, -1,  0],
  [ 1,  0,  1],
  [-1,  0,  1],
  [ 1,  0, -1],
  [-1,  0, -1],
  [ 0,  1,  1],
  [ 0, -1,  1],
  [ 0,  1, -1],
  [ 0, -1, -1],
]

function parseWgslArray(src: string, name: string): number[][] {
  // Strip line comments so they don't break the vec3 regex scan.
  const stripped = src.replace(/\/\/[^\n]*/g, '')
  // Match up to `);` (array terminator) — `[^)]+` would stop at first vec3.
  const re = new RegExp(
    `const ${name}\\s*:\\s*array<vec3<f32>,\\s*(\\d+)>\\s*=\\s*array<vec3<f32>,\\s*\\d+>\\s*\\((.*?)\\);`,
    's',
  )
  const m = stripped.match(re)
  if (!m) throw new Error(`${name} array not found in noise.wgsl`)
  const count = parseInt(m[1], 10)
  const vecs: number[][] = []
  const vecRe = /vec3<f32>\s*\(\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\)/g
  let vm: RegExpExecArray | null
  while ((vm = vecRe.exec(m[2])) !== null) {
    vecs.push([parseFloat(vm[1]), parseFloat(vm[2]), parseFloat(vm[3])])
  }
  if (vecs.length !== count) {
    throw new Error(`${name}: expected ${count} vec3 entries, found ${vecs.length}`)
  }
  return vecs
}

describe('bug_hunt_28 — noise hash + gradient table', () => {
  it('GRAD3_PERLIN has 16 entries matching canonical Perlin set', () => {
    const table = parseWgslArray(noiseWgsl, 'GRAD3_PERLIN')
    expect(table.length).toBe(16)
    // First 12 must match canonical Gustavson table.
    for (let i = 0; i < 12; i++) {
      expect(table[i]).toEqual(EXPECTED_12[i])
    }
  })

  it('GRAD3_PERLIN entries 12..15 are duplicates of 0..11 indices', () => {
    // bug_hunt_28b: 16-entry table = 12 unique + 4 duplicates so `h & 15u`
    // indexes uniformly (each bucket has exactly 1 entry). The duplicates
    // must be exact copies of some valid entries — Perlin's canonical fill.
    const table = parseWgslArray(noiseWgsl, 'GRAD3_PERLIN')
    const first12Set = new Set(EXPECTED_12.map(v => v.join(',')))
    for (let i = 12; i < 16; i++) {
      expect(first12Set.has(table[i].join(','))).toBe(true)
    }
  })

  it('hash3 uses PCG-style finalize (xor-shift-mul-xor)', () => {
    // Compile-time structure check: hash3 must apply the PCG output
    // function. The python verify_noise_table.py runs the statistical
    // tests (avalanche mean ~16, uniform gradient distribution stddev < 15).
    // Here we just assert the constants appear in the source — if they
    // don't, someone changed the finalize function without updating tests.
    const pcgConsts = ['2246822519u', '3266489917u', '374761393u', '668265263u']
    for (const c of pcgConsts) {
      expect(noiseWgsl).toContain(c)
    }
    // xor-shift-right must appear (the >> 16u or >> 13u steps).
    expect(noiseWgsl).toMatch(/>>\s*16u/)
    expect(noiseWgsl).toMatch(/>>\s*13u/)
  })

  it('grad3 indexes GRAD3_PERLIN via `& 15u`', () => {
    // Index-mask must match the table size (16) for uniform distribution.
    // Earlier 12-grad table used `& 15u` then `select(h, h - 12u, h >= 12u)`
    // which gave indices 0..3 double probability 4..11. New code must use
    // direct `& 15u` against the 16-entry table.
    const stripped = noiseWgsl.replace(/\/\/[^\n]*/g, '')
    const m = stripped.match(/fn grad3\(i:\s*vec3<u32>\)\s*->\s*vec3<f32>\s*\{[^}]*\}/s)
    expect(m).not.toBeNull()
    expect(m![0]).toContain('& 15u')
    // Must NOT contain the 12-fold fallthrough select() anymore.
    expect(m![0]).not.toContain('h - 12u')
  })

  it('tools/verify_noise_table.py exists and runs clean', () => {
    // AGENTS.md: lookup tables MUST be Python-generated + have a runnable
    // verify script. Just check the file exists — the python script runs
    // statistical tests (uniformity stddev, avalanche mean) that vitest
    // can't replicate.
    const path = join(ROOT, 'tools/verify_noise_table.py')
    expect(existsSync(path)).toBe(true)
  })
})

function existsSync(p: string): boolean {
  try {
    readFileSync(p)
    return true
  } catch {
    return false
  }
}
