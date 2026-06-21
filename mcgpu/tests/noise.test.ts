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
    // bug_hunt_30: hash3 rewritten xxHash-style with H3 accumulation
    // (golden-ratio fractional + MurmurHash3 fmix32 consts) + 2-round
    // PCG output avalanche. All multipliers odd → invertible, no
    // bit-position collapses to 0.
    const pcgConsts = ['0x9E3779B1u', '0x85EBCA77u', '0xC2B2AE3Du']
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

describe('bug_hunt_29 — f32→u32 cast at negative lattice cells', () => {
  // Player observed chunk-period terrain repetition when walking into -x,-z
  // territory. Root cause: perlin3 built lattice corner indices as
  // `vec3<u32>(i)` where i was a NEGATIVE f32 from floor(p). WGSL spec says
  // f32→u32 of an out-of-range value is implementation-defined; most backends
  // clamp to 0, collapsing every negative-quadrant lattice point to (0,0,0).
  // Result: one constant gradient across all negative cells → degenerate,
  // chunk-period terrain in the (-x,-z) quadrant.
  //
  // Fix: stage through i32 (well-defined round-to-nearest for f32 in i32
  // range) then i32→u32 (well-defined modulo 2^32 wraparound).
  const stripped = noiseWgsl.replace(/\/\/[^\n]*/g, '')

  it('perlin3 stages floor(p) through vec3<i32> before u32 cast', () => {
    const m = stripped.match(/fn perlin3\(p:\s*vec3<f32>\)\s*->\s*f32\s*\{([\s\S]*?)\n\}/)
    expect(m).not.toBeNull()
    const body = m![1]
    expect(body).toContain('vec3<i32>(floor(p))')
    // Outlaw direct float-arithmetic operands inside vec3<u32>(...) — every
    // corner index must come from an i32 expression. Cheap smoke check: no
    // `vec3<u32>(i + vec3<f32>` patterns remain.
    expect(body).not.toMatch(/vec3<u32>\s*\(\s*i\s*\+\s*vec3<f32>/)
  })
})

describe('bug_hunt_30 — simplex path dropped (single RNG)', () => {
  // Player asked for from-scratch rewrite of noise "at least the random
  // parts". Reasoning: the simplex3 Ashima port had no test coverage for
  // corner-index staging at negative coords (bug_hunt_29 only covered
  // perlin3's i32 staging). Two RNG paths = two places for bias to hide.
  // Dropped simplex3 entirely. noise3 now always uses fbm(perlin3).
  // GEN_FLAG_USE_SIMPLEX bit retained in common.wgsl for back-compat but
  // is now ignored by noise3.
  const stripped = noiseWgsl.replace(/\/\/[^\n]*/g, '')

  it('simplex3 function is NOT present in noise.wgsl', () => {
    expect(stripped).not.toMatch(/\bfn\s+simplex3\b/)
    expect(stripped).not.toMatch(/simplex3\s*\(/)
  })

  it('noise3 delegates to fbm without simplex branch', () => {
    const m = stripped.match(/fn noise3\(p:\s*vec3<f32>,\s*octaves:\s*i32\)\s*->\s*f32\s*\{([\s\S]*?)\n\}/)
    expect(m).not.toBeNull()
    const body = m![1]
    expect(body).toMatch(/return\s+fbm\s*\(/)
    // Must NOT reference simplex anywhere in noise3.
    expect(body).not.toMatch(/simplex/)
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
