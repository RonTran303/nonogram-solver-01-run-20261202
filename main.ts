// Nonogram solver written from first principles.
//
// Layers:
//  1. Exact line deduction on a (block, position) DAG: states are
//     (blocks placed, boundary position); forward/backward reachability
//     shows which values each cell can still take. Forcing is propagated
//     across rows and columns to a fixpoint.
//  2. Probing (singleton consistency): for an unknown cell, tentatively
//     fix it to each value and propagate; a value that contradicts itself
//     is impossible, and deductions the two probes agree on hold either
//     way. Probing repeats until it stops teaching anything.
//  3. Branching: when probing stalls, guess the value of the unknown cell
//     whose row and column together hold the fewest unknowns, recursing
//     with backtracking. A weighted counting pass over the same automaton
//     (belief propagation between rows and columns) only orders the
//     guesses: most certain cells are probed first, and a branching cell
//     tries its believed value first.
// Everything is deterministic: fixed orders, fixed budgets, no clock,
// no randomness.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------- puzzles

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rowClues = lines.slice(1, 1 + height).map(clue);
  const colClues = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rowClues, colClues };
}

// ------------------------------------------------- fast exact line engine
//
// State (b, i): the first b blocks are placed inside cells [0, i), and we
// are between blocks at boundary i. Edges: skip cell i (empty) to
// (b, i + 1); place block b at [i, i + len) to (b + 1, i + len + 1), or to
// (b + 1, n) when the block ends at n; the cell after a placed block is
// its empty separator. All edges increase i, so forward reachability is
// one ascending pass and backward reachability one descending pass.

function linePossibilities(
  cells: Int8Array,
  clue: number[],
): [Uint8Array, Uint8Array] | null {
  const n = cells.length;
  const m = clue.length;
  const canE = new Uint8Array(n);
  const canF = new Uint8Array(n);
  if (m === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return null;
      canE[i] = 1;
    }
    return [canE, canF];
  }
  const prefE = new Int32Array(n + 1);
  const prefF = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    prefE[i + 1] = prefE[i]! + (cells[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i]! + (cells[i] === FILLED ? 1 : 0);
  }
  const W = n + 1;
  const fwd = new Uint8Array((m + 1) * W);
  const bwd = new Uint8Array((m + 1) * W);
  fwd[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= m; b++) {
      if (!fwd[b * W + i]) continue;
      if (i < n && cells[i] !== FILLED) fwd[b * W + i + 1] = 1;
      if (b < m && i < n) {
        const len = clue[b]!;
        const end = i + len;
        if (end <= n && prefE[end]! - prefE[i]! === 0) {
          if (end === n) fwd[(b + 1) * W + n] = 1;
          else if (cells[end] !== FILLED) fwd[(b + 1) * W + end + 1] = 1;
        }
      }
    }
  }
  if (!fwd[m * W + n]) return null;
  bwd[m * W + n] = 1;
  for (let i = n; i >= 0; i--) {
    for (let b = 0; b <= m; b++) {
      if (!bwd[b * W + i]) continue;
      if (i > 0 && cells[i - 1] !== FILLED) bwd[b * W + i - 1] = 1;
      if (b > 0) {
        const len = clue[b - 1]!;
        if (i === n) {
          const s = n - len;
          if (s >= 0 && prefE[n]! - prefE[s]! === 0) bwd[(b - 1) * W + s] = 1;
        }
        if (i > 0) {
          const s = i - 1 - len;
          if (s >= 0 && prefE[s + len]! - prefE[s]! === 0 && cells[i - 1] !== FILLED)
            bwd[(b - 1) * W + s] = 1;
        }
      }
    }
  }
  if (!bwd[0]) return null;

  const diff = new Int32Array(n + 1);
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= m; b++) {
      if (!fwd[b * W + i] || !bwd[b * W + i]) continue;
      if (i < n && cells[i] !== FILLED && bwd[b * W + i + 1]) canE[i] = 1;
      if (b < m && i < n) {
        const len = clue[b]!;
        const end = i + len;
        if (end <= n && prefE[end]! - prefE[i]! === 0) {
          if (end === n) {
            if (bwd[(b + 1) * W + n]) { diff[i]!++; diff[end]!--; }
          } else if (cells[end] !== FILLED && bwd[(b + 1) * W + end + 1]) {
            diff[i]!++; diff[end]!--;
            canE[end] = 1;
          }
        }
      }
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i]!;
    if (run > 0) canF[i] = 1;
  }
  for (let i = 0; i < n; i++) if (!canE[i] && !canF[i]) return null;
  return [canE, canF];
}

// ------------------------------------------------- weighted counting pass
//
// The run-length automaton with real weights, used only for beliefs:
// an unknown cell filled contributes prior[i], empty 1 - prior[i].

function linePosterior(
  cells: Int8Array,
  clue: number[],
  prior: Float64Array,
): Float64Array | null {
  const n = cells.length;
  const m = clue.length;
  const out = new Float64Array(n);
  if (m === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return null;
      out[i] = 0;
    }
    return out;
  }
  let L = 1;
  for (const c of clue) if (c > L) L = c;
  const S = (m + 1) * (L + 1);
  const idx = (b: number, r: number) => b * (L + 1) + r;
  const fwd = new Float64Array((n + 1) * S);
  fwd[idx(0, 0)] = 1;
  for (let pos = 0; pos < n; pos++) {
    const base = pos * S;
    const next = (pos + 1) * S;
    const known = cells[pos]!;
    const wF = known === EMPTY ? 0 : known === FILLED ? 1 : prior[pos]!;
    const wE = known === FILLED ? 0 : known === EMPTY ? 1 : 1 - prior[pos]!;
    for (let b = 0; b <= m; b++) {
      for (let r = 0; r <= L; r++) {
        const v = fwd[base + idx(b, r)]!;
        if (v === 0) continue;
        if (r > 0 && (b >= m || r > clue[b]!)) continue;
        if (wE > 0) {
          if (r === 0) fwd[next + idx(b, 0)] += v * wE;
          else if (r === clue[b]) fwd[next + idx(b + 1, 0)] += v * wE;
        }
        if (wF > 0 && b < m && r < clue[b]!) fwd[next + idx(b, r + 1)] += v * wF;
      }
    }
  }
  const accepts = (b: number, r: number): boolean =>
    (r === 0 && b === m) || (b === m - 1 && r === clue[b]);
  let total = 0;
  for (let b = 0; b <= m; b++)
    for (let r = 0; r <= L; r++) if (accepts(b, r)) total += fwd[n * S + idx(b, r)]!;
  if (total === 0) return null;
  const bwd = new Float64Array((n + 1) * S);
  for (let b = 0; b <= m; b++)
    for (let r = 0; r <= L; r++) if (accepts(b, r)) bwd[n * S + idx(b, r)] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    const base = pos * S;
    const next = (pos + 1) * S;
    const known = cells[pos]!;
    const wF = known === EMPTY ? 0 : known === FILLED ? 1 : prior[pos]!;
    const wE = known === FILLED ? 0 : known === EMPTY ? 1 : 1 - prior[pos]!;
    for (let b = 0; b <= m; b++) {
      for (let r = 0; r <= L; r++) {
        if (r > 0 && (b >= m || r > clue[b]!)) continue;
        let s = 0;
        if (wE > 0) {
          if (r === 0) s += wE * bwd[next + idx(b, 0)]!;
          else if (r === clue[b]) s += wE * bwd[next + idx(b + 1, 0)]!;
        }
        if (wF > 0 && b < m && r < clue[b]!) s += wF * bwd[next + idx(b, r + 1)]!;
        bwd[base + idx(b, r)] = s;
      }
    }
  }
  for (let pos = 0; pos < n; pos++) {
    const known = cells[pos]!;
    if (known === FILLED) { out[pos] = 1; continue; }
    if (known === EMPTY) { out[pos] = 0; continue; }
    const base = pos * S;
    const next = (pos + 1) * S;
    const wF = prior[pos]!;
    let fill = 0;
    for (let b = 0; b < m; b++) {
      for (let r = 0; r < clue[b]!; r++) {
        const v = fwd[base + idx(b, r)]!;
        if (v === 0) continue;
        fill += v * wF * bwd[next + idx(b, r + 1)]!;
      }
    }
    out[pos] = fill / total;
  }
  return out;
}

function runBeliefs(p: Puzzle, grid: Int8Array): Float64Array | null {
  const { width: W, height: H } = p;
  let belief = new Float64Array(W * H).fill(0.5);
  for (let i = 0; i < W * H; i++)
    if (grid[i] !== UNKNOWN) belief[i] = grid[i] === FILLED ? 1 : 0;
  const line = new Int8Array(Math.max(W, H));
  const prior = new Float64Array(Math.max(W, H));
  const rowPost = new Float64Array(W * H);
  const colPost = new Float64Array(W * H);
  let prevCertain = -1;
  for (let round = 0; round < 8; round++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]!; prior[x] = belief[y * W + x]!; }
      const post = linePosterior(line.subarray(0, W), p.rowClues[y]!, prior.subarray(0, W) as Float64Array);
      if (post === null) return null;
      for (let x = 0; x < W; x++) rowPost[y * W + x] = post[x]!;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]!; prior[y] = belief[y * W + x]!; }
      const post = linePosterior(line.subarray(0, H), p.colClues[x]!, prior.subarray(0, H) as Float64Array);
      if (post === null) return null;
      for (let y = 0; y < H; y++) colPost[y * W + x] = post[y]!;
    }
    const next = new Float64Array(W * H);
    let certain = 0;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== UNKNOWN) { next[i] = grid[i] === FILLED ? 1 : 0; continue; }
      const pr = Math.min(0.999999, Math.max(1e-6, rowPost[i]!));
      const pc = Math.min(0.999999, Math.max(1e-6, colPost[i]!));
      const num = pr * pc;
      next[i] = num / (num + (1 - pr) * (1 - pc));
      if (Math.abs(next[i]! - 0.5) > 0.49) certain++;
    }
    belief = next;
    if (certain === prevCertain) break;
    prevCertain = certain;
  }
  return belief;
}

// ------------------------------------------------------------- propagation
//
// Seeds say which lines are dirty; with no seeds every line is dirty.

function propagate(
  p: Puzzle,
  grid: Int8Array,
  seedRows?: number[],
  seedCols?: number[],
): boolean {
  const { width: W, height: H } = p;
  const rowQueue: number[] = [];
  const colQueue: number[] = [];
  const rowIn = new Uint8Array(H);
  const colIn = new Uint8Array(W);
  if (seedRows === undefined) {
    for (let y = 0; y < H; y++) { rowIn[y] = 1; rowQueue.push(y); }
    for (let x = 0; x < W; x++) { colIn[x] = 1; colQueue.push(x); }
  } else {
    for (const y of seedRows) if (!rowIn[y]) { rowIn[y] = 1; rowQueue.push(y); }
    for (const x of seedCols ?? []) if (!colIn[x]) { colIn[x] = 1; colQueue.push(x); }
  }
  const line = new Int8Array(Math.max(W, H));

  while (rowQueue.length > 0 || colQueue.length > 0) {
    while (rowQueue.length > 0) {
      const y = rowQueue.pop()!;
      rowIn[y] = 0;
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x]!;
      const res = linePossibilities(line.subarray(0, W), p.rowClues[y]!);
      if (res === null) return false;
      const [canE, canF] = res;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          if (canE[x] && !canF[x]) {
            grid[y * W + x] = EMPTY;
            if (!colIn[x]) { colIn[x] = 1; colQueue.push(x); }
          } else if (canF[x] && !canE[x]) {
            grid[y * W + x] = FILLED;
            if (!colIn[x]) { colIn[x] = 1; colQueue.push(x); }
          }
        }
      }
    }
    while (colQueue.length > 0) {
      const x = colQueue.pop()!;
      colIn[x] = 0;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
      const res = linePossibilities(line.subarray(0, H), p.colClues[x]!);
      if (res === null) return false;
      const [canE, canF] = res;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          if (canE[y] && !canF[y]) {
            grid[y * W + x] = EMPTY;
            if (!rowIn[y]) { rowIn[y] = 1; rowQueue.push(y); }
          } else if (canF[y] && !canE[y]) {
            grid[y * W + x] = FILLED;
            if (!rowIn[y]) { rowIn[y] = 1; rowQueue.push(y); }
          }
        }
      }
    }
  }
  return true;
}

// ------------------------------------------------------------------ search

let probeBudget = 0;
let branchBudget = 0;
const DBG = typeof process !== 'undefined' && !!process.env.NONO_DEBUG;
let statProbes = 0;
let statLearned = 0;

function isSolved(grid: Int8Array): boolean {
  for (const v of grid) if (v === UNKNOWN) return false;
  return true;
}

function search(p: Puzzle, grid: Int8Array, belief: Float64Array | null): Int8Array | null {
  const { width: W } = p;
  for (;;) {
    if (!propagate(p, grid)) return null;
    if (isSolved(grid)) return grid;

    // ---- probing round ----
    // Order: most certain beliefs first (a near-forced cell's other value
    // is the likeliest contradiction in the grid), scan order otherwise.
    const unknowns: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns.push(i);
    if (belief !== null) {
      unknowns.sort((a, b) =>
        Math.abs(belief[b]! - 0.5) - Math.abs(belief[a]! - 0.5) || a - b);
    }
    let learned = false;
    let probedThisRound = 0;
    for (const cell of unknowns) {
      if (grid[cell] !== UNKNOWN) continue;
      if (probeBudget <= 0) break;
      if (probedThisRound >= 700) break;
      probedThisRound++;
      statProbes++;
      const cx = cell % W;
      const cy = (cell - cx) / W;
      const gF = new Int8Array(grid);
      gF[cell] = FILLED;
      const okF = propagate(p, gF, [cy], [cx]);
      probeBudget--;
      if (probeBudget <= 0 && !okF) { /* fallthrough */ }
      const gE = new Int8Array(grid);
      gE[cell] = EMPTY;
      const okE = propagate(p, gE, [cy], [cx]);
      probeBudget--;
      if (!okF && !okE) return null;
      if (!okF || !okE) {
        // One value is impossible: adopt the other probe's whole grid,
        // which already carries every deduction from that value.
        const adopted = !okF ? gE : gF;
        grid.set(adopted);
        learned = true;
        statLearned++;
        break;
      }
      // Both values survive: any cell both probes settled the same way
      // holds unconditionally.
      let merged = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          grid[i] = gF[i]!;
          merged = true;
        }
      }
      if (merged) { learned = true; statLearned++; break; }
    }
    if (learned) continue;
    if (DBG) console.error('probing stalled, unknowns', unknowns.length, 'probes used', statProbes);

    // ---- branching ----
    if (branchBudget-- <= 0) return null;
    // Branch cell: fewest unknowns in its row plus column; tie-break by
    // belief certainty (a swing cell splits the space most evenly is NOT
    // wanted here -- the most constrained cell prunes fastest).
    const { height: H } = p;
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === UNKNOWN) { rowUnknown[y]!++; colUnknown[x]!++; }
    let best = -1;
    let bestScore = Infinity;
    for (let y = 0; y < H; y++) {
      if (rowUnknown[y] === 0) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const s = rowUnknown[y]! + colUnknown[x]!;
        if (s < bestScore) { bestScore = s; best = y * W + x; }
      }
    }
    const pref = belief !== null && belief[best]! > 0.5 ? FILLED : EMPTY;
    for (const v of [pref, pref === FILLED ? EMPTY : FILLED]) {
      const copy = new Int8Array(grid);
      copy[best] = v;
      const res = search(p, copy, belief);
      if (res !== null) return res;
      if (branchBudget <= 0 || probeBudget <= 0) return null;
    }
    return null;
  }
}

function solvePuzzle(p: Puzzle): Int8Array {
  const cells0 = p.width * p.height;
  probeBudget = cells0 < 900 ? 60000 : cells0 <= 2600 ? 25000 : 15000;
  branchBudget = cells0 < 900 ? 2000 : cells0 <= 2600 ? 250 : 120;
  statProbes = 0;
  statLearned = 0;
  const grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
  // Beliefs only pay off on the larger, propagation-resistant puzzles.
  let belief: Float64Array | null = null;
  if (p.width * p.height >= 900) {
    const g0 = new Int8Array(grid);
    if (propagate(p, g0)) belief = runBeliefs(p, g0);
  }
  const solved = search(p, grid, belief);
  if (DBG) console.error('probes', statProbes, 'learned events', statLearned);
  if (solved !== null) return solved;
  const partial = new Int8Array(p.width * p.height).fill(UNKNOWN);
  propagate(p, partial);
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return partial;
}

// --------------------------------------------------------------------- main

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
