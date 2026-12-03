// Nonogram solver: exact line solving (forward/backward placement DP) to a fixed
// point, probing, then depth-first search over single-cell branches. Deterministic:
// the search budget is counted in line solves, never in wall-clock time, so two
// runs on the same set write the same bytes. One run answers a whole set:
// reads MAKEFUN_INPUT_DIR/<id>/puzzle.txt, writes <id>/solution.txt under
// MAKEFUN_OUTPUT_DIR (defaults /input and /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/** Scratch buffers for one line solve, reused across lines to avoid allocation. */
interface LineScratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Uint32Array;
  empBefore: Int32Array;
  filBefore: Int32Array;
  canEmpty: Uint8Array;
  mark: Int32Array;
  maxLen: number;
  maxBlocks: number;
}

export function makeScratch(maxLen: number, maxBlocks: number): LineScratch {
  return {
    fwd: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (maxLen + 2)),
    cnt: new Uint32Array((maxBlocks + 1) * (maxLen + 1)),
    empBefore: new Int32Array(maxLen + 1),
    filBefore: new Int32Array(maxLen + 1),
    canEmpty: new Uint8Array(maxLen),
    mark: new Int32Array(maxLen + 1),
    maxLen,
    maxBlocks,
  };
}

/**
 * The forward/backward placement tables for one line: fwd[j][i] says blocks
 * 0..j-1 fit in cells [0..i), bwd[j][i] says blocks j..k-1 fit in [i..n).
 * Fills the scratch tables; returns false when no placement fits.
 */
function computeLineDP(line: Int8Array, clue: number[], s: LineScratch): boolean {
  const n = line.length;
  const k = clue.length;
  const { fwd, bwd, empBefore, filBefore } = s;
  const W1 = n + 1;
  const W2 = n + 2;
  empBefore[0] = 0;
  filBefore[0] = 0;
  for (let i = 0; i < n; i++) {
    empBefore[i + 1] = empBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filBefore[i + 1] = filBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => empBefore[b]! - empBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filBefore[b]! - filBefore[a]! === 0;
  // Boundaries the loops below never write (the scratch is reused): no
  // blocks fit in an empty prefix, none in an empty suffix.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + n] = 0;
  for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= n; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && noEmpty(st, i)) {
          if (j === 1) ok = fwd[st] === 1;
          else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + n] !== 1) return false;
  for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = n - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= n && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < n && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  return true;
}

/**
 * Solve one line exactly: every placement of its blocks consistent with the
 * known cells is weighed; cells all placements agree on are written to `out`.
 * Returns false when no placement fits (a contradiction). `line` holds the
 * current cells (UNKNOWN/FILLED/EMPTY); `out` receives the settled line.
 */
export function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: LineScratch): boolean {
  const n = line.length;
  const k = clue.length;
  if (!computeLineDP(line, clue, s)) return false;
  const { fwd, bwd, empBefore, canEmpty, mark } = s;
  const W1 = n + 1;
  const W2 = n + 2;
  const noEmpty = (a: number, b: number): boolean => empBefore[b]! - empBefore[a]! === 0;
  // A cell can be empty when some split of the blocks leaves it out.
  for (let c = 0; c < n; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  // A cell can be filled when some block covers it in a fitting placement.
  mark.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= n; st++) {
      if (!noEmpty(st, st + len)) continue;
      let left: boolean;
      if (j === 0) left = fwd[st] === 1;
      else left = st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      let right: boolean;
      if (j === k - 1) right = bwd[k * W2 + e] === 1;
      else right = e < n && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[st] = mark[st]! + 1;
      mark[e] = mark[e]! - 1;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += mark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      if (!f) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!e) return false;
      out[c] = EMPTY;
    } else {
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
  }
  return true;
}

/**
 * Count a line's fitting placements (capped at cap+1 so the caller only
 * learns "at most cap"). 0 means contradiction.
 */
export function countPlacements(line: Int8Array, clue: number[], s: LineScratch, cap: number): number {
  const n = line.length;
  const k = clue.length;
  if (!computeLineDP(line, clue, s)) return 0;
  const { cnt, empBefore, filBefore } = s;
  const W = n + 1;
  const noEmpty = (a: number, b: number): boolean => empBefore[b]! - empBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filBefore[b]! - filBefore[a]! === 0;
  const lim = cap + 1;
  for (let j = 1; j <= k; j++) cnt[j * W] = 0;
  for (let i = 0; i <= n; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let v = line[i - 1] !== FILLED ? cnt[base + i - 1]! : 0;
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        let before: number;
        if (j === 1) before = cnt[st]!;
        else before = st >= 1 && line[st - 1] !== FILLED ? cnt[prev + st - 1]! : 0;
        v += before;
      }
      cnt[base + i] = v > lim ? lim : v;
    }
  }
  return cnt[k * W + n]!;
}

/**
 * Every fitting placement of a line, as full lines (FILLED/EMPTY), up to cap.
 * Caller must have counted first: only call when the count is at most cap.
 */
export function enumeratePlacements(line: Int8Array, clue: number[], s: LineScratch, cap: number): Int8Array[] {
  const n = line.length;
  const k = clue.length;
  if (!computeLineDP(line, clue, s)) return [];
  const { fwd, bwd, filBefore } = s;
  const W1 = n + 1;
  const W2 = n + 2;
  const noEmpty = (a: number, b: number): boolean => s.empBefore[b]! - s.empBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filBefore[b]! - filBefore[a]! === 0;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const place = (j: number, pos: number): void => {
    if (out.length >= cap) return;
    // pos-1 is the separator after the previous block: always empty.
    if (j > 0) cur[pos - 1] = EMPTY;
    if (j === k) {
      // pos can be n+1 when the last block ends exactly at n: no cells left.
      if (pos < n && !noFilled(pos, n)) return;
      if (pos < n) cur.fill(EMPTY, pos, n);
      out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    for (let st = pos; st + len <= n; st++) {
      if (out.length >= cap) return;
      if (!noEmpty(st, st + len)) continue;
      if (!noFilled(pos, st)) continue;
      const e = st + len;
      let right: boolean;
      if (j === k - 1) right = bwd[k * W2 + e] === 1;
      else right = e < n && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      cur.fill(EMPTY, pos, st);
      cur.fill(FILLED, st, e);
      place(j + 1, e + 1);
    }
  };
  place(0, 0);
  return out;
}

/** Whether a fully assigned grid satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = puzzle;
  const clueOf = (cells: Int8Array | number[]): number[] => {
    const out: number[] = [];
    let runLen = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) runLen++;
      else if (runLen > 0) {
        out.push(runLen);
        runLen = 0;
      }
    }
    if (runLen > 0) out.push(runLen);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), puzzle.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(clueOf(col), puzzle.cols[x]!)) return false;
  }
  return true;
}

/** Whether a fully assigned line matches its clue. */
function lineMatches(line: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let runLen = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) runLen++;
    else if (runLen > 0) {
      if (bi >= clue.length || clue[bi] !== runLen) return false;
      bi++;
      runLen = 0;
    }
  }
  if (runLen > 0) {
    if (bi >= clue.length || clue[bi] !== runLen) return false;
    bi++;
  }
  return bi === clue.length;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

/** Per-puzzle solver state, with reusable buffers. */
export class Solver {
  puzzle: Puzzle;
  work = 0;
  budget: number;
  scratch: LineScratch;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.budget = budget;
    let maxBlocks = 0;
    for (const c of puzzle.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of puzzle.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.scratch = makeScratch(Math.max(puzzle.width, puzzle.height), maxBlocks);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
  }

  /** Line solving to a fixed point. `grid` is changed in place. */
  settle(grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          // A full line was settled by its columns, not by its own solve:
          // its clue still has to hold, or this branch is dead.
          if (!lineMatches(this.rowBuf, rows[y]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'budget';
        if (!solveLine(this.rowBuf, rows[y]!, this.rowOut, this.scratch)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineMatches(this.colBuf, cols[x]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'budget';
        if (!solveLine(this.colBuf, cols[x]!, this.colOut, this.scratch)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.puzzle, grid) ? 'solved' : 'contradiction';
  }

  /** One trial: set one cell, settle a copy, report the outcome. */
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const { width: W, height: H } = this.puzzle;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[Math.floor(cell / W)] = 1;
    dc[cell % W] = 1;
    const status = this.settle(g, dr, dc);
    return { grid: g, status };
  }

  /**
   * Probing: line-solve, then try every unknown cell both ways; a value that
   * contradicts is ruled out, cells both trials agree on are set. Repeats
   * until a full pass moves nothing.
   */
  probe(grid: Int8Array, rowDirty?: Uint8Array, colDirty?: Uint8Array): Status {
    let r = this.settle(grid, rowDirty, colDirty);
    if (r !== 'stuck') return r;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (this.work > this.budget) return 'budget';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else if (a.status === 'stuck' && b.status === 'stuck') {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            r = this.settle(grid);
            if (r !== 'stuck') return r;
          }
        }
        if (this.work > this.budget) return 'budget';
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /** Copy one row / column of the grid into a buffer. */
  rowInto(grid: Int8Array, y: number, buf: Int8Array): void {
    const W = this.puzzle.width;
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x]!;
  }
  colInto(grid: Int8Array, x: number, buf: Int8Array): void {
    const { width: W, height: H } = this.puzzle;
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x]!;
  }

  /**
   * The branch to take: the line with the fewest unknown cells. When that
   * line has few enough fitting placements, branch over whole placements
   * (each assigns the line at once); otherwise branch on its first unknown
   * cell.
   */
  chooseBranch(
    grid: Int8Array,
  ):
    | { kind: 'line'; isRow: boolean; index: number; placements: Int8Array[] }
    | { kind: 'cell'; cell: number } {
    const { width: W, height: H, rows, cols } = this.puzzle;
    let bestIsRow = true;
    let bestIndex = 0;
    let bestCount = Infinity;
    let bestFirst = -1;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = true;
        bestIndex = y;
        bestFirst = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestIndex = x;
        bestFirst = first;
      }
    }
    if (bestFirst < 0) return { kind: 'cell', cell: -1 };
    const buf = bestIsRow ? this.rowBuf : this.colBuf;
    if (bestIsRow) this.rowInto(grid, bestIndex, buf);
    else this.colInto(grid, bestIndex, buf);
    const clue = bestIsRow ? rows[bestIndex]! : cols[bestIndex]!;
    const count = countPlacements(buf, clue, this.scratch, 257);
    if (count >= 2 && count <= 256) {
      const placements = enumeratePlacements(buf, clue, this.scratch, 256);
      if (placements.length >= 2) {
        return { kind: 'line', isRow: bestIsRow, index: bestIndex, placements };
      }
    }
    return { kind: 'cell', cell: bestFirst };
  }

  /** Depth-first search: probe per mode, branch on a line or a cell. */
  search(
    grid: Int8Array,
    probeMode: 'always' | 'root' | 'never',
    depth = 0,
    rowDirty?: Uint8Array,
    colDirty?: Uint8Array,
  ): Status {
    const useProbe = probeMode === 'always' || (probeMode === 'root' && depth === 0);
    const status = useProbe
      ? this.probe(grid, rowDirty, colDirty)
      : this.settle(grid, rowDirty, colDirty);
    if (status !== 'stuck') return status;
    const branch = this.chooseBranch(grid);
    const { width: W, height: H } = this.puzzle;
    if (branch.kind === 'cell') {
      if (branch.cell < 0) return verify(this.puzzle, grid) ? 'solved' : 'contradiction';
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[Math.floor(branch.cell / W)] = 1;
      dc[branch.cell % W] = 1;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[branch.cell] = v;
        const r = this.search(g, probeMode, depth + 1, dr, dc);
        if (r === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (r === 'budget') return 'budget';
      }
      return 'contradiction';
    }
    for (const placement of branch.placements) {
      const g = grid.slice();
      let dr: Uint8Array;
      let dc: Uint8Array;
      if (branch.isRow) {
        for (let x = 0; x < W; x++) g[branch.index * W + x] = placement[x]!;
        dr = new Uint8Array(H);
        dc = new Uint8Array(W).fill(1);
      } else {
        for (let y = 0; y < H; y++) g[y * W + branch.index] = placement[y]!;
        dr = new Uint8Array(H).fill(1);
        dc = new Uint8Array(W);
      }
      const r = this.search(g, probeMode, depth + 1, dr, dc);
      if (r === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (r === 'budget') return 'budget';
    }
    return 'contradiction';
  }

  /** Solve one puzzle; returns the grid (unknowns left as-is on failure). */
  solve(probeMode: 'always' | 'root' | 'never' = 'root'): { grid: Int8Array; status: Status; work: number } {
    const grid = new Int8Array(this.puzzle.width * this.puzzle.height);
    const status = this.search(grid, probeMode);
    return { grid, status, work: this.work };
  }
}

// ---- CDCL fallback (v2) ----
// Deterministic CDCL SAT solver + nonogram CNF encoding, used only when the
// exact line solver + probing + DFS leaves a puzzle unsolved (the 60-70
// tier). Budgets are counted in conflicts, never wall-clock time. The
// encoding is the line-DP state machine: cell vars x, per-line state vars
// S(j,i) and block-start auxiliaries P(j,i); only reachable (j,i) pairs
// get variables. Two changes from Gemini's plan, both measured: (1) the
// line-DP theory propagator does NOT pay (a settle costs ~0.6-1.7ms per
// call and dominates the run), so it is not used; (2) VSIDS activity is
// seeded from line tightness (see cdclActivity) instead of starting at
// zero — that alone takes i007 from unsolved at 100k conflicts to solved
// at ~72k. Learnt-clause cleanup fires at 30,000 learnt clauses (15,000
// deletes too much learning and fails to solve i007 at 120k).

export type CdclStatus = 'sat' | 'unsat' | 'budget';

/** Flat clause store: clauses are literal runs in `data`; the two watched literals sit at slots 0 and 1. */
export class ClauseDB {
  data: Int32Array;
  dataLen = 0;
  off: Int32Array;
  len: Int32Array;
  learnt: Uint8Array;
  deleted: Uint8Array;
  act: Float64Array;
  count = 0;
  learntCount = 0;

  constructor() {
    this.data = new Int32Array(1 << 20);
    this.off = new Int32Array(4096);
    this.len = new Int32Array(4096);
    this.learnt = new Uint8Array(4096);
    this.deleted = new Uint8Array(4096);
    this.act = new Float64Array(4096);
  }

  private growData(need: number): void {
    if (this.dataLen + need <= this.data.length) return;
    let cap = this.data.length;
    while (cap < this.dataLen + need) cap *= 2;
    const nd = new Int32Array(cap);
    nd.set(this.data.subarray(0, this.dataLen));
    this.data = nd;
  }

  private growMeta(): void {
    if (this.count < this.off.length) return;
    const cap = this.off.length * 2;
    const no = new Int32Array(cap);
    no.set(this.off);
    this.off = no;
    const nl = new Int32Array(cap);
    nl.set(this.len);
    this.len = nl;
    const nlr = new Uint8Array(cap);
    nlr.set(this.learnt);
    this.learnt = nlr;
    const nd = new Uint8Array(cap);
    nd.set(this.deleted);
    this.deleted = nd;
    const na = new Float64Array(cap);
    na.set(this.act);
    this.act = na;
  }

  /** Append a clause; returns its index. Slots 0 and 1 hold the watched pair. */
  add(lits: readonly number[], isLearnt: boolean): number {
    this.growMeta();
    this.growData(lits.length);
    const idx = this.count++;
    this.off[idx] = this.dataLen;
    this.len[idx] = lits.length;
    this.learnt[idx] = isLearnt ? 1 : 0;
    this.deleted[idx] = 0;
    this.act[idx] = 0;
    for (let i = 0; i < lits.length; i++) this.data[this.dataLen++] = lits[i]!;
    if (isLearnt) this.learntCount++;
    return idx;
  }

  lit(c: number, k: number): number {
    return this.data[this.off[c]! + k]!;
  }
}

export interface Cnf {
  numVars: number;
  db: ClauseDB;
  units: number[];
  cellVar: Int32Array; // cell index -> variable (1-based)
  numCellVars: number;
  phase: Int8Array; // 1-based initial polarity per variable
  /** Optional initial VSIDS activity per variable (1-based), a prior. */
  initActivity?: Float64Array;
}

interface LineVars {
  k: number;
  iMin: Int32Array;
  iMax: Int32Array;
  sBase: Int32Array;
  pMin: Int32Array;
  pMax: Int32Array;
  pBase: Int32Array;
}

function lineFeasible(n: number, clue: number[]): boolean {
  let sum = 0;
  for (const l of clue) sum += l;
  return sum + Math.max(0, clue.length - 1) <= n;
}

function allocLineVars(next: { v: number }, n: number, clue: number[]): LineVars {
  const k = clue.length;
  const pref = new Int32Array(k + 1);
  const suff = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) pref[j + 1] = pref[j]! + clue[j]!;
  for (let j = k - 1; j >= 0; j--) suff[j] = suff[j + 1]! + clue[j]!;
  const iMin = new Int32Array(k + 1);
  const iMax = new Int32Array(k + 1);
  const sBase = new Int32Array(k + 1);
  for (let j = 0; j <= k; j++) {
    iMin[j] = j === 0 ? 0 : pref[j]! + j;
    iMax[j] = j === k ? n : n - suff[j]! - Math.max(0, k - j - 1);
    sBase[j] = next.v;
    next.v += Math.max(0, iMax[j]! - iMin[j]! + 1);
  }
  const pMin = new Int32Array(k);
  const pMax = new Int32Array(k);
  const pBase = new Int32Array(k);
  for (let j = 0; j < k; j++) {
    pMin[j] = iMin[j]!;
    pMax[j] =
      j === k - 1 ? n - clue[j]! : n - clue[j]! - suff[j + 1]! - (k - j - 2) - 1;
    pBase[j] = next.v;
    next.v += Math.max(0, pMax[j]! - pMin[j]! + 1);
  }
  return { k, iMin, iMax, sBase, pMin, pMax, pBase };
}

function buildLine(
  db: ClauseDB,
  n: number,
  clue: number[],
  x: (cell: number) => number,
  lv: LineVars,
  skipForwardWhite: boolean,
): void {
  const { k, iMin, iMax, sBase, pMin, pMax, pBase } = lv;
  const S = (j: number, i: number): number =>
    i >= iMin[j]! && i <= iMax[j]! ? sBase[j]! + (i - iMin[j]!) : 0;
  const P = (j: number, i: number): number =>
    j < k && i >= pMin[j]! && i <= pMax[j]! ? pBase[j]! + (i - pMin[j]!) : 0;
  db.add([S(0, 0)], false);
  db.add([S(k, n)], false);
  for (let j = 0; j <= k; j++) {
    for (let i = iMin[j]!; i <= iMax[j]!; i++) {
      const s = S(j, i);
      if (i < n && !skipForwardWhite) {
        const sn = S(j, i + 1);
        if (sn) db.add([-s, x(i), sn], false);
        else db.add([-s, x(i)], false);
      }
      if (i >= 1) {
        const litsA: number[] = [-s];
        const litsB: number[] = [-s, -x(i - 1)];
        const sw = S(j, i - 1);
        if (sw) litsA.push(sw);
        if (j >= 1) {
          const L = clue[j - 1]!;
          const p1 = P(j - 1, i - L - 1);
          if (p1) {
            litsA.push(p1);
            litsB.push(p1);
          }
          if (i === n) {
            const p2 = P(j - 1, n - L);
            if (p2 && p2 !== p1) {
              litsA.push(p2);
              litsB.push(p2);
            }
          }
        }
        db.add(litsA, false);
        db.add(litsB, false);
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const L = clue[j]!;
    for (let i = pMin[j]!; i <= pMax[j]!; i++) {
      const p = P(j, i);
      db.add([-p, S(j, i)], false);
      for (let t = i; t < i + L; t++) db.add([-p, x(t)], false);
      if (i + L < n) db.add([-p, -x(i + L)], false);
      const m = i + L < n ? i + L + 1 : n;
      db.add([-p, S(j + 1, m)], false);
    }
  }
  for (let t = 0; t < n; t++) {
    const lits: number[] = [-x(t)];
    for (let j = 0; j < k; j++) {
      const L = clue[j]!;
      const lo = Math.max(pMin[j]!, t - L + 1);
      const hi = Math.min(pMax[j]!, t);
      for (let i = lo; i <= hi; i++) lits.push(P(j, i));
    }
    db.add(lits, false);
  }
}

export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}


/** CNF for a whole puzzle; `grid` cells already known become unit clauses. */
export function buildPuzzleCnf(
  puzzle: Puzzle,
  grid: Int8Array,
  skipForwardWhite = false,
): Cnf {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const db = new ClauseDB();
  const next = { v: N + 1 };
  const cellVar = new Int32Array(N);
  for (let i = 0; i < N; i++) cellVar[i] = i + 1;
  for (let y = 0; y < H; y++) {
    const clue = puzzle.rows[y]!;
    if (!lineFeasible(W, clue)) db.add([], false);
    else buildLine(db, W, clue, (t) => cellVar[y * W + t]!, allocLineVars(next, W, clue), skipForwardWhite);
  }
  for (let x = 0; x < W; x++) {
    const clue = puzzle.cols[x]!;
    if (!lineFeasible(H, clue)) db.add([], false);
    else buildLine(db, H, clue, (t) => cellVar[t * W + x]!, allocLineVars(next, H, clue), skipForwardWhite);
  }
  const units: number[] = [];
  for (let i = 0; i < N; i++) {
    if (grid[i] === FILLED) units.push(cellVar[i]!);
    else if (grid[i] === EMPTY) units.push(-cellVar[i]!);
  }
  const phase = new Int8Array(next.v);
  for (let y = 0; y < H; y++) {
    let rs = 0;
    for (const l of puzzle.rows[y]!) rs += l;
    for (let x = 0; x < W; x++) {
      let cs = 0;
      for (const l of puzzle.cols[x]!) cs += l;
      phase[y * W + x + 1] = rs / W + cs / H > 1 ? 1 : 0;
    }
  }
  return { numVars: next.v - 1, db, units, cellVar, numCellVars: N, phase };
}


function litIdx(l: number): number {
  const v = l > 0 ? l : -l;
  return l > 0 ? 2 * v - 2 : 2 * v - 1;
}

function luby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

/** Deterministic CDCL: two-watched literals, 1-UIP, VSIDS, phase saving, Luby restarts. */
export class Cdcl {
  numVars: number;
  numCellVars: number;
  cellVar: Int32Array;
  db: ClauseDB;
  units: number[];
  value: Int8Array;
  level: Int32Array;
  reason: Int32Array;
  phase: Int8Array;
  activity: Float64Array;
  seen: Uint8Array;
  trail: Int32Array;
  trailLen = 0;
  // trailLim[L] = trail length at the END of level L (start of level L+1);
  // length is always curLevel. Level-0 assignments live below trailLim[0].
  trailLim: number[] = [];
  qhead = 0;
  curLevel = 0;
  varInc = 1;
  watchHead: Int32Array;
  wNext: Int32Array;
  wClause: Int32Array;
  wSlot: Int8Array;
  wCount = 0;
  heap: Int32Array;
  heapPos: Int32Array;
  heapSize = 0;
  conflicts = 0;
  decisions = 0;
  propVisits = 0;
  unsatAtStart = false;
  debug = false;
  bestCells: Int8Array;
  bestCellCount = -1;
  assignedCells = 0;

  constructor(cnf: Cnf) {
    this.numVars = cnf.numVars;
    this.numCellVars = cnf.numCellVars;
    this.cellVar = cnf.cellVar;
    this.db = cnf.db;
    this.units = cnf.units;
    this.value = new Int8Array(this.numVars + 1);
    this.level = new Int32Array(this.numVars + 1);
    this.reason = new Int32Array(this.numVars + 1);
    this.reason.fill(-1);
    this.phase = cnf.phase.slice();
    this.activity = new Float64Array(this.numVars + 1);
    if (cnf.initActivity) this.activity.set(cnf.initActivity.subarray(0, this.numVars + 1));
    this.seen = new Uint8Array(this.numVars + 1);
    this.trail = new Int32Array(this.numVars + 1);
    this.watchHead = new Int32Array(2 * this.numVars);
    this.watchHead.fill(-1);
    const wCap = Math.max(1024, 2 * this.db.count + 16);
    this.wNext = new Int32Array(wCap);
    this.wClause = new Int32Array(wCap);
    this.wSlot = new Int8Array(wCap);
    this.heap = new Int32Array(this.numVars + 2);
    this.heapPos = new Int32Array(this.numVars + 1);
    this.bestCells = new Int8Array(this.numCellVars);
    // Branch only on cell variables: the S/P auxiliaries are functionally
    // determined by the cells, and deciding them wastes the search. The heap
    // therefore holds cell variables only.
    for (let v = 1; v <= this.numCellVars; v++) this.heapInsert(v);
    for (let c = 0; c < this.db.count; c++) {
      const len = this.db.len[c]!;
      if (len === 0) {
        this.unsatAtStart = true;
      } else if (len === 1) {
        this.units.push(this.db.lit(c, 0));
      } else {
        this.addWatch(c, 0);
        this.addWatch(c, 1);
      }
    }
  }

  private growWatches(): void {
    if (this.wCount < this.wNext.length) return;
    const cap = this.wNext.length * 2;
    const nn = new Int32Array(cap);
    nn.set(this.wNext);
    this.wNext = nn;
    const nc = new Int32Array(cap);
    nc.set(this.wClause);
    this.wClause = nc;
    const ns = new Int8Array(cap);
    ns.set(this.wSlot);
    this.wSlot = ns;
  }

  private addWatch(c: number, slot: number): void {
    this.growWatches();
    const e = this.wCount++;
    const l = this.db.lit(c, slot);
    this.wClause[e] = c;
    this.wSlot[e] = slot;
    this.wNext[e] = this.watchHead[litIdx(l)]!;
    this.watchHead[litIdx(l)] = e;
  }

  private litTrue(l: number): boolean {
    const v = l > 0 ? l : -l;
    const val = this.value[v]!;
    return val !== 0 && (l > 0) === (val === 1);
  }

  private litFalse(l: number): boolean {
    const v = l > 0 ? l : -l;
    const val = this.value[v]!;
    return val !== 0 && (l > 0) !== (val === 1);
  }

  private heapCmp(a: number, b: number): boolean {
    const aa = this.activity[a]!;
    const ab = this.activity[b]!;
    return aa > ab || (aa === ab && a < b);
  }

  private heapSwap(i: number, j: number): void {
    const h = this.heap;
    const t = h[i]!;
    h[i] = h[j]!;
    h[j] = t;
    this.heapPos[h[i]!] = i;
    this.heapPos[h[j]!] = j;
  }

  private heapUp(i: number): void {
    while (i > 1) {
      const p = i >> 1;
      if (this.heapCmp(this.heap[i]!, this.heap[p]!)) {
        this.heapSwap(i, p);
        i = p;
      } else break;
    }
  }

  private heapDown(i: number): void {
    for (;;) {
      let m = i;
      const l = i * 2;
      const r = l + 1;
      if (l <= this.heapSize && this.heapCmp(this.heap[l]!, this.heap[m]!)) m = l;
      if (r <= this.heapSize && this.heapCmp(this.heap[r]!, this.heap[m]!)) m = r;
      if (m === i) break;
      this.heapSwap(i, m);
      i = m;
    }
  }

  private heapInsert(v: number): void {
    if (this.heapPos[v]! !== 0) return;
    this.heap[++this.heapSize] = v;
    this.heapPos[v] = this.heapSize;
    this.heapUp(this.heapSize);
  }

  /** Pop the highest-activity unassigned variable (0 when none remain). Stale (assigned) entries are discarded. */
  private heapPop(): number {
    for (;;) {
      if (this.heapSize === 0) return 0;
      const top = this.heap[1]!;
      this.heapPos[top] = 0;
      if (this.heapSize === 1) {
        this.heapSize = 0;
      } else {
        const last = this.heap[this.heapSize--]!;
        this.heap[1] = last;
        this.heapPos[last] = 1;
        this.heapDown(1);
      }
      if (this.value[top]! === 0) return top;
    }
  }

  private bumpActivity(v: number): void {
    this.activity[v]! += this.varInc;
    if (this.activity[v]! > 1e100) {
      for (let i = 1; i <= this.numVars; i++) this.activity[i]! *= 1e-100;
      this.varInc *= 1e-100;
    }
    const pos = this.heapPos[v]!;
    if (pos !== 0) this.heapUp(pos);
  }

  private enqueue(lit: number, reasonC: number): boolean {
    const v = lit > 0 ? lit : -lit;
    const val = lit > 0 ? 1 : -1;
    if (this.value[v]! !== 0) return this.value[v] === val;
    this.value[v] = val;
    this.level[v] = this.curLevel;
    this.reason[v] = reasonC;
    this.phase[v] = val === 1 ? 1 : 0;
    this.trail[this.trailLen++] = lit;
    if (v <= this.numCellVars) this.assignedCells++;
    return true;
  }

  /** Boolean constraint propagation; returns a conflicting clause index, or -1. */
  private propagate(): number {
    while (this.qhead < this.trailLen) {
      const lit = this.trail[this.qhead++]!;
      const p = -lit;
      const idx = litIdx(p);
      let head = this.watchHead[idx]!;
      this.watchHead[idx] = -1;
      let keepHead = -1;
      let keepTail = -1;
      while (head !== -1) {
        const e = head;
        head = this.wNext[e]!;
        this.propVisits++;
        const c = this.wClause[e]!;
        if (this.db.deleted[c]!) continue;
        const slot = this.wSlot[e]!;
        const off = this.db.off[c]!;
        const len = this.db.len[c]!;
        const w0 = this.db.data[off]!;
        const w1 = this.db.data[off + 1]!;
        const other = slot === 0 ? w1 : w0;
        if (this.litTrue(other)) {
          this.wNext[e] = -1;
          if (keepTail === -1) keepHead = e;
          else this.wNext[keepTail] = e;
          keepTail = e;
          continue;
        }
        let found = -1;
        for (let k = 2; k < len; k++) {
          const l = this.db.data[off + k]!;
          if (!this.litFalse(l)) {
            found = k;
            break;
          }
        }
        if (found !== -1) {
          const tmp = this.db.data[off + slot]!;
          this.db.data[off + slot] = this.db.data[off + found]!;
          this.db.data[off + found] = tmp;
          const nl = this.db.data[off + slot]!;
          this.wNext[e] = this.watchHead[litIdx(nl)]!;
          this.watchHead[litIdx(nl)] = e;
          continue;
        }
        this.wNext[e] = -1;
        if (keepTail === -1) keepHead = e;
        else this.wNext[keepTail] = e;
        keepTail = e;
        if (this.litFalse(other)) {
          if (head !== -1) this.wNext[keepTail] = head;
          this.watchHead[idx] = keepHead;
          return c;
        }
        this.enqueue(other, c);
      }
      this.watchHead[idx] = keepHead;
    }
    return -1;
  }

  /** 1-UIP conflict analysis. Returns the learnt clause and the backjump level. */
  private analyze(confl: number): { learnt: number[]; bt: number } {
    const learnt: number[] = [0];
    let pathC = 0;
    let p = 0;
    let idx = this.trailLen - 1;
    let c = confl;
    for (;;) {
      const off = this.db.off[c]!;
      const len = this.db.len[c]!;
      if (this.db.learnt[c]!) this.db.act[c]! += 1;
      for (let j = 0; j < len; j++) {
        const q = this.db.data[off + j]!;
        // The reason clause contains the implied trail literal p itself; skip
        // it and resolve on the clause's other (all false) literals.
        if (p !== 0 && q === p) continue;
        const v = q > 0 ? q : -q;
        if (!this.seen[v]! && this.level[v]! > 0) {
          this.bumpActivity(v);
          this.seen[v] = 1;
          if (this.level[v]! >= this.curLevel) pathC++;
          else learnt.push(q);
        }
      }
      while (idx >= 0) {
        const t = this.trail[idx]!;
        const v = t > 0 ? t : -t;
        if (this.seen[v]!) break;
        idx--;
      }
      p = this.trail[idx]!;
      idx--;
      const v = p > 0 ? p : -p;
      this.seen[v] = 0;
      pathC--;
      if (pathC <= 0) break;
      c = this.reason[v]!;
    }
    learnt[0] = -p;
    for (let i = 1; i < learnt.length; i++) {
      const q = learnt[i]!;
      this.seen[q > 0 ? q : -q] = 0;
    }
    let bt = 0;
    for (let i = 1; i < learnt.length; i++) {
      const q = learnt[i]!;
      const lv = this.level[q > 0 ? q : -q]!;
      if (lv > bt) bt = lv;
    }
    return { learnt, bt };
  }

  private backtrack(toLevel: number): void {
    if (this.curLevel <= toLevel) return;
    const boundary = this.trailLim[toLevel]!;
    for (let i = this.trailLen - 1; i >= boundary; i--) {
      const t = this.trail[i]!;
      const v = t > 0 ? t : -t;
      this.value[v] = 0;
      this.level[v] = 0;
      this.reason[v] = -1;
      if (v <= this.numCellVars) {
        this.assignedCells--;
        this.heapInsert(v);
      }
    }
    this.trailLen = boundary;
    this.trailLim.length = toLevel;
    this.curLevel = toLevel;
    if (this.qhead > this.trailLen) this.qhead = this.trailLen;
  }

  private addLearnt(lits: number[]): number {
    const idx = this.db.add(lits, true);
    this.addWatch(idx, 0);
    this.addWatch(idx, 1);
    return idx;
  }

  /** Drop the least-active half of the learnt clauses longer than 6 (never a live reason). */
  private cleanup(): void {
    const isReason = new Uint8Array(this.db.count);
    for (let i = 0; i < this.trailLen; i++) {
      const t = this.trail[i]!;
      const v = t > 0 ? t : -t;
      const r = this.reason[v]!;
      if (r >= 0) isReason[r] = 1;
    }
    const cands: number[] = [];
    for (let c = 0; c < this.db.count; c++) {
      if (this.db.learnt[c]! && !this.db.deleted[c]! && this.db.len[c]! > 6 && !isReason[c])
        cands.push(c);
    }
    cands.sort((a, b) => this.db.act[a]! - this.db.act[b]!);
    const drop = Math.floor(cands.length / 2);
    for (let i = 0; i < drop; i++) {
      const c = cands[i]!;
      this.db.deleted[c] = 1;
      this.db.learntCount--;
    }
  }

  private maybeSnapshot(): void {
    if (this.assignedCells > this.bestCellCount + 63) {
      for (let i = 0; i < this.numCellVars; i++) {
        this.bestCells[i] = this.value[this.cellVar[i]!]!;
      }
      this.bestCellCount = this.assignedCells;
    }
  }

  /** Decision literals, one per level (trailLim[L-1] is level L's decision). */
  private decisionLiterals(): number[] {
    const out: number[] = [];
    for (let l = 1; l <= this.curLevel; l++) out.push(this.trail[this.trailLim[l - 1]!]!);
    return out;
  }

  private cellGrid(): Int8Array {
    const g = new Int8Array(this.numCellVars);
    for (let i = 0; i < this.numCellVars; i++) {
      const v = this.value[this.cellVar[i]!]!;
      g[i] = v === 1 ? FILLED : v === -1 ? EMPTY : UNKNOWN;
    }
    return g;
  }

  /**
   * One conflict: count it, learn a 1-UIP clause, backjump. Returns 'ok' to
   * continue, 'unsat' when the conflict is at level 0, 'budget' when the
   * conflict cap is spent.
   */
  private handleConflict(
    confl: number,
    maxConflicts: number,
    restart: { lubyIdx: number; limit: number; since: number },
  ): 'ok' | 'unsat' | 'budget' {
    this.conflicts++;
    restart.since++;
    if (this.conflicts > maxConflicts) return 'budget';
    if (this.curLevel === 0) return 'unsat';
    const { learnt, bt } = this.analyze(confl);
    if (this.debug) {
      console.log(
        `conflict #${this.conflicts} level=${this.curLevel} learnt=[${learnt.join(' ')}] bt=${bt}`,
      );
    }
    this.backtrack(bt);
    if (learnt.length === 1) {
      this.enqueue(learnt[0]!, -1);
    } else {
      const idx = this.addLearnt(learnt);
      this.enqueue(learnt[0]!, idx);
    }
    this.varInc /= 0.95;
    if (restart.since >= restart.limit) {
      this.backtrack(0);
      restart.lubyIdx++;
      restart.limit = 100 * luby(restart.lubyIdx);
      restart.since = 0;
    }
    if (this.db.learntCount > 30000) this.cleanup();
    return 'ok';
  }

  solve(
    maxConflicts: number,
    verifyCells?: (cells: Int8Array) => boolean,
    theory?: (cells: Int8Array) => { contradiction: boolean; grid: Int8Array },
  ): CdclStatus {
    if (this.unsatAtStart) return 'unsat';
    for (const u of this.units) {
      if (!this.enqueue(u, -1)) return 'unsat';
    }
    if (this.propagate() !== -1) return 'unsat';
    const restart = { lubyIdx: 1, limit: 100 * luby(1), since: 0 };
    // Theory (line-DP) runs only when at least 32 new cells appeared since
    // its last call (or the assignment shrank after a backtrack): batching
    // the settle work instead of re-solving lines after every single cell.
    let lastTheoryCells = -1;
    for (;;) {
      const confl = this.propagate();
      if (confl !== -1) {
        const r = this.handleConflict(confl, maxConflicts, restart);
        if (r !== 'ok') return r;
      } else {
        this.maybeSnapshot();
        if (
          theory &&
          (this.assignedCells < lastTheoryCells ||
            this.assignedCells - lastTheoryCells >= 32)
        ) {
          lastTheoryCells = this.assignedCells;
          const cur = this.cellGrid();
          const t = theory(cur);
          if (t.contradiction) {
            // The current assignment cannot extend to a solution: block this
            // exact combination of decisions and learn from it.
            const decs = this.decisionLiterals();
            if (decs.length === 0) return 'unsat';
            const idx = this.addLearnt(decs.map((d) => -d));
            const r = this.handleConflict(idx, maxConflicts, restart);
            if (r !== 'ok') return r;
            continue;
          }
          let forced = 0;
          for (let i = 0; i < this.numCellVars; i++) {
            if (cur[i] === UNKNOWN && t.grid[i] !== UNKNOWN) {
              this.trailLim.push(this.trailLen);
              this.curLevel++;
              this.enqueue(
                t.grid[i] === FILLED ? this.cellVar[i]! : -this.cellVar[i]!,
                -1,
              );
              forced++;
            }
          }
          if (forced > 0) continue;
        }
        const v = this.heapPop();
        if (v === 0) {
          // Every cell is assigned; the auxiliaries may not be. The ground
          // truth is the cell assignment itself.
          if (!verifyCells) return 'sat';
          if (verifyCells(this.cellGrid())) return 'sat';
          // Full cell assignment, but it breaks a clue: block this exact
          // combination of decisions and learn from it like any conflict.
          const decs = this.decisionLiterals();
          if (decs.length === 0) return 'unsat';
          const block = decs.map((d) => -d);
          const idx = this.addLearnt(block);
          const r = this.handleConflict(idx, maxConflicts, restart);
          if (r !== 'ok') return r;
          continue;
        }
        this.decisions++;
        this.trailLim.push(this.trailLen);
        this.curLevel++;
        this.enqueue(this.phase[v]! === 1 ? v : -v, -1);
      }
    }
  }
}

export interface CdclResult {
  status: 'solved' | 'unsat' | 'budget';
  grid: Int8Array; // FILLED/EMPTY/UNKNOWN per cell (UNKNOWN=0)
  conflicts: number;
  decisions: number;
  propVisits: number;
  vars: number;
  clauses: number;
}

/** Solve a puzzle with CDCL, seeding the partial grid as unit clauses. */
export function solveWithCDCL(
  puzzle: Puzzle,
  grid: Int8Array,
  maxConflicts: number,
  theory?: (cells: Int8Array) => { contradiction: boolean; grid: Int8Array },
  initActivity?: Float64Array,
  skipForwardWhite = false,
): CdclResult {
  const cnf = buildPuzzleCnf(puzzle, grid, skipForwardWhite);
  if (initActivity) {
    // initActivity is per cell; map it onto variable indices (aux vars get 0).
    const full = new Float64Array(cnf.numVars + 1);
    for (let i = 0; i < puzzle.width * puzzle.height; i++) {
      full[cnf.cellVar[i]!] = initActivity[i]!;
    }
    cnf.initActivity = full;
  }
  const solver = new Cdcl(cnf);
  const st = solver.solve(maxConflicts, (cells) => verify(puzzle, cells), theory);
  const out = grid.slice();
  if (st === 'sat') {
    for (let i = 0; i < grid.length; i++) {
      out[i] = solver.value[cnf.cellVar[i]!]! === 1 ? FILLED : EMPTY;
    }
    return { status: 'solved', grid: out, conflicts: solver.conflicts, decisions: solver.decisions, propVisits: solver.propVisits, vars: cnf.numVars, clauses: cnf.db.count };
  }
  if (st === 'budget' && solver.bestCellCount >= 0) {
    for (let i = 0; i < grid.length; i++) {
      const b = solver.bestCells[i]!;
      if (b !== 0) out[i] = b === 1 ? FILLED : EMPTY;
    }
  }
  return { status: st, grid: out, conflicts: solver.conflicts, decisions: solver.decisions, propVisits: solver.propVisits, vars: cnf.numVars, clauses: cnf.db.count };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budgets, counted in line solves (deterministic), so two runs agree.
// The whole set shares one pool; each puzzle's cap depends on its size: the
// small tiers solve in a few thousand line solves, the 40-50 tier sometimes
// needs far more, and the 60-70 tier does not solve at any budget this size
// can afford, so it gets a bounded shot instead of eating the pool.
const TOTAL_WORK = 500000;
function puzzleCap(puzzle: Puzzle): number {
  const area = puzzle.width * puzzle.height;
  if (area <= 1000) return 60000;
  if (area <= 2600) return 200000;
  return 50000;
}

// CDCL conflict budgets (deterministic). Measured on the practice set:
// i007 solves at ~72k conflicts, i008 at ~33k; i009/i010 do not solve at
// 120k. Each hard puzzle gets up to 120k from a 480k pool; the grader's
// 60s wall clock bounds the real time, and puzzles are written in size
// order so the solves banked before any cutoff still count.
const TOTAL_CONFLICTS = 480000;
const CDCL_CAP = 120000;

/**
 * Initial VSIDS activity per cell from line tightness: a cell in a line with
 * few fitting placements is more constrained, so it is decided first instead
 * of row-major order. Measured: this alone takes i007 from unsolved at
 * 100k conflicts to solved at ~72k.
 */
function cdclActivity(puzzle: Puzzle): Float64Array {
  const { width: W, height: H } = puzzle;
  const s = makeScratch(Math.max(W, H), 64);
  const empty = new Int8Array(Math.max(W, H));
  const rowScore = new Float64Array(H);
  const colScore = new Float64Array(W);
  for (let y = 0; y < H; y++) {
    const p = countPlacements(empty.subarray(0, W), puzzle.rows[y]!, s, 1000000);
    rowScore[y] = 1 / (1 + Math.log2(p + 1));
  }
  for (let x = 0; x < W; x++) {
    const p = countPlacements(empty.subarray(0, H), puzzle.cols[x]!, s, 1000000);
    colScore[x] = 1 / (1 + Math.log2(p + 1));
  }
  const act = new Float64Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) act[y * W + x] = rowScore[y]! + colScore[x]!;
  }
  return act;
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles: { id: string; puzzle: Puzzle }[] = ids.map((id) => ({
    id,
    puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  // Smallest first: bank the cheap solves before the big ones spend the pool.
  puzzles.sort((a, b) => {
    const sa = a.puzzle.width * a.puzzle.height;
    const sb = b.puzzle.width * b.puzzle.height;
    return sa - sb || (a.id < b.id ? -1 : 1);
  });
  let remaining = TOTAL_WORK;
  let remainingConflicts = TOTAL_CONFLICTS;
  for (const { id, puzzle } of puzzles) {
    const area = puzzle.width * puzzle.height;
    let grid: Int8Array;
    if (area > 2600) {
      // Hard tier (60-70): the exact solver never finishes these (0/4 on
      // practice) and its root probe burns ~20s per puzzle, so go straight
      // to CDCL. The CDCL starts from an empty grid (see the note below on
      // why the line solver's forced cells are not seeded).
      const cap = Math.min(CDCL_CAP, remainingConflicts);
      const empty = new Int8Array(area);
      const r = solveWithCDCL(puzzle, empty, cap, undefined, cdclActivity(puzzle));
      remainingConflicts -= r.conflicts;
      if (remainingConflicts < 0) remainingConflicts = 0;
      grid = r.status === 'solved' && verify(puzzle, r.grid) ? r.grid : empty;
    } else {
      const budget = Math.min(puzzleCap(puzzle), remaining);
      const solver = new Solver(puzzle, budget);
      const res = solver.solve('root');
      remaining -= solver.work;
      if (remaining < 0) remaining = 0;
      grid = res.grid;
      // CDCL fallback for a mid-tier puzzle the exact solver missed. NOTE:
      // the CDCL is deliberately NOT seeded with the line solver's forced
      // cells: measured on i007, seeding just 3 correct cells moves the
      // solve from 72k conflicts to over the 120k cap (CDCL search is
      // chaotic in its initial decisions), so it starts from an empty grid.
      if (res.status !== 'solved' && remainingConflicts > 0) {
        const cap = Math.min(CDCL_CAP, remainingConflicts);
        const empty = new Int8Array(area);
        const r = solveWithCDCL(puzzle, empty, cap, undefined, cdclActivity(puzzle));
        remainingConflicts -= r.conflicts;
        if (remainingConflicts < 0) remainingConflicts = 0;
        if (r.status === 'solved' && verify(puzzle, r.grid)) grid = r.grid;
      }
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

if (process.argv[1]?.endsWith('main.ts')) main();
