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
  for (const { id, puzzle } of puzzles) {
    const budget = Math.min(puzzleCap(puzzle), remaining);
    const solver = new Solver(puzzle, budget);
    const { grid, status } = solver.solve('root');
    remaining -= solver.work;
    if (remaining < 0) remaining = 0;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
    void status;
  }
}

if (process.argv[1]?.endsWith('main.ts')) main();
