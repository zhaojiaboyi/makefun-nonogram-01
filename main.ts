// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
// Method: exact line solving by dynamic programming (forward/backward
// feasibility over block placements), worklist propagation to a fixed
// point, then depth-first search over the most constrained unknown cell
// with trail-based undo. Deterministic: the search is cut off by a work
// budget (counted line-solve operations), never by the clock, so two runs
// on the same input produce byte-identical output.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then row clues,
//         then column clues; "0" for an empty line)
// Output: /output/<id>/solution.txt (one line a row, '#' filled, '.' empty)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget for the whole set, in counted operations (one unit per
// DP cell of a line solve). Calibrated so the full set finishes well
// inside the 60 s wall on a single CPU. workFloor is the per-puzzle
// cut-off: a puzzle may not spend past it, so one hard puzzle cannot
// starve the rest.
let workLeft = 1_600_000_000;
let workFloor = 0;

class BudgetOut extends Error {}

// Solve one line exactly: given the current cell states and the block
// lengths, return the states forced in every valid completion, or null
// when no completion exists.
function solveLine(line, blocks) {
  const n = line.length;
  const k = blocks.length;
  workLeft -= (n + 1) * (k + 1) * 4;
  if (workLeft < workFloor) throw new BudgetOut();

  const canFill = (i) => line[i] !== EMPTY;
  const canEmpty = (i) => line[i] !== FILLED;
  // badFill[i+1] counts cells among [0, i] that cannot be filled.
  const badFill = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) badFill[i + 1] = badFill[i] + (canFill(i) ? 0 : 1);
  const rangeFillable = (a, b) => badFill[b] - badFill[a] === 0;

  // fwd[i][j]: the first i cells can hold the first j blocks.
  const fwd = new Array(n + 1);
  for (let i = 0; i <= n; i++) fwd[i] = new Uint8Array(k + 1);
  fwd[0][0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let ok = 0;
      if (canEmpty(i - 1) && fwd[i - 1][j]) ok = 1;
      if (!ok && j > 0) {
        const len = blocks[j - 1];
        const start = i - len;
        if (start >= 0 && rangeFillable(start, i)) {
          if (start === 0) ok = j === 1 ? 1 : 0;
          else if (canEmpty(start - 1) && fwd[start - 1][j - 1]) ok = 1;
        }
      }
      fwd[i][j] = ok;
    }
  }
  if (!fwd[n][k]) return null;

  // bwd[i][j]: cells i..n-1 can hold blocks j..k-1.
  const bwd = new Array(n + 1);
  for (let i = 0; i <= n; i++) bwd[i] = new Uint8Array(k + 1);
  bwd[n][k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let ok = 0;
      if (canEmpty(i) && bwd[i + 1][j]) ok = 1;
      if (!ok && j < k) {
        const len = blocks[j];
        const end = i + len;
        if (end <= n && rangeFillable(i, end)) {
          if (end === n) ok = j === k - 1 ? 1 : 0;
          else if (canEmpty(end) && bwd[end + 1][j + 1]) ok = 1;
        }
      }
      bwd[i][j] = ok;
    }
  }

  const out = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    let fillable = false;
    let emptiable = false;
    if (canEmpty(i)) {
      for (let j = 0; j <= k; j++) {
        if (fwd[i][j] && bwd[i + 1][j]) { emptiable = true; break; }
      }
    }
    if (canFill(i)) {
      for (let j = 0; j < k && !fillable; j++) {
        const len = blocks[j];
        const lo = Math.max(0, i - len + 1);
        const hi = Math.min(i, n - len);
        for (let s = lo; s <= hi; s++) {
          if (!rangeFillable(s, s + len)) continue;
          const leftOk = s === 0 ? j === 0 : canEmpty(s - 1) && fwd[s - 1][j];
          if (!leftOk) continue;
          const e = s + len;
          const rightOk = e === n ? j === k - 1 : canEmpty(e) && bwd[e + 1][j + 1];
          if (rightOk) { fillable = true; break; }
        }
      }
    }
    if (!fillable && !emptiable) return null;
    out[i] = fillable && emptiable ? UNKNOWN : fillable ? FILLED : EMPTY;
  }
  return out;
}

// Fill probability of each cell of a line over all its valid completions
// (counting DP with the same transitions as solveLine). Used only to
// order search branches; returns null on contradiction.
function lineBias(line, blocks) {
  const n = line.length;
  const k = blocks.length;
  workLeft -= (n + 1) * (k + 1) * 4;
  if (workLeft < workFloor) throw new BudgetOut();
  const canFill = (i) => line[i] !== EMPTY;
  const canEmpty = (i) => line[i] !== FILLED;
  const badFill = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) badFill[i + 1] = badFill[i] + (canFill(i) ? 0 : 1);
  const rangeFillable = (a, b) => badFill[b] - badFill[a] === 0;

  const fwd = new Array(n + 1);
  for (let i = 0; i <= n; i++) fwd[i] = new Float64Array(k + 1);
  fwd[0][0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let ways = 0;
      if (canEmpty(i - 1)) ways += fwd[i - 1][j];
      if (j > 0) {
        const len = blocks[j - 1];
        const start = i - len;
        if (start >= 0 && rangeFillable(start, i)) {
          if (start === 0) ways += j === 1 ? 1 : 0;
          else if (canEmpty(start - 1)) ways += fwd[start - 1][j - 1];
        }
      }
      fwd[i][j] = ways;
    }
  }
  const total = fwd[n][k];
  if (!(total > 0)) return null;

  const bwd = new Array(n + 1);
  for (let i = 0; i <= n; i++) bwd[i] = new Float64Array(k + 1);
  bwd[n][k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let ways = 0;
      if (canEmpty(i)) ways += bwd[i + 1][j];
      if (j < k) {
        const len = blocks[j];
        const end = i + len;
        if (end <= n && rangeFillable(i, end)) {
          if (end === n) ways += j === k - 1 ? 1 : 0;
          else if (canEmpty(end)) ways += bwd[end + 1][j + 1];
        }
      }
      bwd[i][j] = ways;
    }
  }

  const p = new Float64Array(n);
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      if (!rangeFillable(s, s + len)) continue;
      const leftWays = s === 0 ? (j === 0 ? 1 : 0) : canEmpty(s - 1) ? fwd[s - 1][j] : 0;
      if (!leftWays) continue;
      const e = s + len;
      const rightWays = e === n ? (j === k - 1 ? 1 : 0) : canEmpty(e) ? bwd[e + 1][j + 1] : 0;
      if (!rightWays) continue;
      const ways = leftWays * rightWays;
      for (let i = s; i < e; i++) p[i] += ways;
    }
  }
  for (let i = 0; i < n; i++) p[i] /= total;
  return p;
}

class Puzzle {
  constructor(width, height, rowClues, colClues) {
    this.w = width;
    this.h = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(width * height);
    this.trail = []; // [cellIndex, previousState] pairs, for undo
    this.unknowns = width * height;
    this.totalFilled = rowClues.reduce((a, c) => a + c.reduce((x, y) => x + y, 0), 0);
  }

  setCell(idx, val) {
    if (this.grid[idx] === val) return true;
    if (this.grid[idx] !== UNKNOWN) return false;
    this.trail.push(idx);
    this.grid[idx] = val;
    this.unknowns--;
    return true;
  }

  undoTo(mark) {
    while (this.trail.length > mark) { this.grid[this.trail.pop()] = UNKNOWN; this.unknowns++; }
  }

  // Propagate line solving to a fixed point. seedRow/seedCol name the
  // one line pair a guess just changed (only those start dirty); with
  // no seeds every line starts dirty. Returns false on contradiction.
  propagate(seedRow = -1, seedCol = -1) {
    const { w, h, grid } = this;
    const rowDirty = new Uint8Array(h);
    const colDirty = new Uint8Array(w);
    if (seedRow < 0 && seedCol < 0) { rowDirty.fill(1); colDirty.fill(1); }
    else { if (seedRow >= 0) rowDirty[seedRow] = 1; if (seedCol >= 0) colDirty[seedCol] = 1; }
    const line = new Int8Array(Math.max(w, h));
    let progress = true;
    while (progress) {
      progress = false;
      for (let r = 0; r < h; r++) {
        if (!rowDirty[r]) continue;
        rowDirty[r] = 0;
        for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
        const solved = solveLine(line.subarray(0, w), this.rowClues[r]);
        if (solved === null) return false;
        for (let c = 0; c < w; c++) {
          if (solved[c] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
            this.setCell(r * w + c, solved[c]);
            colDirty[c] = 1;
            progress = true;
          }
        }
      }
      for (let c = 0; c < w; c++) {
        if (!colDirty[c]) continue;
        colDirty[c] = 0;
        for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
        const solved = solveLine(line.subarray(0, h), this.colClues[c]);
        if (solved === null) return false;
        for (let r = 0; r < h; r++) {
          if (solved[r] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
            this.setCell(r * w + c, solved[r]);
            rowDirty[r] = 1;
            progress = true;
          }
        }
      }
    }
    return true;
  }

  unknownCount() {
    return this.unknowns;
  }

  // Choose the branch cell: among the most constrained unknown cells
  // (fewest unknowns in row + column), the one whose line-placement
  // counts are most lopsided, with the majority value tried first.
  pickBranch() {
    const { w, h, grid } = this;
    const rowUnknown = new Int32Array(h);
    const colUnknown = new Int32Array(w);
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] === UNKNOWN) { rowUnknown[r]++; colUnknown[c]++; }
      }
    }
    // Keep only the 24 most constrained candidates (single pass, no
    // full sort of thousands of cells at every search node).
    const candidates = [];
    for (let r = 0; r < h; r++) {
      if (rowUnknown[r] === 0) continue;
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] !== UNKNOWN) continue;
        const score = rowUnknown[r] + colUnknown[c];
        if (candidates.length < 24 || score < candidates[candidates.length - 1][0]) {
          candidates.push([score, r * w + c]);
          candidates.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
          if (candidates.length > 24) candidates.pop();
        }
      }
    }
    if (candidates.length === 0) return null;
    const line = new Int8Array(Math.max(w, h));
    const rowBiasCache = new Map();
    const colBiasCache = new Map();
    let bestCell = candidates[0][1];
    let bestP = 0.5;
    let bestSkew = -1;
    for (const [, idx] of candidates) {
      const r = (idx / w) | 0;
      const c = idx % w;
      if (!rowBiasCache.has(r)) {
        for (let cc = 0; cc < w; cc++) line[cc] = grid[r * w + cc];
        rowBiasCache.set(r, lineBias(line.subarray(0, w), this.rowClues[r]));
      }
      if (!colBiasCache.has(c)) {
        for (let rr = 0; rr < h; rr++) line[rr] = grid[rr * w + c];
        colBiasCache.set(c, lineBias(line.subarray(0, h), this.colClues[c]));
      }
      const rp = rowBiasCache.get(r);
      const cp = colBiasCache.get(c);
      if (!rp || !cp) continue;
      const p = (rp[c] + cp[r]) / 2;
      const skew = Math.abs(p - 0.5);
      if (skew > bestSkew) { bestSkew = skew; bestCell = idx; bestP = p; }
    }
    return { cell: bestCell, first: bestP >= 0.5 ? FILLED : EMPTY };
  }

  // Test one unknown cell with both values (propagation only). Returns
  // the forced value when one side contradicts, else 0. Leaves the grid
  // unchanged.
  probeCell(idx) {
    const r = (idx / this.w) | 0;
    const c = idx % this.w;
    for (const val of [FILLED, EMPTY]) {
      const mark = this.trail.length;
      this.setCell(idx, val);
      const ok = this.propagate(r, c);
      this.undoTo(mark);
      if (!ok) return val === FILLED ? EMPTY : FILLED;
    }
    return 0;
  }

  // Probing: test unknown cells (most constrained first) with both
  // values; when one value contradicts, the other is forced. Passes
  // repeat while cells keep being forced, but a cell is retested only
  // when its row or column changed since its last test (tracked by
  // per-line version counters bumped from the trail). Stops when `cap`
  // work units are spent. Returns false when contradictory.
  probe(cap) {
    const { w, h, grid } = this;
    const stopAt = workLeft - cap;
    const rowVer = new Int32Array(h);
    const colVer = new Int32Array(w);
    const seenRowVer = new Int32Array(grid.length).fill(-1);
    const seenColVer = new Int32Array(grid.length).fill(-1);
    const bumpFromTrail = (mark) => {
      for (let i = mark; i < this.trail.length; i++) {
        const idx = this.trail[i];
        rowVer[(idx / w) | 0]++;
        colVer[idx % w]++;
      }
    };
    let forcedAny = true;
    while (forcedAny && workLeft > stopAt) {
      forcedAny = false;
      const rowUnknown = new Int32Array(h);
      const colUnknown = new Int32Array(w);
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          if (grid[r * w + c] === UNKNOWN) { rowUnknown[r]++; colUnknown[c]++; }
        }
      }
      const candidates = [];
      for (let idx = 0; idx < grid.length; idx++) {
        if (grid[idx] !== UNKNOWN) continue;
        const r = (idx / w) | 0;
        const c = idx % w;
        if (seenRowVer[idx] === rowVer[r] && seenColVer[idx] === colVer[c]) continue;
        candidates.push([rowUnknown[r] + colUnknown[c], idx]);
      }
      candidates.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      let tested = 0;
      let forcedThisPass = 0;
      for (const [, idx] of candidates) {
        if (workLeft <= stopAt) break;
        // Low-yield stop: on a very loose puzzle most tests force
        // nothing; do not spend the whole cap proving it.
        if (tested >= 800 && forcedThisPass === 0) break;
        if (grid[idx] !== UNKNOWN) continue;
        tested++;
        const r = (idx / w) | 0;
        const c = idx % w;
        seenRowVer[idx] = rowVer[r];
        seenColVer[idx] = colVer[c];
        const forced = this.probeCell(idx);
        if (forced) {
          forcedThisPass++;
          const mark = this.trail.length;
          this.setCell(idx, forced);
          if (!this.propagate(r, c)) return false;
          bumpFromTrail(mark);
          forcedAny = true;
        }
      }
    }
    return true;
  }

  // Probe only the unknown cells of one row and one column (the lines a
  // fresh guess just touched). Returns false when contradictory.
  probeLines(r, c, cap) {
    const { w, h, grid } = this;
    const stopAt = workLeft - cap;
    const cells = [];
    for (let cc = 0; cc < w; cc++) if (grid[r * w + cc] === UNKNOWN) cells.push(r * w + cc);
    for (let rr = 0; rr < h; rr++) if (grid[rr * w + c] === UNKNOWN) cells.push(rr * w + c);
    for (const idx of cells) {
      if (workLeft <= stopAt) break;
      if (grid[idx] !== UNKNOWN) continue;
      const forced = this.probeCell(idx);
      if (forced) {
        this.setCell(idx, forced);
        if (!this.propagate((idx / w) | 0, idx % w)) return false;
      }
    }
    return true;
  }

  search(depth = 0) {
    // Depth 0 starts from an untouched grid; deeper calls arrive with
    // the state already propagated by the branch that led here.
    if (depth === 0 && !this.propagate()) return false;
    // Probe at the top level and whenever few cells remain: probing is
    // dear, but on these dense random puzzles it settles most of what
    // plain propagation leaves open. The cap keeps it from eating the
    // budget the search below needs.
    const unknownsNow = this.unknownCount();
    if (depth === 0) {
      if (!this.probe(Math.floor((workLeft - workFloor) / 4))) return false;
    } else if (unknownsNow <= 250) {
      if (!this.probe(Math.floor((workLeft - workFloor) / 8))) return false;
    }
    if (this.unknownCount() === 0) return true;
    const branch = this.pickBranch();
    if (branch === null) return true;
    const { cell, first } = branch;
    const order = first === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    const r = (cell / this.w) | 0;
    const c = cell % this.w;
    for (const val of order) {
      const mark = this.trail.length;
      this.setCell(cell, val);
      // After the guess, probe its own row and column: a wrong guess on
      // a loose puzzle often shows up there long before plain search
      // would stumble on the contradiction. Skipped while the puzzle is
      // still very loose, where probing has almost no yield.
      const localCap = Math.floor((workLeft - workFloor) / 64) + 200_000;
      if (this.propagate(r, c) && this.probeLines(r, c, localCap) && this.search(depth + 1)) return true;
      this.undoTo(mark);
    }
    return false;
  }

  solve() {
    try {
      this.search();
    } catch (e) {
      if (!(e instanceof BudgetOut)) throw e;
      // Out of budget: fall through and print the grid as it stands;
      // the answer stays in the stated format even when unsolved.
    }
    // Any cell still unknown (unsolved puzzle) becomes empty: the grid
    // stays format-valid even when it earns no points.
    const rows = [];
    for (let r = 0; r < this.h; r++) {
      let s = '';
      for (let c = 0; c < this.w; c++) s += this.grid[r * this.w + c] === FILLED ? '#' : '.';
      rows.push(s);
    }
    return rows.join('\n') + '\n';
  }
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => {
    const parts = s.trim().split(/\s+/).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues = [];
  for (let r = 0; r < height; r++) rowClues.push(parseClue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < width; c++) colClues.push(parseClue(lines[1 + height + c]));
  return new Puzzle(width, height, rowClues, colClues);
}

const ids = readdirSync(IN_DIR).sort();
// Small puzzles first: bank the cheap solves before the big ones spend
// the shared work budget. Output is per-instance, so order is invisible.
const puzzles = ids.map((id) => {
  const p = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
  return { id, puzzle: p, area: p.w * p.h };
});
puzzles.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
for (let i = 0; i < puzzles.length; i++) {
  // This puzzle's share of the remaining budget, weighted by area^1.5;
  // unspent share rolls over to the puzzles after it.
  let restWeight = 0;
  for (let j = i; j < puzzles.length; j++) restWeight += Math.pow(puzzles[j].area, 1.5);
  const share = Math.floor(workLeft * Math.pow(puzzles[i].area, 1.5) / restWeight);
  workFloor = workLeft - share;
  const answer = puzzles[i].puzzle.solve();
  mkdirSync(join(OUT_DIR, puzzles[i].id), { recursive: true });
  writeFileSync(join(OUT_DIR, puzzles[i].id, 'solution.txt'), answer);
}
