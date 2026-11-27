// A faster drop-in for makefun-diff 1.0.0.
//
// run(input) returns, for { old, new }, exactly the patch makefun-diff 1.0.0
// returns: the same line splitting (\n only), the same common prefix/suffix
// strip, the same Myers greedy search (furthest-into-old on each diagonal,
// deletion preferred on ties, no edge pruning, snake-following, first path to
// reach both ends), and the same patch format (makefun-diff/1 header, hunks
// with 3 context lines, runs at most 6 kept lines apart merged, trailing
// "%" for a line with no newline, identical texts as the header alone).
//
// Speed comes from doing the same search without the reference's per-step
// object allocation: the search keeps one Int32Array V row per edit count
// (the x reached on each diagonal after its snake), reused across calls,
// and rebuilds the run list by walking those rows back down. The patch is
// assembled as string chunks joined once. No dependencies, no I/O, no
// caching of answers across cases: only scratch buffers are reused.

/** No path on a diagonal: x never reaches this value. */
const NONE = 2147483647; // invalid-entry sentinel; no real x + 1 reaches it

/** Run kinds. */
const KEEP = 0;
const DEL = 1;
const INS = 2;

/** One V row per edit count, reused across calls (row d has 2d + 1 entries). */
const vRows = [];

/** The V row for edit count d, allocated once and reused. */
function vRow(d) {
  let row = vRows[d];
  if (row === undefined) {
    row = new Int32Array(2 * d + 1);
    vRows[d] = row;
  }
  return row;
}

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text, map) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const lines = new Array(parts.length);
  const ids = new Int32Array(parts.length);
  let n = 0;
  for (let i = 0; i < last; i++) {
    const part = parts[i];
    lines[n] = part + '\n';
    let id = map.get(part);
    if (id === undefined) { id = map.size; map.set(part, id); }
    ids[n++] = id;
  }
  if (parts[last] !== '') {
    const part = parts[last];
    lines[n] = part;
    let id = map.get(part);
    if (id === undefined) { id = map.size; map.set(part, id); }
    // A bare last line is a different line from the same text with '\n'.
    ids[n++] = id + 1073741824;
  }
  lines.length = n;
  return { lines, ids: ids.subarray(0, n) };
}

/**
 * The edit runs of a into b, [{ kind, count }] in order, by the header's
 * rule. a and b are the middle slices (their first lines differ, or one is
 * empty); the caller adds the common prefix/suffix keeps around them.
 */
function editRuns(a, b) {
  const n = a.length;
  const m = b.length;

  // d = 0: the snake from (-1, -1) on diagonal 0 (a, b are line-id arrays).
  let row = vRow(0);
  let x = -1;
  while (x + 1 < n && x + 1 < m && a[x + 1] === b[x + 1]) x++;
  row[0] = x;
  if (x + 1 >= n && x + 1 >= m) return x + 1 > 0 ? [{ kind: KEEP, count: x + 1 }] : [];

  const rows = [row];
  const max = n + m;
  let D = -1;
  let K = 0;
  for (let d = 1; d <= max; d++) {
    row = vRow(d);
    const vp = rows[d - 1];
    // ad's row-(d-1) index is vi; it is in range while vi <= 2d - 2.
    const lim = 2 * d - 2;
    let doneK = null;
    // `carry` is the previous iteration's ad, which is this iteration's rm
    // (both are vp[vi - 2]); this halves the row reads.
    let carry = NONE;
    for (let k = -d, vi = 0; k <= d; k += 2, vi += 2) {
      const rm = carry;
      const ad = vi <= lim ? vp[vi] : NONE;
      carry = ad;
      const delX = rm + 1 < n ? rm + 1 : -2;
      const insX = ad - k < m ? ad : -2;
      if (delX === -2 && insX === -2) {
        row[vi] = NONE;
        continue;
      }
      // Deletion when it reaches further into the old text, and on ties.
      let xx = delX >= insX ? delX : insX;
      // The snake: y = xx - k, so y + 1 < m is xx + 1 < m + k.
      const blim = m + k;
      let x1 = xx + 1;
      while (x1 < n && x1 < blim && a[x1] === b[x1 - k]) x1++;
      xx = x1 - 1;
      row[vi] = xx;
      if (xx + 1 >= n && xx + 1 - k >= m) {
        doneK = k;
        break;
      }
    }
    rows.push(row);
    if (doneK !== null) {
      D = d;
      K = doneK;
      break;
    }
  }
  if (D === -1) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Walk the rows back down, re-applying the forward pass's choice at each
  // step, and collect the runs in reverse.
  const rev = [];
  let d = D;
  let k = K;
  x = rows[D][K + D];
  while (d > 0) {
    const vp = rows[d - 1];
    const rmIdx = k + d - 2;
    const adIdx = k + d;
    const rm = rmIdx >= 0 && rmIdx <= 2 * d - 2 ? vp[rmIdx] : NONE;
    const ad = adIdx >= 0 && adIdx <= 2 * d - 2 ? vp[adIdx] : NONE;
    const delX = rm + 1 < n ? rm + 1 : -2;
    const insX = ad - k < m ? ad : -2;
    if (delX === -2 && insX === -2) throw new Error('makefun-diff: backtrack lost the path');
    let op;
    let xAfter;
    let prevK;
    if (delX >= insX) {
      op = DEL;
      xAfter = delX;
      prevK = k - 1;
    } else {
      op = INS;
      xAfter = insX;
      prevK = k + 1;
    }
    const keep = x - xAfter;
    if (keep > 0) rev.push([KEEP, keep]);
    rev.push([op, 1]);
    x = op === DEL ? rm : ad;
    k = prevK;
    d--;
  }
  const keep0 = rows[0][0] + 1;
  if (keep0 > 0) rev.push([KEEP, keep0]);

  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const pair = rev[i];
    const last = runs.length > 0 ? runs[runs.length - 1] : undefined;
    if (last !== undefined && last.kind === pair[0]) last.count += pair[1];
    else runs.push({ kind: pair[0], count: pair[1] });
  }
  return runs;
}

/** One patch line as chunks: the op, the line, and "%" on a line of its own when it had no newline. */
function pushLine(out, op, line) {
  if (line.charCodeAt(line.length - 1) === 10) {
    out.push(op, line);
  } else {
    out.push(op, line, '\n%\n');
  }
}

/** make.fun's own patch of input.old into input.new. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const map = new Map();
  const ta = tokenize(input.old, map);
  const tb = tokenize(input.new, map);
  const a = ta.lines;
  const b = tb.lines;
  const n = a.length;
  const m = b.length;

  // The common prefix, then the common suffix of what is left.
  const ai = ta.ids, bi = tb.ids;
  let prefix = 0;
  while (prefix < n && prefix < m && ai[prefix] === bi[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && ai[n - 1 - suffix] === bi[m - 1 - suffix]) suffix++;

  const midRuns = editRuns(ai.subarray(prefix, n - suffix), bi.subarray(prefix, m - suffix));
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  for (const r of midRuns) {
    const last = runs.length > 0 ? runs[runs.length - 1] : undefined;
    if (last !== undefined && last.kind === r.kind) last.count += r.count;
    else runs.push({ kind: r.kind, count: r.count });
  }
  if (suffix > 0) {
    const last = runs.length > 0 ? runs[runs.length - 1] : undefined;
    if (last !== undefined && last.kind === KEEP) last.count += suffix;
    else runs.push({ kind: KEEP, count: suffix });
  }

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes.length > 0 ? changes[changes.length - 1] : undefined;
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DEL) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * 3 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks.length > 0 ? hunks[hunks.length - 1] : undefined;
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) pushLine(out, '=', a[at]);
      for (let i = 0; i < c.dels; i++) pushLine(out, '-', a[c.o + i]);
      for (let i = 0; i < c.ins; i++) pushLine(out, '+', b[c.p + i]);
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) pushLine(out, '=', a[at]);
  }
  return out.join('');
}
