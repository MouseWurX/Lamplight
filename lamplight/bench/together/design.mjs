// design.mjs (Lamplight 0645, 0646): which on/off mix of several changes to run, and what each change did. No files, no processes: only the sums.
// A "factor" is one change: { id, touches: ["card","ram","drive",...], words: "same"|"may", not_with: [ids] }.
// Two changes that touch the same thing may interfere, so their pair is measured on its own ("pairs"). Other pairs are taken as
// not interfering; the sums look for signs that they do.

export const pairKey = (a, b) => [a, b].sort().join('*');

export function interferingPairs(factors, extra = []) {
  const out = new Set(extra.map(([a, b]) => pairKey(a, b)));
  for (let i = 0; i < factors.length; i++) for (let j = i + 1; j < factors.length; j++) {
    const t = new Set(factors[i].touches || []);
    if ((factors[j].touches || []).some(x => t.has(x))) out.add(pairKey(factors[i].id, factors[j].id));
  }
  return [...out];
}

export function checkFactors(factors) {
  const seen = new Set();
  if (!factors.length) throw new Error('no changes given');
  if (factors.length > 8) throw new Error('more than 8 changes: split them over two jobs');
  for (const f of factors) {
    if (!/^[a-z][a-z0-9]*$/.test(f.id || '')) throw new Error(`change id "${f.id}" must be small letters and digits`);
    if (seen.has(f.id)) throw new Error(`change "${f.id}" is there twice`);
    seen.add(f.id);
    if (!Array.isArray(f.touches)) throw new Error(`change "${f.id}" must say what it touches (touches: [] if nothing shared)`);
    if (f.words !== 'same' && f.words !== 'may') throw new Error(`change "${f.id}" must say words: "same" or "may"`);
  }
  // the same key set by two changes: one would undo the other
  for (let i = 0; i < factors.length; i++) for (let j = i + 1; j < factors.length; j++) {
    const a = factors[i], b = factors[j];
    if ((a.not_with || []).includes(b.id) || (b.not_with || []).includes(a.id)) throw new Error(`"${a.id}" and "${b.id}" can't be on together: put them in separate jobs`);
    const keys = f => new Set([...Object.keys(f.on?.env || {}), ...Object.keys(f.off?.env || {})]);
    const both = [...keys(a)].filter(k => keys(b).has(k));
    if (both.length) throw new Error(`"${a.id}" and "${b.id}" both set ${both.join(', ')}`);
  }
}

// Columns of a 2^p design are the numbers 1..2^p-1; the effect of two together is their XOR.
function assign(k, p, pairIdx) {
  const n = 1 << p, cols = [];
  const ok = () => {
    const mains = new Set(cols);
    const two = new Map();
    for (let i = 0; i < cols.length; i++) for (let j = i + 1; j < cols.length; j++) {
      const x = cols[i] ^ cols[j];
      if (mains.has(x)) return false;                       // a pair would hide behind a single change
      two.set(x, [...(two.get(x) || []), `${i},${j}`]);
    }
    for (const g of two.values()) if (g.filter(s => pairIdx.has(s)).length > 1) return false; // two watched pairs would look like one
    return true;
  };
  const go = () => {
    if (cols.length === k) return true;
    const from = cols.length < p ? [1 << cols.length] : [...Array(n - 1).keys()].map(x => x + 1).filter(x => !cols.includes(x)).sort((a, b) => bits(b) - bits(a));
    for (const c of from) { cols.push(c); if (ok() && go()) return true; cols.pop(); }
    return false;
  };
  return go() ? cols : null;
}
const bits = x => { let n = 0; while (x) { n += x & 1; x >>= 1; } return n; };

function rng(seed) { let s = seed >>> 0 || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
const corr = (a, b) => { const m = v => v.reduce((x, y) => x + y, 0) / v.length, ma = m(a), mb = m(b); let ab = 0, aa = 0, bb = 0; a.forEach((x, i) => { ab += (x - ma) * (b[i] - mb); aa += (x - ma) ** 2; bb += (b[i] - mb) ** 2; }); return aa && bb ? ab / Math.sqrt(aa * bb) : 0; };

// rows: [{ levels: { id: 0|1 } }], in the order to run them: no change always early, late, or right after the same neighbour
export function plan(factors, { minEach = 4, pairs = [], seed = 645 } = {}) {
  checkFactors(factors);
  const watch = interferingPairs(factors, pairs), k = factors.length;
  const idx = new Set(watch.map(w => w.split('*').map(id => factors.findIndex(f => f.id === id)).sort((a, b) => a - b).join(',')));
  let p = 1, cols = null;
  for (; p <= 4; p++) { if (p > k) break; cols = assign(k, p, idx); if (cols) break; }
  if (!cols) throw new Error('no mix keeps the watched pairs apart: split the job (at most 16 rows)');
  const base = [...Array(1 << p).keys()].map(r => cols.map(c => bits(r & c) & 1));
  let reps = Math.max(1, Math.ceil((2 * minEach) / base.length)); const all = [];
  // 0646: with fewer than 2 rows to spare over what is worked out, the error bars say nothing (3 changes, all 3 pairs watched, 8 rows)
  while (reps * base.length - 1 - k - idx.size < 2) reps++;
  for (let i = 0; i < reps; i++) all.push(...base);
  const rand = rng(seed); let best = null, bestScore = Infinity;
  const time = all.map((_, i) => i), bend = time.map(t => (t - (all.length - 1) / 2) ** 2);
  for (let t = 0; t < 3000; t++) {
    const o = [...all]; for (let i = o.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; }
    let s = 0;
    for (let f = 0; f < k; f++) {
      const v = o.map(r => r[f]);
      s += 2 * Math.abs(corr(v, time)) + Math.abs(corr(v, bend));
      for (let g = 0; g < k; g++) s += 0.5 * Math.abs(corr(v.slice(1), o.map(r => r[g]).slice(0, -1))) / k;
    }
    for (const w of idx) { const [a, b] = w.split(',').map(Number), v = o.map(r => (r[a] === r[b] ? 1 : 0)); s += 2 * Math.abs(corr(v, time)) + Math.abs(corr(v, bend)); }
    if (s < bestScore - 1e-12) { bestScore = s; best = o; }
  }
  const rows = best.map(r => ({ levels: Object.fromEntries(factors.map((f, i) => [f.id, r[i]])) }));
  const shares = {};
  for (const w of idx) { const [a, b] = w.split(',').map(Number); for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) if (`${i},${j}` !== w && (cols[i] ^ cols[j]) === (cols[a] ^ cols[b])) (shares[pairKey(factors[a].id, factors[b].id)] ||= []).push(pairKey(factors[i].id, factors[j].id)); }
  return { rows, pairs: watch, shares, oneAtATime: minEach * (k + 1), each: rows.length / 2 };
}

// ---- the sums ----
function solve(A, y) { // least squares; returns { b, inv } or null when two columns can't be told apart
  const k = A[0].length, M = [...Array(k)].map((_, i) => [...Array(2 * k)].map((_, j) => j < k ? A.reduce((s, r) => s + r[i] * r[j], 0) : +(j - k === i)));
  for (let c = 0; c < k; c++) {
    let p = c; for (let r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-9) return null;
    [M[c], M[p]] = [M[p], M[c]]; const d = M[c][c]; M[c] = M[c].map(x => x / d);
    for (let r = 0; r < k; r++) if (r !== c) { const f = M[r][c]; if (f) M[r] = M[r].map((x, j) => x - f * M[c][j]); }
  }
  const inv = M.map(r => r.slice(k)), g = [...Array(k)].map((_, i) => A.reduce((s, r, n) => s + r[i] * y[n], 0));
  return { b: inv.map(r => r.reduce((s, x, j) => s + x * g[j], 0)), inv };
}
const T95 = [0, 12.71, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.16, 2.145, 2.131, 2.12];
const t95 = df => T95[df] || (df > 30 ? 1.98 : 2.07);

function fit(rows, factors, pairs, y) {
  const names = ['', ...factors.map(f => f.id), ...pairs];
  const A = rows.map(r => names.map(n => n === '' ? 1 : n.split('*').reduce((s, id) => s * (r.levels[id] ? 1 : -1), 1)));
  const s = solve(A, y); if (!s) return null;
  const res = y.map((v, i) => v - A[i].reduce((q, x, j) => q + x * s.b[j], 0)), df = rows.length - names.length;
  const rss = res.reduce((q, x) => q + x * x, 0);
  return { names, A, b: s.b, inv: s.inv, res, df, rss, sd: df > 0 ? Math.sqrt(rss / df) : NaN };
}
const pct = x => (Math.exp(x) - 1) * 100;

// rows: [{ tag, levels, speed }] (speed > 0). Works on log(speed), so an effect is a percentage.
export function effects(rows, factors, pairs) {
  rows = rows.filter(r => r.speed > 0);
  const use = pairs.filter(p => new Set(rows.map(r => p.split('*').map(id => r.levels[id]).join(''))).size === 4);
  const m = fit(rows, factors, use, rows.map(r => Math.log(r.speed)));
  if (!m) return { error: 'these rows cannot tell the changes apart' };
  if (m.df < 1) return { error: 'too few rows for an error bar' };
  const t = t95(m.df), one = (combo) => { // combo: weights on the coefficients
    const v = m.b.reduce((s, x, i) => s + combo[i] * x, 0);
    let q = 0; combo.forEach((a, i) => combo.forEach((c, j) => { q += a * c * m.inv[i][j]; }));
    const h = t * m.sd * Math.sqrt(Math.max(q, 0)); return { pct: pct(v), low: pct(v - h), high: pct(v + h), clear: Math.abs(v) > h };
  };
  const unit = o => m.names.map(n => o[n] || 0), out = { changes: {}, pairs: {}, df: m.df, noise: pct(m.sd), rows: rows.length };
  for (const f of factors) {
    const e = one(unit({ [f.id]: 2 })); e.within = {};
    for (const p of use.filter(p => p.split('*').includes(f.id))) {
      const other = p.split('*').find(x => x !== f.id);
      e.within[other] = { off: one(unit({ [f.id]: 2, [p]: -2 })), on: one(unit({ [f.id]: 2, [p]: 2 })) };
    }
    out.changes[f.id] = e;
  }
  for (const p of use) out.pairs[p] = one(unit({ [p]: 4 })); // how much one change's gain moves when the other goes on
  // one odd row: leaving it out shrinks the rest far more than chance would
  if (m.df >= 3) {
    const cand = rows.map((r, i) => {
      const left = rows.filter((_, j) => j !== i), n = fit(left, factors, use, left.map(x => Math.log(x.speed)));
      if (!n || n.df < 2) return null;
      const want = n.names.reduce((s, _, j) => s + m.A[i][j] * n.b[j], 0);
      let lev = 0; m.A[i].forEach((a, x) => m.A[i].forEach((c, z) => { lev += a * c * n.inv[x][z]; }));
      const off = Math.log(r.speed) - want; return { tag: r.tag, off: pct(off), t: Math.abs(off) / (Math.max(n.sd, 0.004) * Math.sqrt(1 + lev)) };
    }).filter(Boolean).sort((a, b) => b.t - a.t)[0];
    if (cand && cand.t > 8 && Math.abs(cand.off) > 4) out.odd = cand;
  }
  // a pair nobody watched: one that explains most of what is left over
  if (m.df >= 3 && !out.odd) for (let i = 0; i < factors.length; i++) for (let j = i + 1; j < factors.length; j++) {
    const p = pairKey(factors[i].id, factors[j].id); if (use.includes(p)) continue;
    const n = fit(rows, factors, [...use, p], rows.map(r => Math.log(r.speed))); if (!n || n.df < 2) continue;
    const b = n.b[n.b.length - 1], tt = Math.abs(b) / (Math.max(n.sd, 0.004) * Math.sqrt(n.inv[n.b.length - 1][n.b.length - 1]));
    if (tt > 6 && Math.abs(pct(2 * b)) > 1.5) (out.unwatched ||= []).push({ pair: p, pct: pct(4 * b) });
  }
  return out;
}

// Words: rows with the same "may change words" switches must write the same words. rows: [{ levels, words, setup }]; setup = what the engine
// chose by itself that also changes words (how many layers sit on the card, say): rows are compared only within the same one
export function words(rows, factors) {
  const may = factors.filter(f => f.words === 'may').map(f => f.id), same = factors.filter(f => f.words === 'same').map(f => f.id);
  rows = rows.filter(r => r.words); const groups = {};
  for (const r of rows) (groups[[...may.map(id => `${id}=${r.levels[id]}`), r.setup].filter(Boolean).join(' ') || 'all'] ||= []).push(r);
  const bad = Object.entries(groups).filter(([, g]) => new Set(g.map(r => r.words)).size > 1);
  if (!bad.length) return { ok: true, checked: Object.values(groups).filter(g => g.length > 1).length };
  // a change is to blame only when every group splits cleanly along it
  const fits = id => bad.every(([, g]) => { const s = [0, 1].map(v => new Set(g.filter(r => r.levels[id] === v).map(r => r.words))); return s[0].size === 1 && s[1].size === 1; });
  const blame = same.filter(fits);
  const repeat = bad.some(([, g]) => { const by = {}; for (const r of g) (by[same.map(id => r.levels[id]).join('')] ||= new Set()).add(r.words); return Object.values(by).some(s => s.size > 1); });
  return { ok: false, blame, repeat, groups: bad.map(([k]) => k) };
}
