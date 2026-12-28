// hunt.mjs (Lamplight 0645): what to run next, worked out from the rows saved so far. No files, no processes.
// When a row is spoiled (crash, no load, out of RAM) the group is split: the likeliest cause is tried first, the cause is taken out
// and sent for its fix, and the rest goes back into one mix. Rows that finished are kept.
// history: [{ on: [ids], ok, counts, clue }] in the order they ran. counts = usable for speeds (not a cold row or a warm-up).
import { plan } from './design.mjs';

const plans = new Map(); // the same changes always give the same mix
const mixOf = (c, o) => { const k = JSON.stringify([c, o]); if (!plans.has(k)) plans.set(k, plan(c, o)); return plans.get(k); };
const key = a => [...a].sort().join('+'), within = (a, b) => a.every(x => b.includes(x));

// how likely each change is behind a crash, from what the spoiled rows said
export function suspects(changes, group, history) {
  const bad = history.filter(h => !h.ok), text = bad.map(h => h.clue || '').join('\n'), memory = /out of memory|OutOfDeviceMemory|failed to allocate|MiB of RAM free|ErrorDeviceLost/i.test(text);
  return group.map(id => {
    const c = changes.find(x => x.id === id), own = [...Object.keys(c.on?.env || {}), ...Object.keys(c.off?.env || {}), ...(c.on?.args || []).filter(a => a.startsWith('--'))];
    let score = 0;
    if (own.some(k => text.includes(k))) score += 3;
    if (c.clue && new RegExp(c.clue, 'i').test(text)) score += 3;
    if (memory && (c.touches || []).some(t => t === 'card' || t === 'ram')) score += 1;
    score += bad.filter(h => h.on.includes(id)).length / Math.max(1, bad.length) - history.filter(h => h.ok && h.on.includes(id)).length / Math.max(1, history.length);
    return { id, score };
  }).sort((a, b) => b.score - a.score || changes.findIndex(x => x.id === b.id) - changes.findIndex(x => x.id === a.id));
}

// { run: [ids], why } | { done, plan } | { stop }; always with active, causes: [{ ids, out }], shaky: [sets that failed once and then passed]
export function next(changes, history, opts = {}) {
  const causes = [], shaky = [], clean = history.filter(h => h.ok).map(h => h.on), sets = new Map();
  for (const h of history) { const k = key(h.on), s = sets.get(k) || { on: h.on, fails: 0, passes: 0 }; h.ok ? s.passes++ : s.fails++; sets.set(k, s); }
  let active = changes.map(c => c.id); const info = () => ({ active, causes, shaky });
  // a first failure is tried once more: a game that opened or a full RAM is not the change's fault. Inside a hunt one failure is enough.
  const sure = [...sets.values()].filter(s => s.fails >= 2 && !s.passes).map(s => s.on);
  for (const s of sets.values()) if (s.passes && s.fails) shaky.push(s.on);
  for (const s of sets.values()) if (s.fails === 1 && !s.passes && !sure.some(b => within(s.on, b) || within(b, s.on))) return { run: s.on, why: 'failed once, tried again', ...info() };
  if (sure.some(s => !s.length)) return { stop: 'it fails with nothing on, so none of these changes is the cause', ...info() };

  const passes = t => clean.some(c => within(t, c)), fails = t => (sets.get(key(t))?.fails || 0) > 0;
  for (const start of sure) {
    if (causes.some(c => within(c.ids, start))) continue;
    if (!clean.some(c => !c.length)) return { run: [], why: 'does it run with nothing on?', ...info() };
    // go on from the smallest group known to fail that no cause explains yet
    let g = [...sets.values()].filter(s => s.fails && !s.passes && within(s.on, start) && !causes.some(c => within(c.ids, s.on))).map(s => s.on).sort((a, b) => a.length - b.length)[0] || start, found = null;
    const ask = (t, why) => ({ run: t, why, ...info() });
    while (!found) {
      if (g.length === 1) { found = g; break; }
      const alone = g.filter(x => !passes([x])), hit = alone.find(x => fails([x])); if (hit) { found = [hit]; break; }
      if (alone.length) {
        const s = suspects(changes, alone, history);
        const pick = s.length === 1 || s[0].score - s[1].score >= 1 ? [s[0].id] : s.slice(0, Math.ceil(s.length / 2)).map(x => x.id); // no clear suspect: half of them
        if (pick.length < g.length && fails(pick)) { g = pick; continue; }
        return ask(pick, pick.length === 1 ? `${pick[0]} alone, the likeliest cause` : `half of the group: ${pick.join(', ')}`);
      }
      // each one passes alone, so it takes two or more together: take them out one by one, least likely first
      let smaller = null;
      for (const { id } of suspects(changes, g, history).reverse()) {
        const t = g.filter(x => x !== id); if (passes(t)) continue;
        if (fails(t)) { smaller = t; break; }
        return ask(t, `each passes alone; without ${id}`);
      }
      if (smaller) g = smaller; else found = g;
    }
    const out = suspects(changes, found, history).map(s => s.id).find(id => active.includes(id));
    causes.push({ ids: found, out }); active = active.filter(x => x !== out);
  }
  if (!active.length) return { done: true, plan: null, ...info() };
  const P = mixOf(changes.filter(c => active.includes(c.id)), { ...opts, pairs: (opts.pairs || []).filter(p => p.every(id => active.includes(id))) });
  const have = {}; for (const h of history) if (h.ok && h.counts) have[key(h.on)] = (have[key(h.on)] || 0) + 1;
  for (const r of P.rows) { const on = active.filter(id => r.levels[id]), k = key(on); if (have[k] > 0) have[k]--; else return { run: on, plan: P, planned: true, why: '', ...info() }; }
  return { done: true, plan: P, ...info() };
}
