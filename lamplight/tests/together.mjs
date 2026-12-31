#!/usr/bin/env node
// together.mjs (Lamplight 0645): checks bench/together without a card: the mixes, the sums on made-up and on real past speeds,
// and a whole run against a stand-in server. node lamplight/tests/together.mjs   (a few seconds; Linux or macOS)
import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path'; import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process'; import { fileURLToPath } from 'node:url';
import { plan, effects, words } from '../bench/together/design.mjs'; import { next } from '../bench/together/hunt.mjs';
const HERE = path.dirname(fileURLToPath(import.meta.url)), RUN = path.join(HERE, '../bench/together/run.mjs');
let n = 0; const ok = (what, f) => { f(); n++; console.log('PASS ' + what); };
const F = (id, touches = [], w = 'same') => ({ id, touches, words: w });

ok('mixes: every change on in half the rows, watched pairs kept apart', () => {
  for (const [k, t] of [[1, 0], [2, 2], [3, 0], [3, 3], [4, 2], [4, 4], [5, 2], [6, 3], [8, 0]]) {
    const f = [...'abcdefgh'].slice(0, k).map((x, i) => F(x, i < t ? ['card'] : [])), p = plan(f);
    assert.ok(p.rows.length >= 8 && p.rows.length <= 16);
    assert.ok(p.rows.some(r => Object.values(r.levels).every(v => !v)), 'a row with nothing on');
    const col = ids => p.rows.map(r => ids.reduce((s, id) => s * (r.levels[id] ? 1 : -1), 1)), dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
    const all = [...f.map(x => [x.id]), ...p.pairs.map(q => q.split('*'))].map(col);
    all.forEach((a, i) => { assert.equal(a.reduce((s, x) => s + x, 0), 0); all.forEach((b, j) => i < j && assert.equal(dot(a, b), 0)); });
    assert.ok(p.rows.length - 1 - k - p.pairs.length >= 2, 'rows to spare for the error bars');
    if (k > 1 && !(k === 3 && t === 3)) assert.ok(p.rows.length < p.oneAtATime);
  }
});
ok('mixes: two changes that set the same key, or say they exclude each other, are refused', () => {
  assert.throws(() => plan([{ ...F('a'), on: { env: { K: 1 } } }, { ...F('b'), on: { env: { K: 2 } } }]), /both set K/);
  assert.throws(() => plan([{ ...F('a'), not_with: ['b'] }, F('b')]), /separate jobs/);
});

let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() || 1e-9)) * Math.cos(2 * Math.PI * rnd());
ok('sums: 400 made-up jobs, 4 changes in 8 rows, 1% noise and drift', () => {
  const f = [F('a', ['card']), F('b', ['card']), F('c'), F('d')], p = plan(f); let err = 0, clear = 0, cover = 0, fake = 0, inter = 0, pairIn = 0;
  for (let t = 0; t < 400; t++) {
    const rows = p.rows.map((r, i) => ({ tag: 'r' + i, levels: r.levels, speed: 60 * Math.exp(0.05 * r.levels.a + 0.03 * r.levels.a * r.levels.b + 0.02 * r.levels.c + 0.01 * (i / 8) + 0.01 * gauss()) }));
    const e = effects(rows, f, p.pairs), a = e.changes.a.within.b;
    err += Math.abs(e.changes.c.pct - 2.02); clear += e.changes.a.clear; cover += e.changes.c.low < 2.02 && e.changes.c.high > 2.02; fake += e.changes.d.clear; inter += a.on.pct - a.off.pct; const q = e.pairs['a*b']; pairIn += q.low < 3.05 && q.high > 3.05;
  }
  assert.ok(err / 400 < 1); assert.ok(clear > 360, `found the 5% change ${clear}/400`); assert.ok(cover > 370, `bars hold ${cover}/400`); assert.ok(fake < 32, `false finds ${fake}/400`);
  assert.ok(Math.abs(inter / 400 - 3.2) < 1, `pair ${inter / 400}`); assert.ok(pairIn > 360, `the pair's bars hold ${pairIn}/400`);
});
// real speeds, tok/s, RTX 5070 Ti, Dec 26 (npc fill1, Qwen 4 35B, writing after a 48K read, second reply): async copies, MTP, a bigger card margin
const past = { p1: [0, 0, 0, 91.8], a1: [1, 0, 0, 89.8], a2: [1, 0, 0, 89.5], p2: [0, 0, 0, 91.4], q1: [0, 0, 1, 87.2], d1: [1, 0, 1, 85.7], d2: [1, 0, 1, 86.0], q2: [0, 0, 1, 87.0], m1: [0, 1, 0, 108.3], b1: [1, 1, 0, 157.1], b2: [1, 1, 0, 158.1], m2: [0, 1, 0, 154.3] };
const pf = [F('async', ['ram']), F('mtp', ['ram', 'card']), F('margin', ['card'])], pr = o => Object.entries(o).map(([tag, [a, m, g, speed]]) => ({ tag, levels: { async: a, mtp: m, margin: g }, speed }));
ok('sums: a past job shows a change that helps with MTP and hurts without it', () => {
  const raw = effects(pr(past), pf, ['async*mtp']); assert.ok(['m1', 'm2'].includes(raw.odd?.tag), 'the cold row is noticed');
  const { m1, ...rest } = past, w = effects(pr(rest), pf, ['async*mtp']).changes.async.within.mtp;
  assert.ok(w.off.clear && w.off.pct < -1); assert.ok(w.on.clear && w.on.pct > 1);
});
ok('words: blame follows the change, and a setup that does not repeat is told apart', () => {
  const f = [F('a'), F('b'), F('c', [], 'may')], p = plan(f), r = g => p.rows.map(x => ({ levels: x.levels, words: g(x.levels) }));
  assert.equal(words(r(l => 'w' + l.c), f).ok, true);
  assert.deepEqual(words(r(l => 'w' + l.c + l.b), f).blame, ['b']);
  assert.equal(words(p.rows.map((x, i) => ({ levels: x.levels, words: 'w' + x.levels.c + i % 2, setup: 'kept=' + i % 2 })), f).ok, true);
  const twice = [...r(l => 'w' + l.c), ...r(l => 'w' + l.c).map((x, i) => i ? x : { ...x, words: 'other' })];
  assert.equal(words(twice, f).repeat, true);
});

// a spoiled mix: crash(on) says whether a setting fails, clue what its log says; returns the runs it took and the causes
function hunt(ch, crash, clue = () => '') {
  const h = []; let warm = false;
  for (let i = 0; i < 80; i++) {
    const t = next(ch, h); if (t.done || t.stop) return { h, t };
    const on = t.planned && !warm ? t.active : t.run, ok_ = !crash(on, h.length); h.push({ on, ok: ok_, counts: warm, clue: ok_ ? '' : clue(on), planned: t.planned }); if (ok_ && t.active.every(x => on.includes(x))) warm = true;
  }
  throw new Error('no end');
}
const six = [...'abcdef'].map(x => ({ ...F(x), on: { env: { ['LLAMA_KEY_' + x.toUpperCase()]: 1 } } })), ids = r => r.t.causes.map(c => [...c.ids].sort().join(''));
ok('spoiled: a clear suspect is tried first, on its own', () => {
  const r = hunt(six, on => on.includes('d'), () => 'GGML_ASSERT in LLAMA_KEY_D'), probes = r.h.filter(x => !x.planned);
  assert.deepEqual(ids(r), ['d']); assert.deepEqual(probes.map(p => p.on.join('')), ['abcdef', '', 'd']); assert.ok(!r.t.active.includes('d')); assert.equal(r.t.plan.rows.length, 16);
});
ok('spoiled: every single cause and every pair is found, the rest goes on', () => {
  let most = 0;
  for (const x of 'abcdef') { const r = hunt(six, on => on.includes(x)); assert.deepEqual(ids(r), [x]); most = Math.max(most, r.h.filter(p => !p.planned).length); }
  assert.ok(most <= 6, `no clue: ${most} extra runs`);
  for (const x of 'abcdef') for (const y of 'abcdef') if (x < y) { const r = hunt(six, on => on.includes(x) && on.includes(y)); assert.deepEqual(ids(r), [x + y]); assert.equal(r.t.active.length, 5); }
  assert.deepEqual(ids(hunt(six, on => on.includes('a') || (on.includes('c') && on.includes('e')))).sort(), ['a', 'ce']);
});
ok('spoiled: a one-off failure is run again and blames nobody; a broken engine stops the job; clean rows are never run again', () => {
  const once = hunt(six, (on, i) => i === 5); assert.equal(once.t.causes.length, 0); assert.equal(once.t.shaky.length, 1);
  assert.match(hunt(six, () => true).t.stop, /nothing on/);
  const late = hunt(six, on => on.length === 3 && on.includes('b') && on.includes('f')), n_ = {}; for (const x of late.h.filter(x => x.ok && x.counts)) n_[x.on.join('')] = (n_[x.on.join('')] || 0) + 1;
  assert.ok(Object.values(n_).every(v => v === 1), JSON.stringify(n_));
});

if (process.platform !== 'win32') ok('a whole run: summary, odd row run again, a crash hunted down, riders, carrying on, no server left', () => {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'together-')), srv = path.join(d, 'server'), port = 18000 + process.pid % 2000;
  fs.writeFileSync(srv, `#!${process.execPath}
const http = require('http'), fs = require('fs'), e = process.env, a = process.argv; fs.appendFileSync('${d}/starts.txt', process.pid + '\\n');
const n = fs.readFileSync('${d}/starts.txt', 'utf8').split('\\n').length - 1;
let v = 50 * (e.LLAMA_A === '1' ? 1.10 : 1) * (a.includes('--b') ? 0.95 : 1) * (1 + 0.002 * ((n * 7) % 5 - 2)); if (n === 5) v *= 0.7;
if (a.includes('--b')) console.error('kept 6500 MiB');
if (e.LLAMA_C) { console.error('LLAMA_C: boom'); process.exit(3); }
http.createServer((q, r) => { let b = ''; q.on('data', x => b += x); q.on('end', () => { const j = b ? JSON.parse(b) : {};
  const o = q.url === '/health' ? {} : q.url === '/apply-template' ? { prompt: j.messages[0].content } : q.url === '/completion' ? { content: 'words ' + ((a.includes('--b') && !e.LLAMA_PLAIN) || e.LLAMA_KEPT === '6500' ? 'b' : '') + j.prompt.length, timings: { prompt_n: 40, prompt_per_second: 100, predicted_n: 512, predicted_per_second: v } }
    : { choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }], timings: {} };
  if (a.includes('--fail-summary') && q.url === '/completion' && j.prompt.startsWith('Summarize')) { r.statusCode = 400; return r.end('{}'); }
  r.setHeader('content-type', 'application/json'); r.end(JSON.stringify(o)); }); }).listen(+a[a.indexOf('--port') + 1], '127.0.0.1');
`); fs.chmodSync(srv, 0o755); fs.writeFileSync(path.join(d, 'm.gguf'), 'x'); fs.writeFileSync(path.join(d, 'q.jsonl'), '{"id":"1","messages":[{"role":"user","content":"hey"}]}\n{"id":"2","messages":[{"role":"user","content":"ho"}]}\n');
  const spec = path.join(d, 'spec.json');
  fs.writeFileSync(spec, JSON.stringify({ name: 'check', port, tasks: ['code', 'summary'], brains: { t: { path: path.join(d, 'm.gguf'), bytes: 1 } }, backends: ['cuda'], ram_stop_mib: 1,
    changes: [{ id: 'a', touches: ['card'], words: 'same', on: { env: { LLAMA_A: 1 } } }, { id: 'b', touches: ['ram'], words: 'same', on: { args: ['--b'] } }], riders: [{ id: 'other-q', project: 'Models', brain: 't', backend: 'cuda', prompts: 'q.jsonl' }] }));
  const go = (f = spec, o = 'out') => spawnSync(process.execPath, [RUN, 'run', f, path.join(d, o), `cuda=${srv}`], { encoding: 'utf8', env: { ...process.env, LLAMA_A: '9' } });
  const r = go(), sum = fs.readFileSync(path.join(d, 'out/summary.md'), 'utf8'); assert.equal(r.status, 0, r.stdout + r.stderr);
  assert.match(sum, /code, writes \| [\d.]+ \| \+(9|10|11)\.\d% \([^)]*\) \| -(4|5|6)\.\d% \([^)]*\) \|/, sum); assert.match(sum, /2 run again/); assert.match(sum, /DIFFER, and it follows `b`/);
  assert.match(sum, /Models's other-q, 2 answered, 0 failed/); assert.equal(fs.readFileSync(path.join(d, 'out/riders/other-q.jsonl'), 'utf8').trim().split('\n').length, 2);
  const pids = fs.readFileSync(path.join(d, 'starts.txt'), 'utf8').trim().split('\n'); for (const p of pids) assert.throws(() => process.kill(+p, 0), 'a server was left running');
  fs.rmSync(path.join(d, 'out/cuda-t-03.json')); assert.equal(go(spec, 'out').status, 0); // stopped halfway: only the warm-up and the missing row
  assert.equal(fs.readFileSync(path.join(d, 'starts.txt'), 'utf8').trim().split('\n').length, pids.length + 2);
  const s3 = JSON.parse(fs.readFileSync(spec)), spec3 = path.join(d, 'spec3.json'); s3.changes.push({ id: 'c', touches: [], words: 'same', owner: 'Thread C', on: { env: { LLAMA_C: 1 } } }); fs.writeFileSync(spec3, JSON.stringify(s3));
  const bad = go(spec3, 'out3'), sum3 = fs.readFileSync(path.join(d, 'out3/summary.md'), 'utf8'); assert.equal(bad.status, 2, bad.stdout + bad.stderr);
  assert.match(sum3, /Taken out: `c`.*fails on its own.*For Thread C/); assert.match(sum3, /\| code, writes \|/); assert.match(fs.readFileSync(path.join(d, 'out3/fix/cuda-t-c.md'), 'utf8'), /LLAMA_C: boom/);
  // words differ and follow b: its tiebreaks run once, with a value taken from the log, and stay out of the mix
  const s4 = JSON.parse(fs.readFileSync(spec)), spec4 = path.join(d, 'spec4.json'); s4.show = [{ name: 'kept', find: 'kept (\\d+) MiB' }];
  s4.changes[1].tiebreaks = [{ what: 'replay', on: true, env: { LLAMA_PLAIN: 1 } }, { what: 'same split', on: false, env: { LLAMA_KEPT: '$1' }, from: 'kept (\\d+) MiB' }, { what: 'nothing to find', on: false, env: { LLAMA_X: '$1' }, from: 'no such (\\d+)' }]; fs.writeFileSync(spec4, JSON.stringify(s4));
  const tie = go(spec4, 'out4'), sum4 = fs.readFileSync(path.join(d, 'out4/summary.md'), 'utf8'); assert.equal(tie.status, 0, tie.stdout + tie.stderr);
  assert.match(sum4, /Tiebreak, replay \(LLAMA_PLAIN=1\): code matches (\d+) of \1 rows without `b` and 0 of/, sum4); assert.match(sum4, /same split \(LLAMA_KEPT=6500\): code matches 0 of \d+ rows without `b` and (\d+) of \1 with it/, sum4);
  assert.match(sum4, /nothing to find .*not run/); assert.match(sum4, /\| cuda-t-01 \(warm-up\) \| a\+b \| \d+ \| 6500 \|/, sum4); assert.ok(!/Tiebreak/.test(sum));
  // a change that is taken out after its first answer: that answer's words still count, and its tiebreak still runs
  const s5 = JSON.parse(fs.readFileSync(spec)), spec5 = path.join(d, 'spec5.json'); s5.changes[1].on.args.push('--fail-summary'); s5.changes[1].tiebreaks = [{ what: 'replay', on: true, env: { LLAMA_PLAIN: 1 } }]; fs.writeFileSync(spec5, JSON.stringify(s5));
  const r5 = go(spec5, 'out5'), sum5 = fs.readFileSync(path.join(d, 'out5/summary.md'), 'utf8'); assert.equal(r5.status, 2, r5.stdout + r5.stderr);
  assert.match(sum5, /Taken out: `b`/); assert.match(sum5, /code: DIFFER, and it follows `b`/, sum5); assert.match(sum5, /Tiebreak, replay .*code matches (\d+) of \1 rows without `b` and 0 of \d+ with it; then it FAILED/, sum5); assert.match(fs.readFileSync(path.join(d, 'out5/fix/cuda-t-b.md'), 'utf8'), /Before that: code wrote/);
  const starts = () => fs.readFileSync(path.join(d, 'starts.txt'), 'utf8').length, was = starts(); assert.equal(go(spec4, 'out4').status, 0); assert.equal(starts(), was, 'tiebreaks run once');
  // a job's own questions: a text of its own, and the same question again after it
  const s6 = JSON.parse(fs.readFileSync(spec)), spec6 = path.join(d, 'spec6.json'); fs.writeFileSync(path.join(d, 'big.txt'), 'x'.repeat(500)); s6.tasks = ['code', 'big', 'again']; s6.changes.pop(); s6.riders = [];
  s6.questions = { big: { ask: 'Read this.', text: 'big.txt', letters: 300 }, again: { ask: 'Once more.' } }; fs.writeFileSync(spec6, JSON.stringify(s6));
  const r6 = go(spec6, 'out6'); assert.equal(r6.status, 0, r6.stdout + r6.stderr); assert.equal(fs.readFileSync(path.join(d, 'out6/cuda-t-02-big.txt'), 'utf8'), 'words 312'); assert.match(fs.readFileSync(path.join(d, 'out6/summary.md'), 'utf8'), /\| again, writes \|/);
  s6.questions.big.text = 'gone.txt'; fs.writeFileSync(spec6, JSON.stringify(s6)); assert.match(go(spec6, 'out7').stderr, /no file gone.txt/);
  fs.rmSync(d, { recursive: true });
});
console.log(`ALL PASS (${n})`);
