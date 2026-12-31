#!/usr/bin/env node
// run.mjs (Lamplight 0645, 0646): tests several changes in one set of runs, and lets another project's questions ride along.
//   node run.mjs plan <spec.json>                              the rows it would run, nothing started
//   node run.mjs run  <spec.json> <outDir> [cuda=<server>] [vk=<server>]
//   node run.mjs sums <spec.json> <outDir>                     the summary again from saved rows
// A row is one fresh server with some changes on and the rest off. Rows already saved are not run again, so a stopped job
// carries on. Stops only the servers it started; downloads and deletes nothing. Exit 0 ok, 1 could not run, 2 a row failed.
// README.md beside this file has the spec.
import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os'; import http from 'node:http'; import crypto from 'node:crypto';
import { spawn, execFileSync, execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { plan, effects, words } from './design.mjs'; import { next } from './hunt.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url)), HB = process.env.NPC_QUEUE_HEARTBEAT, WIN = process.platform === 'win32';
const sleep = ms => new Promise(r => setTimeout(r, ms)), DEV = { cuda: 'CUDA0', vk: 'Vulkan0' };
const beat = () => { if (HB) try { fs.writeFileSync(HB, new Date().toISOString()); } catch {} };
const readJson = f => JSON.parse(fs.readFileSync(f, 'utf8').replace(/^\uFEFF/, ''));

export function loadSpec(file) {
  const s = readJson(file), at = p => path.isAbsolute(p) || /^[A-Za-z]:[\\/]/.test(p) ? p : path.join(path.dirname(path.resolve(file)), p);
  for (const k of ['name', 'brains', 'backends', 'changes']) if (!s[k]) throw new Error(`the spec has no "${k}"`);
  for (const b of s.backends) if (!DEV[b]) throw new Error(`backend "${b}" is not cuda or vk`);
  s.base ||= {}; s.tasks ||= ['code', 'explain', 'summary']; s.each ||= 4; s.riders ||= [];
  const known = ['code', 'explain', 'summary', 'long', ...Object.keys(s.questions || {})];
  for (const [k, q] of Object.entries(s.questions || {})) { // 0646: the job's own questions
    if (!/^[a-z0-9]+$/.test(k) || ['warm', 'code', 'explain', 'summary', 'long'].includes(k) || !q.ask) throw new Error(`question "${k}" needs "ask", and a name of small letters and digits that isn't taken`);
    if (q.text) { q.text = at(q.text); if (!fs.existsSync(q.text)) throw new Error(`question "${k}": no file ${path.basename(q.text)}`); }
  }
  for (const t of s.tasks) if (!known.includes(t)) throw new Error(`task "${t}" is not one of ${known.join(', ')}`);
  if (s.tasks.some(t => t === 'explain' || t === 'long')) { if (!s.text) throw new Error('"explain" and "long" need "text", a text file of 95,000 letters or more'); s.text = at(s.text); }
  for (const r of s.riders) {
    if (!/^[a-z0-9-]+$/.test(r.id || '') || !r.project || !r.prompts) throw new Error('a rider needs id (small letters, digits, -), project and prompts');
    if (!s.brains[r.brain] || !s.backends.includes(r.backend)) throw new Error(`rider ${r.id}: its brain or backend is not in this job`);
    r.prompts = at(r.prompts);
  }
  for (const x of s.show || []) if (!x.name || !x.find) throw new Error('"show" needs name and find'); else new RegExp(x.find);
  for (const c of s.changes) for (const t of c.tiebreaks || []) if (!t.what || !t.env || typeof t.on !== 'boolean') throw new Error(`change ${c.id}: a tiebreak needs what, on (true or false) and env`); else if (t.from) new RegExp(t.from);
  s.plans = {};
  for (const m of Object.keys(s.brains)) for (const b of s.backends) {
    const ch = s.changes.filter(c => (!c.brains || c.brains.includes(m)) && (!c.backends || c.backends.includes(b)));
    if (ch.length) s.plans[`${b}-${m}`] = { b, m, changes: ch, opts: { minEach: s.each, pairs: (s.pairs || []).filter(p => p.every(id => ch.some(c => c.id === id))) } };
    if (ch.length) Object.assign(s.plans[`${b}-${m}`], plan(ch, s.plans[`${b}-${m}`].opts));
  }
  if (!Object.keys(s.plans).length) throw new Error('no change fits any brain and backend');
  return s;
}
const mix = (s, m, changes, levels) => {
  const env = { ...s.base.env, ...s.brains[m].env }, args = [...(s.base.args || []), ...(s.brains[m].args || [])];
  for (const c of changes) { const x = (levels[c.id] ? c.on : c.off) || {}; Object.assign(env, x.env); args.push(...(x.args || [])); }
  return { env: Object.fromEntries(Object.entries(env).map(([k, v]) => [k, String(v)])), args };
};
const show = (levels) => Object.entries(levels).filter(([, v]) => v).map(([k]) => k).join('+') || 'none';

// ---- one row ----
const smi = () => new Promise(ok => execFile('nvidia-smi', ['--query-gpu=memory.used,memory.free', '--format=csv,noheader,nounits'], { windowsHide: true, timeout: 10000 }, (e, o) => { if (e) return ok(null); const [used, free] = o.split(',').map(parseFloat); ok({ used, free }); }));
const freeRam = () => { try { return WIN ? os.freemem() / 1048576 : +/MemAvailable:\s+(\d+)/.exec(fs.readFileSync('/proc/meminfo', 'utf8'))[1] / 1024; } catch { return os.freemem() / 1048576; } };
function call(port, method, p, body, ms = 0) {
  return new Promise((ok, bad) => {
    const d = body ? JSON.stringify(body) : null;
    const q = http.request({ host: '127.0.0.1', port, path: p, method, agent: false, headers: d ? { 'content-type': 'application/json', 'content-length': Buffer.byteLength(d) } : {} }, r => {
      const parts = []; r.on('data', x => parts.push(x)); r.on('error', bad);
      r.on('end', () => { const t = Buffer.concat(parts).toString('utf8'); if (r.statusCode !== 200) return bad(new Error(`${p} HTTP ${r.statusCode}: ${t.slice(0, 200)}`)); try { ok(JSON.parse(t)); } catch { ok({ text: t }); } });
    });
    if (ms) q.setTimeout(ms, () => q.destroy(new Error(`${p}: no answer in ${ms / 1000} s`)));
    q.on('error', bad); if (d) q.write(d); q.end();
  });
}
let srv = null;
const kill = () => { if (!srv || srv.exitCode !== null) return; try { WIN ? execFileSync('taskkill', ['/PID', String(srv.pid), '/T', '/F'], { stdio: 'ignore' }) : srv.kill('SIGKILL'); } catch {} };
process.on('exit', kill); for (const s of ['SIGINT', 'SIGTERM']) process.on(s, () => { kill(); process.exit(1); });

async function row(s, out, exe, { tag, b, m, changes, levels, tasks, kind, counts, why, riders = [], extra = {} }, log) {
  const { env, args } = mix(s, m, changes, levels), port = s.port || 8098, serverLog = path.join(out, `${tag}-server.log`), T0 = Date.now(); Object.assign(env, extra);
  const R = { tag, kind, counts, why, backend: b, brain: m, levels, env, args, steps: [], errors: [], source: process.env.TEST_SOURCE || '' };
  const save = () => { fs.writeFileSync(path.join(out, `${tag}.json.part`), JSON.stringify(R, null, 1)); fs.renameSync(path.join(out, `${tag}.json.part`), path.join(out, `${tag}.json`)); };
  let watching = true, busy = false;
  for (let i = 0; i < 60 && (await smi())?.used > (s.card_quiet_mib || 2500); i++) { beat(); if (!i) log(`${tag}: waiting for another program to leave the card`); await sleep(5000); }
  R.card_before = await smi(); R.ram_before = Math.round(freeRam()); R.ram_least = R.ram_before; R.card_most = 0;
  const iv = setInterval(async () => {
    beat(); const ram = Math.round(freeRam());
    if (ram < (s.ram_stop_mib ?? 700) && !R.guard) { R.guard = `stopped: only ${ram} MiB of RAM free`; kill(); }
    if (!watching || busy) return; R.ram_least = Math.min(R.ram_least, ram);
    busy = true; const c = await smi(); busy = false; if (c && watching) R.card_most = Math.max(R.card_most, c.used);
  }, 2000);
  const clean = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^(LLAMA_|GGML_|LAMPLIGHT_|TZ$)/.test(k)));
  const fd = fs.openSync(serverLog, 'w');
  try {
    const t0 = Date.now(); let died = null;
    try { await call(port, 'GET', '/health', null, 1500); R.not_ours = true; } catch (e) { if (/HTTP/.test(e.message)) R.not_ours = true; }
    if (R.not_ours) throw new Error(`port ${port} is taken by another server`);
    srv = spawn(exe, ['-m', s.brains[m].path, '--host', '127.0.0.1', '--port', String(port), ...(s.dev === false ? [] : ['-dev', DEV[b]]), ...args], { cwd: path.dirname(exe), stdio: ['ignore', fd, fd], windowsHide: true, env: { ...clean, ...env } }); // TZ was only for our own clock
    srv.on('error', e => { died = e.message; });
    for (;;) {
      if (died || srv.exitCode !== null || R.guard) throw new Error(`the server did not load (${died || R.guard || 'exit ' + srv.exitCode})`);
      if (Date.now() - t0 > (s.load_minutes || 10) * 60000) throw new Error('the server took too long to load');
      try { await call(port, 'GET', '/health', null, 3000); break; } catch {} await sleep(500);
    }
    R.load_s = (Date.now() - t0) / 1000;
    const text = s.text ? fs.readFileSync(s.text, 'utf8') : '';
    const Q = { warm: 'Say hello and name three colours.', code: 'Write a Python function that parses an ISO 8601 date string without using datetime, with tests.',
      explain: 'Here is part of a C++ source file. Explain in detail, part by part, what it does.\n\n' + text.slice(0, 14000), summary: 'Summarize the history of the printing press in Europe in about 200 words.',
      long: 'Here is part of a C++ source file. List what its functions are for.\n\n' + text.slice(0, 95000) };
    for (const [k, q] of Object.entries(s.questions || {})) Q[k] = q.ask + (q.text ? '\n\n' + fs.readFileSync(q.text, 'utf8').slice(0, q.letters || undefined) : '');
    for (const name of ['warm', ...tasks]) {
      const t = await call(port, 'POST', '/apply-template', { messages: [{ role: 'user', content: Q[name] }], chat_template_kwargs: { enable_thinking: false } });
      const r = await call(port, 'POST', '/completion', { prompt: t.prompt, n_predict: name === 'warm' ? 64 : (s.write || 512), temperature: 0, top_k: 1, seed: 42, cache_prompt: false, stream: false });
      if (name === 'warm') continue;
      const x = r.timings || {}; fs.writeFileSync(path.join(out, `${tag}-${name}.txt`), r.content || '');
      const st = { name, read_n: x.prompt_n, read_tps: x.prompt_per_second, wrote_n: x.predicted_n, write_tps: x.predicted_per_second, words: crypto.createHash('sha256').update(r.content || '').digest('hex').slice(0, 12) };
      if (x.draft_n) { st.draft_n = x.draft_n; st.draft_kept = x.draft_n_accepted; st.rounds_ps = (x.predicted_n - x.draft_n_accepted) / (x.predicted_n / x.predicted_per_second); }
      R.steps.push(st); save();
    }
    watching = false; // riders never count in this row's numbers
    R.done = true; save();
    for (const r of riders) await ride(s, out, port, r, R, log);
  } catch (e) { R.errors.push(String(e.message || e)); }
  watching = false; clearInterval(iv); kill(); await sleep(WIN ? 3000 : 200); fs.closeSync(fd); srv = null;
  if (R.guard && !R.done && !R.errors.includes(R.guard)) R.errors.push(R.guard);
  if (R.errors.length) R.clue = fs.readFileSync(serverLog, 'utf8').split(/\r?\n/).filter(Boolean).slice(-40).join('\n').slice(-6000);
  if (s.lines) { const re = new RegExp(s.lines, 'i'); R.lines = fs.readFileSync(serverLog, 'utf8').split(/\r?\n/).filter(l => re.test(l)).slice(0, 40); }
  if (s.show) { const t = fs.readFileSync(serverLog, 'utf8'); R.shown = Object.fromEntries(s.show.map(x => { const f = new RegExp(x.find, 'i').exec(t); return [x.name, f ? f[1] ?? 'yes' : '-']; })); }
  R.minutes = (Date.now() - T0) / 60000; R.done = !R.errors.length; save();
  log(`${tag} (${kind === 'warm' ? 'warm-up, ' : ''}${show(levels)}${why ? '; ' + why : ''}): ${R.errors.length ? 'FAILED ' + R.errors.join('; ') : R.steps.map(x => `${x.name} ${x.write_tps?.toFixed(1)}`).join(', ')}`);
  return R;
}
// another project's questions, asked of the row that runs with nothing on, after that row's own numbers are taken
async function ride(s, out, port, r, R, log) {
  const dir = path.join(out, 'riders'); fs.mkdirSync(dir, { recursive: true }); const file = path.join(dir, `${r.id}.jsonl`), t0 = Date.now();
  const have = new Set(fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l).id) : []);
  let n = 0, bad = 0, left = 0;
  for (const l of fs.readFileSync(r.prompts, 'utf8').split(/\r?\n/).filter(x => x.trim())) {
    const { id, ...body } = JSON.parse(l); if (have.has(id)) continue;
    const spare = (r.minutes || 20) * 60000 - (Date.now() - t0); if (spare < 5000) { left++; continue; }
    try { const a = await call(port, 'POST', '/v1/chat/completions', { temperature: 0, seed: 42, ...body, stream: false }, spare); fs.appendFileSync(file, JSON.stringify({ id, message: a.choices?.[0]?.message, finish: a.choices?.[0]?.finish_reason, timings: a.timings }) + '\n'); n++; }
    catch (e) { bad++; if (srv?.exitCode !== null) { left = 'the rest'; log(`  the server stopped during ${r.project}'s questions; this row's own numbers stand`); break; } }
  }
  (R.riders ||= []).push({ id: r.id, project: r.project, answered: n, before: have.size, failed: bad, left });
  log(`  ${r.project}'s ${r.id}: ${n} answered${bad ? `, ${bad} failed` : ''}${left ? `, ${left} left out of time` : ''}`);
}

// ---- the summary ----
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b), mid = v => { v = [...v].sort((a, b) => a - b); const h = v.length >> 1; return v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2; };
const onOf = r => Object.keys(r.levels).filter(id => r.levels[id]);
// every saved row of one brain and backend in the order they ran, and what they say should happen next
export function gather(s, out, key) {
  const B = s.plans[key], re = new RegExp(`^${key}-(\\d+)\\.json$`);
  const all = (fs.existsSync(out) ? fs.readdirSync(out) : []).map(f => re.exec(f)).filter(Boolean).sort((a, b) => a[1] - b[1]).map(f => { try { return readJson(path.join(out, f[0])); } catch { return null; } }).filter(r => r && (r.done || r.errors?.length));
  const step = next(B.changes, all.map(r => ({ on: onOf(r), ok: !!r.done, counts: !!r.counts, clue: [...r.errors, r.clue || ''].join('\n') })), B.opts);
  const kept = all.filter(r => r.done && r.counts && onOf(r).every(id => step.active.includes(id)));
  return { B, all, step, P: step.plan, changes: B.changes.filter(c => step.active.includes(c.id)), main: kept.filter(r => r.kind !== 'again'), again: kept.filter(r => r.kind === 'again') };
}
// Tiebreaks: extra rows that tell a fault from a harmless reason when words differ and a change may be behind it. Their files are named
// apart (<key>-tie-<change>-<n>), so they never count in the mix. fill = the row whose server log gives "$1" its value
// a row that failed later still counts for the answers it finished
const setupOf = (s, r) => (s.show || []).filter(x => x.changes_words).map(x => `${x.name}=${r.shown?.[x.name] ?? '-'}`).join(' ');
const wordRows = (s, g, task) => g.all.map(r => ({ r, levels: r.levels, setup: setupOf(s, r), words: r.steps.find(z => z.name === task)?.words })).filter(x => x.words);
export function ties(s, out, key) {
  const g = gather(s, out, key), res = [], bad = s.tasks.map(t => words(wordRows(s, g, t), g.B.changes)).filter(w => !w.ok);
  for (const c of g.B.changes) if (bad.some(w => !w.blame.length || w.blame.includes(c.id))) (c.tiebreaks || []).forEach((t, i) => {
    const tag = `${key}-tie-${c.id}-${i + 1}`, f = path.join(out, `${tag}.json`), x = { c, t, tag, on: t.on ? [c.id] : [], env: { ...t.env }, saved: null };
    try { x.saved = readJson(f); } catch {}
    if (t.from) {
      const src = g.all.find(r => r.steps.length && same(onOf(r), [c.id])), log = src && path.join(out, `${src.tag}-server.log`), hit = log && fs.existsSync(log) && new RegExp(t.from).exec(fs.readFileSync(log, 'utf8'));
      if (hit) for (const k of Object.keys(x.env)) x.env[k] = String(x.env[k]).replace('$1', hit[1]); else x.skip = `not run: the ${c.id} row's log has no such line`;
    }
    res.push(x);
  });
  return res;
}
const MEASURES = [['write_tps', 'writes'], ['rounds_ps', 'guess rounds'], ['read_tps', 'reads']];
export function tables(s, out, key) {
  const { P, changes, main, again } = gather(s, out, key), res = []; if (!P) return res;
  for (const t of s.tasks) for (const [k, name] of MEASURES) {
    let rows = main.map(r => ({ r, x: r.steps.find(z => z.name === t) })).filter(z => z.x?.[k] && (k !== 'read_tps' || z.x.read_n >= 1000));
    if (k === 'rounds_ps' && rows.length < main.length) continue; // only when every row guesses ahead
    rows = rows.map(({ r, x }) => { // a setting that was run again counts as the middle of its runs
      const more = again.filter(a => same(a.levels, r.levels)).map(a => a.steps.find(z => z.name === t)?.[k]).filter(Boolean);
      return { tag: r.tag, levels: r.levels, speed: more.length ? mid([...rows.filter(z => same(z.r.levels, r.levels)).map(z => z.x[k]), ...more]) : x[k] };
    });
    if (rows.length > changes.length + 1) res.push({ task: t, measure: k, name: `${t}, ${name}`, base: mid(rows.map(x => x.speed)), e: effects(rows, changes, P.pairs) });
  }
  return res;
}
const f1 = x => (x >= 0 ? '+' : '') + x.toFixed(1), eff = e => `${f1(e.pct)}% (${f1(e.low)} to ${f1(e.high)})${e.clear ? '' : ' ~'}`;
export function summary(s, out) {
  const o = [`# ${s.name}`, '', `Source: ${process.env.TEST_SOURCE || Object.keys(s.plans).flatMap(k => gather(s, out, k).main).find(r => r.source)?.source || 'not said'}`, '', 'Each number is what turning the change on does, with its error bar (95%). ~ = the bar covers zero, so no difference was shown.'];
  for (const c of s.changes) o.push(`- \`${c.id}\`: ${c.what || ''} (touches ${c.touches.join(', ') || 'nothing shared'}; words ${c.words === 'same' ? 'must stay the same' : 'may change'})`);
  for (const key of Object.keys(s.plans)) {
    const { B, P, all, step, changes, main, again } = gather(s, out, key), t = tables(s, out, key), ids = changes.map(c => c.id);
    o.push('', `## ${s.brains[B.m].name || B.m} on ${B.b === 'cuda' ? 'CUDA' : 'Vulkan'}`, '', `${main.length} rows count${P ? ` (the mix needs ${P.rows.length}; one change at a time would take ${P.oneAtATime})` : ''}${again.length ? `, ${again.length} run again` : ''}${step.done ? '' : step.stop ? '' : '. Not finished'}.`);
    if (step.stop) o.push('', `**Stopped: ${step.stop}.** ${all.find(r => !r.done)?.errors.join('; ')}`);
    for (const c of step.causes) o.push('', `**Taken out: \`${c.out}\`.** ` + (c.ids.length > 1 ? `It fails only together with ${c.ids.filter(x => x !== c.out).map(x => `\`${x}\``).join(' and ')}; alone each one runs.` : 'It fails on its own.') + ` ${B.changes.find(x => x.id === c.out).owner ? `For ${B.changes.find(x => x.id === c.out).owner}: ` : ''}fix/${key}-${c.ids.join('-')}.md. The rest went back into one mix.`);
    for (const x of step.shaky) o.push('', `Failed once and then ran: ${x.join('+') || 'nothing on'}. See run.log.`);
    if (t.length) {
      o.push('', `| what | middle speed | ${ids.join(' | ')} | row-to-row noise |`, `|---|---|${ids.map(() => '---|').join('')}---|`);
      for (const x of t) o.push(`| ${x.name} | ${x.base.toFixed(1)} | ` + (x.e.error ? ids.map(() => x.e.error).join(' | ') + ' | |' : ids.map(id => eff(x.e.changes[id])).join(' | ') + ` | ${x.e.noise.toFixed(1)}% |`));
      const seen = [];
      for (const x of t) for (const [p, e] of Object.entries(x.e.pairs || {})) if (e.clear && Math.abs(e.pct) > 1) { const [a, b] = p.split('*'), w = x.e.changes[a].within[b]; seen.push(`- ${x.name}: \`${a}\` gives ${eff(w.off)} without \`${b}\` and ${eff(w.on)} with it.` + (P.shares[p] ? ` (${P.shares[p].join(', ')} would look the same.)` : '')); }
      o.push('', seen.length ? '**These interfere:**' : `Watched pairs (${P.pairs.join(', ') || 'none'}): no interference shown.`, ...seen);
      for (const x of t) for (const u of x.e.unwatched || []) o.push(`- Not expected: ${x.name} looks like \`${u.pair.replace('*', '` and `')}\` interfere (${f1(u.pct)}%). Add the pair to "pairs" and run again before trusting it.`);
      for (const x of t) if (x.e.odd) o.push(`- Odd row: ${x.e.odd.tag} is ${f1(x.e.odd.off)}% off on ${x.name}; the error bars above are too wide because of it.`);
    }
    const wl = [];
    for (const task of s.tasks) {
      const w = words(wordRows(s, { all }, task), B.changes);
      wl.push(w.ok ? `${task}: ${w.checked ? 'as they should be' : 'not compared (no two rows should match)'}` : `${task}: ` + (w.repeat ? 'DIFFER between rows with the same settings, so this setup does not repeat itself' : w.blame.length ? `DIFFER, and it follows \`${w.blame.join('` or `')}\`` : 'DIFFER, and no single change explains it'));
    }
    o.push('', `Words: ${wl.join('; ')}.`);
    for (const x of ties(s, out, key)) {
      const r = x.saved, told = !r ? x.skip || 'not run yet' : r.steps.map(z => {
        const side = v => { const q = wordRows(s, { all }, z.name).filter(y => y.levels[x.c.id] === v && y.setup === setupOf(s, r)); return `${q.filter(y => y.words === z.words).length} of ${q.length}`; };
        return `${z.name} matches ${side(0)} rows without \`${x.c.id}\` and ${side(1)} with it${setupOf(s, r) ? ' in the same setup' : ''}`;
      }).concat(r.done ? [] : [`then it FAILED: ${r.errors.join('; ')}`]).join('; ');
      o.push('', `Tiebreak, ${x.t.what} (${Object.entries(x.env).map(([k, v]) => `${k}=${v}`).join(' ')}): ${told}.`);
    }
    const names = (s.show || []).map(x => x.name);
    if (all.length) { o.push('', `| row | on | least free RAM, MiB |${names.map(x => ` ${x} |`).join('')}`, `|---|---|---|${names.map(() => '---|').join('')}`); for (const r of all) o.push(`| ${r.tag}${r.kind === 'warm' ? ' (warm-up)' : r.done ? '' : ' (failed)'} | ${show(r.levels)} | ${r.ram_least} |${names.map(x => ` ${r.shown?.[x] ?? '-'} |`).join('')}`); }
    const avg = (id, v, k) => { const z = main.filter(r => r.levels[id] === v && r[k]).map(r => r[k]); return z.length ? Math.round(z.reduce((a, b) => a + b, 0) / z.length) : '-'; };
    if (main.length && ids.length) { o.push('', '| MiB, off / on | ' + ids.join(' | ') + ' |', '|---|' + ids.map(() => '---|').join('')); for (const [k, n] of [['ram_least', 'least free RAM'], ['card_most', 'most card memory used']]) o.push(`| ${n} | ${ids.map(id => `${avg(id, 0, k)} / ${avg(id, 1, k)}`).join(' | ')} |`); }
    for (const r of all) for (const x of r.riders || []) o.push(`- Rode along: ${x.project}'s ${x.id}, ${x.answered + x.before} answered, ${x.failed} failed, ${x.left} left. Answers in riders/${x.id}.jsonl.`);
  }
  return o.join('\n') + '\n';
}

// one page per cause, for whoever owns the change: what fails, how to run it, and the end of the server's log
function sheets(s, out, key, g, log) {
  for (const c of g.step.causes) {
    const f = path.join(out, 'fix', `${key}-${c.ids.join('-')}.md`); if (fs.existsSync(f)) continue; fs.mkdirSync(path.dirname(f), { recursive: true });
    const r = [...g.all].reverse().find(r => !r.done && c.ids.every(id => r.levels[id])), smallest = g.all.filter(r => !r.done && c.ids.every(id => r.levels[id])).sort((a, b) => onOf(a).length - onOf(b).length)[0] || r;
    const own = [...new Set(c.ids.map(id => g.B.changes.find(x => x.id === id).owner).filter(Boolean))].join(', ');
    fs.writeFileSync(f, [`# ${c.ids.join(' + ')} fails on ${g.B.b === 'cuda' ? 'CUDA' : 'Vulkan'}`, '', own ? `For: ${own}` : '', `Source: ${smallest.source}`, '', c.ids.length > 1 ? 'Each one runs alone; together they fail.' : 'It fails on its own; the same setup runs without it.', `Fails in ${g.all.filter(r => !r.done && c.ids.every(id => r.levels[id])).length} of ${g.all.filter(r => c.ids.every(id => r.levels[id])).length} rows that had it on.`, '',
      `Error: ${smallest.errors.join('; ')}`, `Before that: ${smallest.steps.map(x => `${x.name} wrote ${x.write_tps?.toFixed(1)} tok/s${x.draft_n ? `, ${x.draft_kept} of ${x.draft_n} guesses kept` : ''}`).join('; ') || 'no answer finished'}`, '', `Row: ${smallest.tag} (${smallest.tag}-server.log)`, `Keys: ${Object.entries(smallest.env).map(([k, v]) => `${k}=${v}`).join(' ') || 'none'}`, `Arguments: ${smallest.args.join(' ') || 'none'}`, '', 'End of the server log:', '', '```', smallest.clue || '', '```', ''].join('\n'));
    log(`${key}: cause found, ${c.ids.join(' + ')}; ${c.out} is taken out, the rest goes back into one mix (fix/${path.basename(f)})`);
  }
}

async function main() {
  const [cmd, specFile, out, ...more] = process.argv.slice(2);
  if (!['plan', 'run', 'sums'].includes(cmd) || !specFile || (cmd !== 'plan' && !out)) { console.log('node run.mjs plan|run|sums <spec.json> [outDir] [cuda=<server>] [vk=<server>]'); return 1; }
  const s = loadSpec(specFile);
  if (cmd === 'plan') {
    for (const [key, P] of Object.entries(s.plans)) {
      console.log(`${key}: ${P.rows.length} rows and a warm-up; one change at a time would take ${P.oneAtATime}. Watched pairs: ${P.pairs.join(', ') || 'none'}`);
      P.rows.forEach(r => console.log(`  ${show(r.levels)}`));
    }
    return 0;
  }
  if (cmd === 'sums') { process.stdout.write(summary(s, out)); return 0; }
  const exe = Object.fromEntries(more.map(a => { const i = a.indexOf('='); return [a.slice(0, i), a.slice(i + 1)]; })); let failed = 0;
  fs.mkdirSync(out, { recursive: true });
  const log = t => { const l = `${new Date().toLocaleTimeString('en-GB')} ${t}`; console.log(l); fs.appendFileSync(path.join(out, 'run.log'), l + '\n'); };
  for (const b of s.backends) if (!exe[b] || !fs.existsSync(exe[b])) throw new Error(`no server program for ${b}`);
  for (const [m, x] of Object.entries(s.brains)) if (!fs.existsSync(x.path) || (x.bytes && fs.statSync(x.path).size !== x.bytes)) throw new Error(`brain ${m} is missing or not whole: ${path.basename(x.path)}`);
  // rows saved by another spec must not mix with this one
  const mark = path.join(out, 'spec-used.txt'), id = crypto.createHash('sha256').update(JSON.stringify([s, process.env.TEST_SOURCE || ''])).digest('hex');
  if (fs.existsSync(mark) && fs.readFileSync(mark, 'utf8') !== id) throw new Error('this folder holds rows of another spec or commit: use a new folder'); fs.writeFileSync(mark, id);
  const write = () => fs.writeFileSync(path.join(out, 'summary.md'), summary(s, out));
  for (const [key, B] of Object.entries(s.plans)) {
    let warm = false, reruns = null;
    const waiting = () => { const had = gather(s, out, key).all.flatMap(r => r.riders || []).map(x => x.id); return s.riders.filter(q => q.brain === B.m && q.backend === B.b && !had.includes(q.id)); };
    const job = async (on, x) => {
      const nr = 1 + Math.max(0, ...fs.readdirSync(out).map(f => +(new RegExp(`^${key}-(\\d+)[.-]`).exec(f)?.[1] || 0)));
      const rides = on.length || x.kind === 'warm' || x.kind === 'tie' ? [] : waiting();
      const r = await row(s, out, exe[B.b], { tag: `${key}-${String(nr).padStart(2, '0')}`, b: B.b, m: B.m, changes: B.changes, levels: Object.fromEntries(B.changes.map(c => [c.id, +on.includes(c.id)])), tasks: s.tasks, riders: rides, counts: warm && x.kind !== 'warm', ...x }, log);
      if (r.not_ours) throw new Error(r.errors[0]); return r;
    };
    for (;;) {
      const g = gather(s, out, key), t = g.step; sheets(s, out, key, g, log); write();
      if (t.stop) { log(`${key}: ${t.stop}`); failed++; break; }
      if (t.run) {
        // the warm-up has every change on, so all the files and pages any row needs have been read once
        const r = t.planned && !warm ? await job(t.active, { kind: 'warm' }) : await job(t.run, { kind: t.planned ? 'row' : 'hunt', why: t.why });
        if (r.done && t.active.every(id => r.levels[id])) warm = true; continue;
      }
      if (!reruns) { // done: a row far off the rest is run twice more, and the middle counts
        reruns = []; if (!g.again.length) for (const tag of new Set(tables(s, out, key).map(x => x.e.odd?.tag).filter(Boolean))) { const on = onOf(g.main.find(r => r.tag === tag)); if (reruns.length < 4 && !reruns.some(x => same(x, on))) reruns.push(on, on); }
        if (reruns.length && !warm) { if ((await job(t.active, { kind: 'warm' })).done) warm = true; }
      }
      const tie = reruns.length ? null : ties(s, out, key).find(x => !x.saved && !x.skip);
      if (tie) { await job(tie.on, { kind: 'tie', counts: false, tag: tie.tag, extra: tie.env, why: `tiebreak: ${tie.t.what}` }); continue; }
      if (!reruns.length && waiting().length) { await job([], { kind: 'hunt', why: `only for ${waiting().map(q => q.project).join(', ')}'s questions` }); continue; } // a stopped job had left them
      if (!reruns.length) { failed += t.causes.length; break; }
      await job(reruns.shift(), { kind: 'again', why: 'odd row, run again' });
    }
  }
  write(); log(failed ? `done, ${failed} change${failed > 1 ? 's' : ''} or setup${failed > 1 ? 's' : ''} failed, see summary.md` : 'done'); return failed ? 2 : 0;
}
const real = p => { const r = fs.realpathSync.native(p); return WIN ? r.toLowerCase() : r; };
if (process.argv[1] && real(process.argv[1]) === real(fileURLToPath(import.meta.url))) main().then(c => process.exit(c), e => { console.error('CRASH: ' + (e.message || e)); process.exit(1); });
