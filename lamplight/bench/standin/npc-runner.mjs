#!/usr/bin/env node
// Lamplight stand-in on npc (the owner's 16 GB desktop), part of 0291. The owner chose this on Dec 8: "Standin: go" tests
// that fit the 16 GB card run on npc through its own job queue, and rented cards take only what npc cannot.
//
//   node npc-runner.mjs poll      every few minutes (a scheduled task): picks requests from branch standin-queue that fit
//                                 npc, claims them on standin-results ("queued on npc: ..."), and writes one job file per
//                                 request into npc's job queue (the queue runner owns the card and the lock).
//   node npc-runner.mjs run RUN   the job's command: builds the request's commit and runs pod-bench.sh (STANDIN_HOST=npc)
//                                 in Git Bash inside a Visual Studio x64 prompt, pushing the status and the summary so far
//                                 at every step (live results, the owner's rule) and the full results at the end.
//
// Settings: npc-runner.json next to this file (see npc-runner.example.json; it holds npc's own paths, so it is never
// committed). Results are pushed from npc to standin-results only (the owner allowed that exception on Dec 8).
// Fits npc: "Standin-Where: npc", or no Standin-Where and no other kit (kit:..., cuda-stack) and no Standin-MaxPrice of
// 2.7 or more (a request for a big card). The kit at the request's commit must know STANDIN_HOST (merged lamplight-next).
import fs from "node:fs";
import path from "node:path";
import { execFileSync, spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const SELF = fileURLToPath(import.meta.url);
const CFG = JSON.parse(fs.readFileSync(process.env.NPC_RUNNER_CONFIG || path.join(path.dirname(SELF), "npc-runner.json"), "utf8"));
const REPO = CFG.repo || "MouseWurX/Lamplight";
const HOME = path.resolve(CFG.home);
const GIT_URL = CFG.git_url || `https://github.com/${REPO}.git`;
const RAW = CFG.raw_url || `https://raw.githubusercontent.com/${REPO}`;
const MAX_AGE_H = +(CFG.max_age_h || 6), MAX_MIN = +(CFG.max_minutes || 120), STEP_MS = +(CFG.step_ms || 15000);
const KIT = ["pod-bench.sh", "client.py", "summarize.py", "calibration.json", "readme-excerpt.txt"];
fs.mkdirSync(HOME, { recursive: true });
const LOG = path.join(HOME, "npc-runner.log");
const log = (...a) => { const l = `${new Date().toISOString()} ${a.join(" ")}`; fs.appendFileSync(LOG, l + "\n"); console.log(l); };
const git = (dir, ...a) => execFileSync("git", ["-C", dir, ...a], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 180000 });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fwd = (p) => p.replace(/\\/g, "/");   // Git Bash takes C:/x/y

function branchDir(name) {
  const d = path.join(HOME, name);
  if (!fs.existsSync(path.join(d, ".git"))) { fs.mkdirSync(d, { recursive: true }); git(d, "init", "-q"); git(d, "remote", "add", "origin", GIT_URL); }
  try { git(d, "fetch", "-q", "--depth", "1", "origin", name); git(d, "checkout", "-q", "-B", name, "FETCH_HEAD"); git(d, "reset", "-q", "--hard", "FETCH_HEAD"); git(d, "clean", "-qfd"); }
  catch { try { git(d, "checkout", "-q", "--orphan", name); } catch {} }
  return d;
}
function push(folder, files, msg) {
  for (let i = 0; i < 5; i++) {
    try {
      const r = branchDir("standin-results"), dir = path.join(r, folder);
      fs.mkdirSync(dir, { recursive: true });
      for (const [n, b] of Object.entries(files)) fs.writeFileSync(path.join(dir, n), b);
      git(r, "add", "-A"); git(r, "-c", "user.name=lamplight-standin-npc", "-c", "user.email=standin@localhost", "commit", "-qm", msg);
      git(r, "push", "-q", "origin", `HEAD:standin-results`); return true;
    } catch (e) { log("push failed, retrying:", String(e.stderr || e).split("\n")[0]); }
  }
  return false;
}
const requests = () => { const q = branchDir("standin-queue"), d = path.join(q, "requests");
  return fs.existsSync(d) ? fs.readdirSync(d).filter((f) => f.endsWith(".json")).sort().map((f) => { try { return JSON.parse(fs.readFileSync(path.join(d, f), "utf8")); } catch { return null; } }).filter(Boolean) : []; };
const folderOf = (run) => { const r = path.join(HOME, "standin-results", "runs"); const m = fs.existsSync(r) ? fs.readdirSync(r).find((d) => d.endsWith(`-${run}`)) : null; return m ? `runs/${m}` : null; };
const first = (folder, f = "summary.txt") => { const p = path.join(HOME, "standin-results", folder, f); return fs.existsSync(p) ? fs.readFileSync(p, "utf8").split("\n")[0] : ""; };
const age = (req) => (req.queued ? (Date.now() - Date.parse(req.queued)) / 3600e3 : 0);
export function fitsNpc(req) {
  const w = String(req.where || "auto").toLowerCase();
  if (w === "npc") return true;
  if (w === "cloud") return false;
  return !/(^|\s)(kit:|cuda-stack)/.test(String(req.runs || "")) && !(+req.max_price >= 2.7);
}
async function kitKnowsNpc(ref) {
  const r = await fetch(`${RAW}/${ref}/lamplight/bench/standin/pod-bench.sh`, { signal: AbortSignal.timeout(30000) }).catch(() => null);
  return !!(r && r.ok && /STANDIN_HOST/.test(await r.text()));
}
const stamp = (d = new Date()) => { const p = (n) => String(n).padStart(2, "0"); return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`; };

async function poll() {
  const all = requests(); branchDir("standin-results");
  const newest = new Map();   // branch -> newest request (one live request per branch, like the laptop)
  for (const r of all) { const b = String(r.branch); if (!newest.has(b) || Date.parse(r.queued || 0) >= Date.parse(newest.get(b).queued || 0)) newest.set(b, r); }
  for (const req of newest.values()) {
    const run = String(req.run);
    if (folderOf(run) || age(req) > MAX_AGE_H || !fitsNpc(req)) continue;
    if (/^(lamplight-next|master|main)$/.test(String(req.branch)) && !req.cap_set) continue;   // a go carried in by a merge
    if (!(await kitKnowsNpc(req.ref))) { log(`run ${run}: its kit predates npc runs (merge lamplight-next); left to rented cards`); continue; }
    const job = `${stamp()}-standin-${run}`;
    const folder = `runs/${new Date().toISOString().replace(/[-:]/g, "").slice(0, 13).replace("T", "-")}-${String(req.branch).replace(/\//g, "-")}-${String(req.ref).slice(0, 8)}-${run}`;
    if (folderOf(run)) continue;
    if (!push(folder, { CLAIMED: `npc: queued as job ${job} at ${new Date().toISOString()}\n`, "summary.txt": `queued on npc: waiting for npc's job queue (job ${job})\n` }, `stand-in ${run}: queued on npc`)) continue;
    const cmd = `node "${SELF}" run ${run}`.replace(/%/g, "%%");
    const j = { name: `standin-${run}`, thread: "Lamplight stand-in (npc runner)", command: cmd, workdir: HOME, gpu: true,
      ram_gb: CFG.ram_gb || 24, disk_gb: CFG.disk_gb || 30, est_minutes: CFG.est_minutes || 60, max_minutes: MAX_MIN, heartbeat_minutes: 5, go: CFG.go };
    fs.writeFileSync(path.join(CFG.queue, "jobs", `${job}.json`), JSON.stringify(j, null, 1));
    log(`run ${run} (${req.branch} ${String(req.ref).slice(0, 8)}): queued on npc as ${job}`);
  }
  await selfUpdate();
}
// Keep this file current from lamplight-next (a copy that fails node --check is not taken). Settings stay as they are.
async function selfUpdate() {
  if (CFG.self_update === false) return;
  const r = await fetch(`${RAW}/${CFG.self_branch || "lamplight-next"}/lamplight/bench/standin/npc-runner.mjs`, { signal: AbortSignal.timeout(30000) }).catch(() => null);
  if (!r || !r.ok) return;
  const txt = await r.text(); if (txt === fs.readFileSync(SELF, "utf8")) return;
  const tmp = SELF.replace(/\.mjs$/, ".new.mjs"); fs.writeFileSync(tmp, txt);
  try { execFileSync(process.execPath, ["--check", tmp], { stdio: "ignore" }); fs.renameSync(tmp, SELF); log("npc-runner.mjs updated from lamplight-next"); }
  catch { fs.rmSync(tmp, { force: true }); }
}

async function runOne(run) {
  const all = requests(); branchDir("standin-results");
  const req = all.find((r) => String(r.run) === run), folder = folderOf(run);
  if (!req || !folder || !first(folder).startsWith("queued on npc")) { log(`run ${run}: no longer queued on npc; nothing to do`); return; }
  const newer = all.find((r) => r.branch === req.branch && Date.parse(r.queued || 0) > Date.parse(req.queued || 0));
  if (newer) { push(folder, { "summary.txt": `not run: replaced by run ${newer.run}, a newer commit (${String(newer.ref).slice(0, 8)}) on the same branch\n` }, `stand-in ${run}: replaced`); return; }
  const base = path.join(HOME, "runs", run), kit = path.join(base, "kit"), out = path.join(base, "out");
  fs.rmSync(base, { recursive: true, force: true }); fs.mkdirSync(kit, { recursive: true }); fs.mkdirSync(out, { recursive: true });
  for (const f of KIT) {
    const r = await fetch(`${RAW}/${req.ref}/lamplight/bench/standin/${f}`, { signal: AbortSignal.timeout(60000) }).catch(() => null);
    if (r && r.ok) fs.writeFileSync(path.join(kit, f), Buffer.from(await r.arrayBuffer()));
  }
  const t0 = Date.now();
  push(folder, { CLAIMED: `npc: started ${new Date().toISOString()}\n`, "summary.txt": "Lamplight stand-in bench: RUNNING on npc (setup)\n" }, `stand-in ${run}: started on npc`);
  const env = { ...process.env, ...(CFG.env || {}), STANDIN_HOST: "npc", OUT: fwd(out), W: fwd(path.resolve(CFG.work || path.join(HOME, "w"))), KIT: fwd(kit),
    PY: CFG.python || "python", REPO, LAMPLIGHT_REF: req.ref, RUNS_LIST: req.runs || "", EXTRA_ROWS: req.rows || "" };
  if (!req.runs) delete env.RUNS_LIST; if (!req.rows) delete env.EXTRA_ROWS;
  const line = CFG.vcvars ? `"call "${CFG.vcvars}" >nul && "${CFG.bash}" "${fwd(kit)}/pod-bench.sh""` : `""${CFG.bash}" "${fwd(kit)}/pod-bench.sh""`;
  const child = process.platform === "win32"
    ? spawn("cmd.exe", ["/d", "/s", "/c", line], { env, windowsVerbatimArguments: true, stdio: "ignore" })
    : spawn(CFG.bash || "bash", [path.join(kit, "pod-bench.sh")], { env, stdio: "ignore" });
  let ended = false; child.on("exit", () => { ended = true; });
  const stop = () => { if (ended) return; try { process.platform === "win32" ? execFileSync("taskkill", ["/T", "/F", "/PID", String(child.pid)], { stdio: "ignore" }) : child.kill("SIGTERM"); } catch {} };
  process.on("SIGTERM", () => { stop(); process.exit(1); });
  let seen = "", why = "";
  for (;;) {
    if (process.env.NPC_QUEUE_HEARTBEAT) try { fs.writeFileSync(process.env.NPC_QUEUE_HEARTBEAT, new Date().toISOString()); } catch {}
    const sp = path.join(out, "STATUS"), st = fs.existsSync(sp) ? fs.readFileSync(sp, "utf8") : "";
    if (st !== seen) {
      const nw = st.startsWith(seen) ? st.slice(seen.length) : st; seen = st;
      const live = { STATUS: st };
      for (const f of ["summary.txt", "summary.json"]) if (fs.existsSync(path.join(out, f))) live[f] = fs.readFileSync(path.join(out, f));
      push(folder, live, `stand-in ${run}: ${nw.trim().split("\n").pop()} (npc)`);
    }
    if (ended) break;
    if ((Date.now() - t0) / 60000 > MAX_MIN - 8) { why = "time limit"; stop(); await sleep(5000); break; }
    await sleep(STEP_MS);
  }
  const mins = (Date.now() - t0) / 60000, files = {};
  if (why || !fs.existsSync(path.join(out, "summary.json"))) {
    try { fs.writeFileSync(path.join(out, "summary.txt"), execFileSync(CFG.python || "python", ["-I", path.join(kit, "summarize.py"), out, path.join(kit, "calibration.json")], { encoding: "utf8", timeout: 120000 })); } catch {}
  }
  try { execFileSync(CFG.bash || "bash", ["-c", `cd "${fwd(out)}" && tar czf ../out.tgz --exclude=STATUS .`], { stdio: "ignore", timeout: 300000 }); const b = fs.readFileSync(path.join(base, "out.tgz")); if (b.length < 50e6) files["out.tgz"] = b; } catch {}
  for (const f of ["summary.txt", "summary.json", "STATUS"]) if (fs.existsSync(path.join(out, f))) files[f] = fs.readFileSync(path.join(out, f));
  let s = String(files["summary.txt"] || "no summary: see STATUS\n").replace(/^Lamplight stand-in bench: RUNNING \(so far [^)]*\)/,
    `Lamplight stand-in bench: CHECK - stopped before the end (${why || "the bench stopped"}); results so far below`);
  if (s.startsWith("retry:")) s = "Lamplight stand-in bench: CHECK - npc's Vulkan was not found (vulkaninfo); see vulkaninfo.txt\n";
  files["summary.txt"] = s;
  files["pod.txt"] = `pod npc\nprice 0\nminutes ${mins.toFixed(1)}\nspent_usd_about 0\n`;
  push(folder, files, `stand-in results: ${req.branch} ${String(req.ref).slice(0, 8)} (run ${run}, npc)`);
  log(`run ${run}: done on npc in ${mins.toFixed(0)} min: ${s.split("\n")[0].slice(0, 120)}`);
}

const [cmd, arg] = process.argv.slice(2);
if (cmd === "poll") await poll();
else if (cmd === "run" && arg) await runOne(String(arg));
else { console.log("usage: node npc-runner.mjs poll | run <run>"); process.exit(2); }
