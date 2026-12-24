// Lamplight stand-in dispatcher. Runs on the OWNER'S LAPTOP; the RunPod key never leaves it.
// Threads push a commit with "Standin: go"; GitHub builds that commit (a free check that the build passes) and queues
// requests/<run>.json on branch standin-queue. This script picks each request up, rents a pod (RTX 5090 first), pushes the
// results LIVE to branch standin-results (runs/<date>-<branch>-<sha>-<run>/: STATUS and the summary so far, at every
// step), then the final results, and deletes the pod.
//
// Start (PowerShell, from a folder for its working files; the key comes from the laptop's own setup, never printed):
//   node dispatch.mjs
// Budget mode, for a key that cannot read the balance: STANDIN_BUDGET_USD = (the balance the owner gave) - 10 (the floor). The
// dispatcher then never commits more than that in total (each test's cap is held until it ends, then its real
// cost is kept in standin-dispatch/spent.json). Only right while nothing else spends on the account. A new balance:
// write it into standin-dispatch/balance.txt; the running dispatcher takes it (budget = balance - floor, spent reset).
// Env: RUNPOD_API_KEY (required), MAX_PODS (3), FLOOR_USD (10), MAX_PRICE (1.5; RTX PRO cards only when a request allows $2.7/h), DEFAULT_CAP (1.5), HARD_MIN (90), MAX_AGE_H (12), POLL_S (60), NPC_WAIT_MIN (20: a request that fits npc waits this long for npc-runner.mjs before it is rented; 0 = rent everything),
//      REQUEUE_MIN (10: no card free keeps the request queued and tries again this often until MAX_AGE_H), RETRY_MIN (0),
//      GPU_TYPES (see GPUS below), STANDIN_FREE_MIB (15360), REPO (MouseWurX/Lamplight), ONCE=1 (one pass).
//      SELF_UPDATE (1: it checks lamplight every RELOAD_MIN (10) minutes; with a newer dispatch.mjs it starts no new
//      test, waits for running pods to end, then reloads itself; a new copy that dies within 2 minutes is rolled back),
//      SELF_BRANCH (lamplight).
//      Lamplight 0453: MAX_CAP (4: no pod's cost cap above the standing approval), DISK_USD_H (0.015: the 90 GB disk's
//      share of a pod's hourly cost), MIN_MS (60000: one minute; only the offline test shortens it).
// Ctrl+C or closing it deletes every pod it started. Needs Node 18+ and git (push rights for the results branch).
import { execFileSync, spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const E = process.env;
const KEY = E.RUNPOD_API_KEY || "";
const REPO = E.REPO || "MouseWurX/Lamplight";
const MAX_PODS = +(E.MAX_PODS || 3), FLOOR = +(E.FLOOR_USD || 10), MAXP = +(E.MAX_PRICE || 1.5);
// A week of tests on ~$31 (the owner, Dec 8): a default cap of $1.50, at most HARD_MIN (90) minutes a pod, cards at
// most MAX_PRICE ($1.50/h). A request may ask for more with "Standin-Cap:" and "Standin-MaxPrice:" (the RTX PRO cards).
const DEFAULT_CAP = +(E.DEFAULT_CAP || 1.5), HARD_MIN = +(E.HARD_MIN || 90);
// Lamplight 0453: a pod with its own cap on its own cards lives cap / (its real price + disk), not cap / MAX_PRICE.
const MAX_CAP = +(E.MAX_CAP || 4), DISK_H = +(E.DISK_USD_H ?? 0.015), MIN_MS = +(E.MIN_MS || 60000);
const lifeFor = (cap, price, disk = 90) => (price > 0 ? Math.floor(cap / (price + DISK_H * disk / 90) * 60) : 0);   // minutes, 0 = price unknown
// 0491: "Standin-Disk: <GB>" for a model bigger than the usual 90 GB, at most 300; 0458: RunPod caps a CPU pod's disk at 80
const diskOf = (req, cpu) => (cpu ? 80 : Math.min(Math.max(Math.floor(+req.disk) || 90, 90), 300));
const MAX_AGE_H = +(E.MAX_AGE_H || 6), POLL_S = +(E.POLL_S || 60), RETRY_MIN = +(E.RETRY_MIN ?? 0), REQUEUE_MIN = +(E.REQUEUE_MIN || 10);
// RTX 5090 and RTX 5080 (Blackwell like the desktop), then L40S (Ada, often free), then RTX PRO 5000 / 6000 Blackwell.
// The pod builds for the card it gets; the memory hold keeps 16 GB free on any of them; the desktop estimate uses that
// pod's own calibration rows. A name RunPod does not know just fails that call.
const GPUS = (E.GPU_TYPES || "NVIDIA GeForce RTX 5080,NVIDIA L40S,NVIDIA GeForce RTX 5090,NVIDIA RTX PRO 5000 Blackwell,NVIDIA RTX PRO 6000 Blackwell Server Edition,NVIDIA RTX PRO 6000 Blackwell Workstation Edition").split(",").map((s) => s.trim()).filter(Boolean);
const FREE_MIB = E.STANDIN_FREE_MIB || "15360";
const IMAGE = E.IMAGE || "nvidia/cuda:12.8.1-devel-ubuntu24.04";
// Lamplight 0360 card choice: "Standin-Card: a5000|3090, 4090, 5090, a40|a6000, none" asks one pod per comma group (at most
// 9), each the first free card of its |-alternatives, "none" a pod with no card (a CPU pod). Short names or RunPod's own
// gpu type ids. Such pods live as long as the cost cap pays at MAX_PRICE (no HARD_MIN), never go to npc, and run side by
// side (one sub-run per group: <run>c1, <run>c2, ...).
const CARD_ALIAS = { a5000: "NVIDIA RTX A5000", a6000: "NVIDIA RTX A6000", a40: "NVIDIA A40", a4000: "NVIDIA RTX A4000", l4: "NVIDIA L4",
  l40s: "NVIDIA L40S", l40: "NVIDIA L40", "3090": "NVIDIA GeForce RTX 3090", "4090": "NVIDIA GeForce RTX 4090", "4080": "NVIDIA GeForce RTX 4080",
  "5090": "NVIDIA GeForce RTX 5090", "5080": "NVIDIA GeForce RTX 5080", a100: "NVIDIA A100 80GB PCIe", h100: "NVIDIA H100 PCIe" };
const CPU_FLAVORS = (E.CPU_FLAVORS || "cpu5c:8,cpu3c:8").split(",").map((s) => s.trim()).filter(Boolean);
// Lamplight 0485: "a5000x2" = a pod with two of that card (x2 to x4), kept as "<RunPod id> x2" in the card list. Every price
// (the hourly limit, the life, the cap) is then for all its cards together. A dispatcher from before this takes the
// whole word as a card name, which RunPod does not know, so it rents nothing.
const cardCount = (c) => { const m = String(c).trim().match(/^(.*\S)\s*x([2-4])$/i); return m ? { name: m[1], count: +m[2] } : { name: String(c).trim(), count: 1 }; };
const cardId = (c) => { const { name, count } = cardCount(c); return cardName(name) + (count > 1 ? ` x${count}` : ""); };
const cardName = (c) => { const k = c.trim().toLowerCase().replace(/^(nvidia\s+)?(geforce\s+)?(rtx\s+)?/, ""); return CARD_ALIAS[k] || c.trim(); };
function expandCards(req) {
  const spec = String(req.card || "").trim();
  if (!spec) return [req];
  // a group may end in "@<USD>": that pod's own cost cap instead of Standin-Cap (e.g. "5090@3.5")
  const groups = spec.split(",").map((g) => { const m = g.match(/@\s*([0-9.]+)\s*$/); return { cap: m ? +m[1] : null, cards: g.replace(/@\s*[0-9.]*\s*$/, "").split("|").map((c) => c.trim()).filter(Boolean) }; })
    .filter((g) => g.cards.length).slice(0, 9);
  const one = (g) => (g.cap > 0 ? { cap: g.cap, cap_set: true } : {});
  if (groups.length === 1) return [{ ...req, cards: groups[0].cards, ...one(groups[0]) }];
  return groups.map((g, i) => ({ ...req, run: `${req.run}c${i + 1}`, cards: g.cards, ...one(g) }));
}
const HOME = path.resolve(E.STANDIN_HOME || "standin-dispatch");
const REST = E.REST_URL || "https://api.runpod.io/v2";                 // what the laptop's rental script uses (rest.runpod.io does not resolve there)                 // the *_URL overrides are for the offline test
const GQL = E.GQL_URL || "https://api.runpod.io/graphql";
const POD_URL = E.POD_URL || "https://{id}-8000.proxy.runpod.net";
const GIT_URL = E.GIT_URL || `https://github.com/${REPO}.git`;
const KIT = ["start.sh", "pod-bench.sh", "client.py", "summarize.py", "calibration.json", "vram-hold.cu", "readme-excerpt.txt"];

fs.mkdirSync(HOME, { recursive: true });
const LOG = path.join(HOME, "dispatch.log");
// The file first, then the screen. The child never writes to the console itself: a click in a Windows console window
// (QuickEdit) pauses every write to it until a key is pressed, and on Dec 8 that froze the tests for 90 minutes. Its lines
// go to the supervisor over IPC instead, which queues them if the screen is paused, so the work goes on.
const say = process.send ? (l) => { try { process.send(l); } catch { /* the supervisor is gone */ } } : (l) => console.log(l);
const log = (...a) => { const l = `${new Date().toISOString()} ${a.join(" ")}`; fs.appendFileSync(LOG, l + "\n"); say(l); };
if (!KEY) { log("RUNPOD_API_KEY is not set in this window: nothing to do."); process.exit(2); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const SELF = fileURLToPath(import.meta.url);
const SELF_BRANCH = E.SELF_BRANCH || "lamplight", RELOAD_MIN = +(E.RELOAD_MIN || 10);
const SELF_URL = E.SELF_URL || `https://raw.githubusercontent.com/${REPO}/${SELF_BRANCH}/lamplight/bench/standin/dispatch.mjs`;
const RELOAD = 75; // exit code: "I updated my file, start me again"
const hash = (t) => crypto.createHash("sha256").update(t.replace(/\r\n/g, "\n")).digest("hex").slice(0, 16);
// Windows: turn QuickEdit off for this console window, so a stray click cannot pause it (the console's input mode is shared
// by every process in the window, so a short PowerShell call in the same console can change it).
function quickEditOff() {
  if (process.platform !== "win32") return;
  const ps = 'Add-Type -Name Q -Namespace W -MemberDefinition \'[DllImport("kernel32.dll")] public static extern System.IntPtr GetStdHandle(int h); ' +
    '[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(System.IntPtr h, out uint m); ' +
    '[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(System.IntPtr h, uint m);\'; ' +
    '$h = [W.Q]::GetStdHandle(-10); $m = 0; if ([W.Q]::GetConsoleMode($h, [ref]$m)) { [void][W.Q]::SetConsoleMode($h, (($m -band (-bnot 0x40)) -bor 0x80)); "off" }';
  try {
    const out = execFileSync("powershell", ["-NoProfile", "-Command", ps], { stdio: ["inherit", "pipe", "ignore"], encoding: "utf8", timeout: 30000 });
    log(out.includes("off") ? "QuickEdit is off for this window (a click no longer pauses it)" : "could not turn QuickEdit off; a click in this window pauses only the screen, not the tests");
  } catch { log("could not turn QuickEdit off; a click in this window pauses only the screen, not the tests"); }
}
if (E.SELF_UPDATE !== "0" && E.STANDIN_CHILD !== "1") {
  // Ctrl+C and closing the window reach the child directly (same console), and it deletes its pods; this process only
  // waits for it. On Linux/macOS a SIGTERM is passed on.
  let child = null, lastReload = 0, stopped = false;
  quickEditOff();
  for (const sig of ["SIGINT", "SIGHUP", "SIGBREAK"]) process.on(sig, () => {});
  process.on("SIGTERM", () => { stopped = true; if (child && process.platform !== "win32") child.kill("SIGTERM"); });
  for (;;) {
    const t0 = Date.now();
    child = spawn(process.execPath, [SELF], { stdio: ["inherit", "inherit", "inherit", "ipc"], env: { ...E, STANDIN_CHILD: "1" } });
    child.on("message", (m) => console.log(String(m)));
    const code = await new Promise((r) => child.on("exit", (c) => r(c ?? 1)));
    if (code === RELOAD && !stopped) { lastReload = Date.now(); continue; }
    // exit 0 is a normal stop (Ctrl+C, closing, ONCE); a new copy that fails within 2 minutes goes back to the old one
    if (!stopped && code !== 0 && lastReload && Date.now() - t0 < 120000 && fs.existsSync(SELF + ".bak")) {
      const bad = fs.readFileSync(SELF, "utf8");
      fs.copyFileSync(SELF + ".bak", SELF); fs.writeFileSync(path.join(HOME, "bad-update.txt"), hash(bad));
      log(`the updated dispatcher stopped at once (exit ${code}); went back to the previous copy and will not load that one again`);
      lastReload = 0; continue;
    }
    process.exit(code);
  }
}
async function selfUpdate(peek = false) {
  const r = await fetch(SELF_URL, { signal: AbortSignal.timeout(30000) }).catch(() => null);
  if (!r || !r.ok) return false;
  const txt = await r.text(), cur = fs.readFileSync(SELF, "utf8");
  if (!txt.startsWith("// Lamplight stand-in dispatcher") || hash(txt) === hash(cur)) return false;
  const badFile = path.join(HOME, "bad-update.txt");
  if (fs.existsSync(badFile) && fs.readFileSync(badFile, "utf8").trim() === hash(txt)) return false;
  if (peek) return true;
  const tmp = SELF.replace(/\.mjs$/, "") + ".new.mjs";   // .mjs, so the check reads it as a module
  fs.writeFileSync(tmp, txt);
  try { execFileSync(process.execPath, ["--check", tmp], { stdio: "ignore" }); }
  catch { log("a newer dispatcher is on GitHub but does not parse; keeping this one"); fs.rmSync(tmp, { force: true }); return false; }
  fs.copyFileSync(SELF, SELF + ".bak"); fs.renameSync(tmp, SELF);
  log(`loaded the newer dispatcher from ${SELF_BRANCH} (${hash(txt)}); starting it again`);
  return true;
}
let nextSelfCheck = 0, nextLimitCheck = 0, draining = false;
// lamplight/bench/standin/budget-limit.txt on lamplight: "remaining_usd N". When its text changes, what is left to
// spend becomes at most N from that moment (never more than before). Anyone who can push can only make the tests spend less.
const LIMIT_URL = E.LIMIT_URL || SELF_URL.replace(/dispatch\.mjs$/, "budget-limit.txt");
async function applyLimit() {
  if (BUDGET === null) return;
  const r = await fetch(LIMIT_URL, { signal: AbortSignal.timeout(30000) }).catch(() => null);
  if (!r || !r.ok) return;
  const txt = await r.text(), h = hash(txt), mark = path.join(HOME, "limit-applied.txt");
  if (fs.existsSync(mark) && fs.readFileSync(mark, "utf8").trim() === h) return;
  fs.writeFileSync(mark, h);
  const m = txt.match(/^remaining_usd\s+([0-9.]+)/m); if (!m) return;
  const lim = +m[1], left = BUDGET - spent - held;
  if (lim < left) { BUDGET = +(spent + held + lim).toFixed(2); limited = true; addSpent(0); log(`budget limit from the repo: at most $${lim} more; budget now $${BUDGET} (spent $${spent.toFixed(2)}, held $${held.toFixed(2)})`); }
  else log(`budget limit from the repo ($${lim} more) is not lower than what is left ($${left.toFixed(2)}); unchanged`);
}
const git = (dir, ...a) => execFileSync("git", ["-C", dir, ...a], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 180000 });

async function rp(method, p, body) {
  try {
    const r = await fetch(REST + p, { method, headers: { Authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(60000) });
    return { s: r.status, j: await r.json().catch(() => null) };
  } catch (e) { return { s: 0, j: null, e: String(e) }; }
}
async function balance() {
  try {
    const r = await fetch(GQL, { method: "POST", headers: { Authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: JSON.stringify({ query: "query { myself { clientBalance currentSpendPerHr } }" }), signal: AbortSignal.timeout(30000) });
    const m = (await r.json()).data.myself; return { bal: +m.clientBalance, spend: +(m.currentSpendPerHr || 0) };
  } catch { return null; }
}

// 0453: a card's hourly price on a cloud before renting it (RunPod's GraphQL gpuTypes), null when it can't be read
async function priceOf(gpu, cloud) {
  try {
    const r = await fetch(GQL, { method: "POST", headers: { Authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: JSON.stringify({ query: `query { gpuTypes(input: {id: ${JSON.stringify(gpu)}}) { id securePrice communityPrice } }` }), signal: AbortSignal.timeout(30000) });
    const g = ((await r.json()).data.gpuTypes || [])[0]; const p = g ? +(cloud === "SECURE" ? g.securePrice : g.communityPrice) : NaN;
    return p > 0 ? p : null;
  } catch { return null; }
}

// the two branches, each in its own small local repo (depth 1)
function branchDir(name) {
  const d = path.join(HOME, name);
  if (!fs.existsSync(path.join(d, ".git"))) {
    fs.mkdirSync(d, { recursive: true }); git(d, "init", "-q"); git(d, "remote", "add", "origin", GIT_URL);
  }
  try { git(d, "fetch", "-q", "--depth", "1", "origin", name); git(d, "checkout", "-q", "-B", name, "FETCH_HEAD"); git(d, "reset", "-q", "--hard", "FETCH_HEAD"); return d; }
  catch { try { git(d, "checkout", "-q", "--orphan", name); } catch {} return d; }
}
function pushResults(folder, files, msg) {
  for (let i = 0; i < 5; i++) {
    try {
      branchDir("standin-results");
      const dir = path.join(HOME, "standin-results", folder); fs.mkdirSync(dir, { recursive: true });
      for (const [n, buf] of Object.entries(files)) fs.writeFileSync(path.join(dir, n), buf);
      git(path.join(HOME, "standin-results"), "add", "-A");
      git(path.join(HOME, "standin-results"), "-c", "user.name=lamplight-standin", "-c", "user.email=standin@localhost", "commit", "-qm", msg);
      git(path.join(HOME, "standin-results"), "push", "-q", "origin", "HEAD:standin-results");
      return true;
    } catch (e) { log("push failed, retrying:", String(e.stderr || e).split("\n")[0]); }
  }
  return false;
}

let BUDGET = E.STANDIN_BUDGET_USD ? +E.STANDIN_BUDGET_USD : null;
const spentFile = path.join(HOME, "spent.json");
const saved = fs.existsSync(spentFile) ? JSON.parse(fs.readFileSync(spentFile, "utf8")) : {};
let spent = +saved.usd || 0;
// a limit applied from the repo survives a restart (balance.txt clears it)
if (saved.limited && BUDGET !== null && +saved.budget < BUDGET) BUDGET = +saved.budget;
let limited = !!saved.limited;
let held = 0;
const addSpent = (usd) => { spent += usd; fs.writeFileSync(spentFile, JSON.stringify({ usd: +spent.toFixed(2), budget: BUDGET, limited })); };
const doneFile = path.join(HOME, "done.json");
const done = new Set(fs.existsSync(doneFile) ? JSON.parse(fs.readFileSync(doneFile, "utf8")) : []);
const saveDone = () => fs.writeFileSync(doneFile, JSON.stringify([...done]));
const running = new Map(); // run -> pod id
const waiting = new Map(); // run -> next try (ms), requests with no card free yet
const folders = new Map(); // run -> its results folder, kept across tries

const folderFor = (req) => folders.get(String(req.run)) || `runs/${new Date().toISOString().replace(/[-:]/g, "").slice(0, 13).replace("T", "-")}-${String(req.branch).replace(/\//g, "-")}-${String(req.ref).slice(0, 8)}-${req.run}`;
const reqs = new Map(); // run -> request, for the runs running or waiting
const badpod = new Map(); // run -> pods that restarted or never started the bench
const novk = new Map(); // run -> pods that had no NVIDIA Vulkan
const npcLeft = new Set(), npcLate = new Set();   // runs logged as left to npc / rented after waiting for npc
const NPC_WAIT_MIN = +(E.NPC_WAIT_MIN ?? 20);
// the same rule as npc-runner.mjs
function fitsNpc(req) {
  const w = String(req.where || "auto").toLowerCase();
  if (req.cards) return false;   // 0360: the request asked for its own cards
  if (w === "npc") return true;
  if (w === "cloud") return false;
  return !/(^|\s)(kit:|cuda-stack)/.test(String(req.runs || "")) && !(+req.max_price >= 2.7);
}
const npcKit = new Map();   // ref -> its pod-bench.sh knows STANDIN_HOST
async function kitKnowsNpc(ref) {
  if (!npcKit.has(ref)) {
    const r = await fetch(`${E.KIT_URL || `https://raw.githubusercontent.com/${REPO}`}/${ref}/lamplight/bench/standin/pod-bench.sh`, { signal: AbortSignal.timeout(30000) }).catch(() => null);
    if (!r || !r.ok) return false;   // not cached: asked again next pass
    npcKit.set(ref, /STANDIN_HOST/.test(await r.text()));
  }
  return npcKit.get(ref);
}
const held_ = new Set(); // runs held behind a test of the same commit (logged once)
// a request from a workflow without cap_set and with cap 4 took the old default: it gets the new one
const capAsked = (req) => req.cap_set === true || (req.cap_set === undefined && +req.cap > 0 && +req.cap !== 4);
// 0456: chosen cards with a cap of their own get one pod only: its cap is the whole spend, so no second pod on a retry
const onePod = (req) => !!req.cards && capAsked(req);
async function job(req) {
  const asked = capAsked(req);
  const run = String(req.run), cap = Math.min(Math.max(asked ? +req.cap : DEFAULT_CAP, 0.5), MAX_CAP);
  const maxp = Math.max(MAXP, Math.min(+req.max_price || 0, 3));
  const capMin = req.cards ? Math.floor(cap / maxp * 60) : Math.min(Math.floor(cap / maxp * 60), HARD_MIN);   // 0360: no HARD_MIN for chosen cards
  // 0453: chosen cards with a cap of their own (Standin-Card "@<USD>" or Standin-Cap) live by the card's real price
  const byPrice = !!req.cards && asked;
  const folder = folderFor(req);
  folders.set(run, folder);
  const b = await balance();
  if (b) {
    const after = b.bal - cap - b.spend * capMin / 60;   // 0453: as before (other pods' spend over cap / MAX_PRICE)
    log(`run ${run} (${req.branch} ${String(req.ref).slice(0, 8)}): balance $${b.bal.toFixed(2)}, running $${b.spend.toFixed(2)}/h, cap $${cap} -> worst case $${after.toFixed(2)}`);
    if (after < FLOOR) { pushResults(folder, { "summary.txt": `not run: renting could take the balance under $${FLOOR}\n` }, `stand-in ${run}: not run (floor)`); return; }
  } else if (BUDGET !== null) {
    log(`run ${run} (${req.branch} ${String(req.ref).slice(0, 8)}): budget $${BUDGET}, spent $${spent.toFixed(2)}, held for running tests $${held.toFixed(2)}, cap $${cap}`);
    if (spent + held + cap > BUDGET) { log(`run ${run}: not run, budget used up`); pushResults(folder, { "summary.txt": `not run: the test budget is used up ($${spent.toFixed(2)} of $${BUDGET}); the owner sets a new one\n` }, `stand-in ${run}: not run (budget)`); return; }
  } else {
    log(`run ${run}: cannot read the RunPod balance and no STANDIN_BUDGET_USD; not renting`);
    pushResults(folder, { "summary.txt": "not run: the RunPod balance could not be read and no budget is set\n" }, `stand-in ${run}: not run`); return;
  }
  held += cap;
  try { return await rent(req, run, cap, capMin, folder, maxp, byPrice); }
  finally { held -= cap; }
}
async function rent(req, run, cap, capMin, folder, maxp = MAXP, byPrice = false) {
  const raw = `${E.KIT_URL || `https://raw.githubusercontent.com/${REPO}`}/${req.ref}/lamplight/bench/standin`;
  const start = "apt-get update -qq && apt-get install -y -qq curl unzip python3 >/dev/null 2>&1; mkdir -p /workspace/kit && cd /workspace/kit && " +
    KIT.map((f) => `curl -fsSL --retry 4 ${raw}/${f} -o ${f}`).join(" && ") + " && bash start.sh; sleep infinity";
  const env = { NVIDIA_DRIVER_CAPABILITIES: "all", CAP_MIN: String(capMin), REPO, LAMPLIGHT_REF: req.ref, STANDIN_FREE_MIB: FREE_MIB };
  if (req.runs) env.RUNS_LIST = req.runs;
  if (req.rows) env.EXTRA_ROWS = req.rows;
  // Try every card type on both clouds (every 3 minutes for RETRY_MIN minutes, 0 = one round). When none is free the
  // request stays queued: the main loop tries it again every REQUEUE_MIN minutes until it is MAX_AGE_H old.
  // The real RunPod answer goes into the summary, so a thread can see why it got no card.
  let pod = null, why = "", last = "", nocard = false, podLife = capMin, podListed = null, podCards = 1;
  // A branch whose kit predates the L40S fallback (PR 87) builds CUDA for sm_120 only, so on an L40S (sm_89) every CUDA
  // row fails with "no kernel image" (Dec 8, run 47986544545). Such a branch gets Blackwell cards only.
  const kit = await fetch(`${raw}/pod-bench.sh`, { signal: AbortSignal.timeout(30000) }).then((r) => (r.ok ? r.text() : "")).catch(() => "");
  const anyArch = /compute_cap/.test(kit) && /CARCH/.test(kit);
  if (!anyArch) log(`run ${run}: its kit builds for Blackwell only (merge lamplight for the L40S); Blackwell cards only`);
  let cards = GPUS.filter((g) => (maxp >= 2.7 || !/RTX PRO/.test(g)) && (anyArch || /RTX (50|PRO)/.test(g)));
  if (req.cards) {   // 0360: the request's own cards, in its order; "none" = a pod with no card
    cards = req.cards.flatMap((c) => (/^(none|cpu)$/i.test(c) ? CPU_FLAVORS.map((f) => `cpu:${f}`) : /^cpu:/i.test(c) ? [c] : [cardId(c)]));
    log(`run ${run}: cards asked: ${cards.join(" / ")}`);
  }
  const until = Date.now() + RETRY_MIN * 60000;
  rent: for (let attempt = 1; ; attempt++) {
    // 0455: a request's own cards are tried card first, each on both clouds (secure, then community), so its first card
    // wins over the second on either cloud; the stock card list keeps cloud first (every secure card, then community)
    const tries = req.cards ? cards.flatMap((g) => ["SECURE", "COMMUNITY"].map((c) => [c, g])) : ["SECURE", "COMMUNITY"].flatMap((c) => cards.map((g) => [c, g]));
    for (const [cloud, gpu] of tries) {
      {   // the v2 API takes one card type a call; RTX PRO cards cost $2.69/h
        const cpu = /^cpu:/.test(gpu) ? gpu.split(":") : null;   // 0360: cpu:<flavor>:<vcpus>
        // 0453: the pod is told its life from the card's listed price (it stops itself at CAP_MIN + 5 if this dispatcher
        // is gone); no listed price (a CPU pod, or the lookup failed) = the old life, cap / MAX_PRICE
        const { name: gpuId, count } = cpu ? { name: gpu, count: 1 } : cardCount(gpu);   // 0485
        const listed1 = !cpu && (byPrice || count > 1) ? await priceOf(gpuId, cloud) : null;   // RunPod lists the price of one card
        const listed = listed1 ? listed1 * count : null;
        if (count > 1 && !listed) { last = `${cloud} ${gpu}: no listed price`; log(`run ${run}: try ${attempt}: ${last}; skipped (several cards need one)`); continue; }
        if (listed && listed > maxp) { last = `${cloud} ${gpu}: listed at $${listed}/h, over $${maxp}`; log(`run ${run}: try ${attempt}: ${last}; skipped`); continue; }
        podLife = byPrice && listed ? lifeFor(cap, listed, diskOf(req, cpu)) : capMin; podListed = listed;
        env.CAP_MIN = String(podLife);
        const r = await rp("POST", "/pods", { name: `lamplight-standin-${run}`, image: IMAGE, cloud, ...(cpu ? { cpu: { id: cpu[1], vcpuCount: +(cpu[2] || 8) } } : { gpu: { id: gpuId, count } }), disk: diskOf(req, cpu),
          ports: ["8000/http"], entrypoint: ["/bin/bash", "-c"], cmd: [start], env });
        if (r.s === 200 || r.s === 201) { pod = r.j; podCards = count; break rent; }
        last = `${cloud} ${gpu}: HTTP ${r.s} ${JSON.stringify(r.j || r.e || "").slice(0, 300)}`;
        log(`run ${run}: try ${attempt}: ${last}`);
        if (r.s === 0) { why = `the RunPod API could not be reached (${last})`; break rent; }
        if ([401, 402, 403].includes(r.s)) { why = `RunPod refused the request (${last}): the key or the account`; break rent; }
      }
    }
    if (Date.now() >= until) { why = `no card free on RunPod (last answer: ${last})`; nocard = true; break; }
    await sleep(180000);
  }
  if (!pod && nocard) {
    log(`run ${run}: no card free; stays queued, next try in ${REQUEUE_MIN} min`);
    if (!waiting.has(run)) pushResults(folder, { "summary.txt": `waiting: no card free on RunPod yet; trying again every ${REQUEUE_MIN} min until the request is ${MAX_AGE_H} h old (last answer: ${last})\n` }, `stand-in ${run}: waiting for a card`);
    waiting.set(run, Date.now() + REQUEUE_MIN * 60000);
    return "nocard";
  }
  waiting.delete(run);
  if (!pod) { pushResults(folder, { "summary.txt": `not run: ${why}\n` }, `stand-in ${run}: not run`); return; }
  const id = pod.id, said = +((pod.cost && pod.cost.perHour) ?? (typeof pod.cost === "number" ? pod.cost : null) ?? pod.costPerHr ?? pod.adjustedCostPerHr ?? 0), t0 = Date.now();
  // 0485: with several cards, a price well under the listed total (or none) could be one card's: count the listed total
  const price = podCards > 1 && podListed && !(said > podListed * 0.75) ? podListed : said;
  running.set(run, id);
  // 0453: the dispatcher's own stop: the real price when RunPod says it, never past what the pod was told; unknown = old life
  const life = byPrice && price > 0 ? Math.min(lifeFor(cap, price, diskOf(req)), podLife) : capMin;
  log(`run ${run}: pod ${id} at $${price}/h, life at most ${life} min${byPrice ? ` (cap $${cap} / ($${price || "?"} + $${DISK_H} disk) per hour)` : ""}`);
  pushResults(folder, { "CLAIMED": `pod ${id} at $${price}/h, started ${new Date().toISOString()}\n` }, `stand-in ${run}: started`);
  const files = {}; let again = false;
  try {
    if (byPrice && podListed && price > podListed * 1.25 + 0.01) { log(`run ${run}: real price $${price}/h is over the listed $${podListed}/h, deleting`); files["summary.txt"] = `not run: the pod cost $${price}/h, more than the $${podListed}/h listed when it was asked for\n`; return; }
    if (price > maxp) { log(`run ${run}: price over $${maxp}/h, deleting`); files["summary.txt"] = `not run: the pod cost $${price}/h, over the $${maxp} limit (a request may raise it with Standin-MaxPrice)\n`; return; }
    const base = POD_URL.replace("{id}", id);
    let seen = "", lastStatus = Date.now();
    for (;;) {
      const el = (Date.now() - t0) / MIN_MS;
      if (el > life + 2) { log(`run ${run}: cost cap reached`); break; }
      const s = await fetch(base + "/STATUS", { signal: AbortSignal.timeout(20000) }).catch(() => null);
      if (s && s.ok) {
        lastStatus = Date.now(); const t = await s.text();
        // STATUS that starts again from "booting" means the pod's container restarted (e.g. out of memory): its work so far
        // is gone and it would only start over. Stop and rent another (Dec 8, run 48132382664 burned 62 min this way).
        if (seen && !t.startsWith(seen) && /^booting/.test(t)) { log(`run ${run}: the pod restarted mid-run; renting another`); files["summary.txt"] = "retry-pod: the pod restarted mid-run (likely out of memory)\n"; break; }
        if (t !== seen) {
          const nw = t.startsWith(seen) ? t.slice(seen.length) : t; for (const l of nw.split("\n").filter(Boolean)) log(`run ${run} [${el.toFixed(1)} min] ${l}`); seen = t;
          // live results (owner's rule): push the status and the summary so far at every new step
          const live = { STATUS: t };
          for (const f of ["summary.txt", "summary.json"]) {
            const r = await fetch(`${base}/${f}`, { signal: AbortSignal.timeout(30000) }).catch(() => null);
            if (r && r.ok) live[f] = Buffer.from(await r.arrayBuffer());
          }
          pushResults(folder, live, `stand-in ${run}: ${nw.trim().split("\n").pop()}`);
        }
        const dn = await fetch(base + "/DONE", { signal: AbortSignal.timeout(20000) }).catch(() => null);
        if (dn && dn.ok) break;
      } else if (Date.now() - lastStatus > 25 * 60000) { log(`run ${run}: no status for 25 min`); files["summary.txt"] = "retry-pod: the pod never started the bench (no status for 25 minutes)\n"; break; }
      await sleep(+(E.STEP_MS || 30000));
    }
    for (const f of ["summary.txt", "summary.json", "STATUS", "out.tgz"]) {
      if (f === "summary.txt" && files[f]) continue;   // already says why it stopped
      const r = await fetch(`${base}/${f}`, { signal: AbortSignal.timeout(300000) }).catch(() => null);
      if (r && r.ok) {
        const buf = Buffer.from(await r.arrayBuffer());
        if (f === "out.tgz") { const p = path.join(HOME, "logs", `${run}-out.tgz`); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, buf); if (buf.length < 50e6) files[f] = buf; }
        else files[f] = buf;
      }
    }
  } finally {
    await del(id);
    running.delete(run);
    const mins = (Date.now() - t0) / 60000;
    addSpent(Math.min(cap, mins / 60 * price + 0.05));
    files["pod.txt"] = `pod ${id}\nprice ${price}\nminutes ${mins.toFixed(1)}\nspent_usd_about ${(mins / 60 * price).toFixed(2)}\n`;
    if (!files["summary.txt"]) files["summary.txt"] = "no summary: see STATUS\n";
    // a pod stopped by the cost cap or lost before its end still has a "RUNNING (so far ...)" summary: say what happened
    files["summary.txt"] = String(files["summary.txt"]).replace(/^Lamplight stand-in bench: RUNNING \(so far [^)]*\)/,
      "Lamplight stand-in bench: CHECK - stopped before the end (cost cap or the pod stopped answering); results so far below");
    if (String(files["summary.txt"]).startsWith("retry-pod:")) {   // a bad pod: one more try on another
      const n = (badpod.get(run) || 0) + 1; badpod.set(run, n);
      if (n <= 1 && !onePod(req)) { again = true; waiting.set(run, Date.now()); log(`run ${run}: ${String(files["summary.txt"]).slice(10).trim()}; renting another (try 2 of 2)`); }
      files["summary.txt"] = n <= 1 && !onePod(req) ? `waiting: ${String(files["summary.txt"]).slice(10).trim()}; trying once more on another pod\n` : `Lamplight stand-in bench: CHECK - ${String(files["summary.txt"]).slice(10).trim()}${onePod(req) ? " (own cap: one pod only, 0456)" : ", twice"}; nothing was run\n`;
    }
    if (String(files["summary.txt"]).startsWith("retry:")) {
      const n = (novk.get(run) || 0) + 1; novk.set(run, n);
      if (n <= 2 && !onePod(req)) { again = true; waiting.set(run, Date.now()); log(`run ${run}: no NVIDIA Vulkan on that pod; renting another (try ${n + 1} of 3)`); }
      else files["summary.txt"] = `Lamplight stand-in bench: CHECK - no NVIDIA Vulkan on ${onePod(req) ? "the pod (own cap: one pod only, 0456)" : "3 pods in a row"}; nothing was run\n`;
    }
    pushResults(folder, files, `stand-in results: ${req.branch} ${String(req.ref).slice(0, 8)} (run ${run})`);
    log(`run ${run}: done, about ${mins.toFixed(0)} min, $${(mins / 60 * price).toFixed(2)}; results in ${folder}`);
  }
  return again ? "nocard" : undefined;
}
const podOf = (f) => (fs.existsSync(f) ? (fs.readFileSync(f, "utf8").match(/pod (\w+)/) || [])[1] : undefined);
// A folder whose run started (CLAIMED) but never got its final push for that pod (pod.txt with the same pod) was cut off.
function cutOff(dir, first) {
  const claimed = podOf(path.join(dir, "CLAIMED")), ended = podOf(path.join(dir, "pod.txt"));
  if (!claimed || (ended && ended === claimed)) return false;
  return first === "" || first.includes(": RUNNING");
}
// A pod that an earlier dispatcher started and never saw end (crash, reload, closed window) may still be up and billing:
// delete it. Checked once per pod a dispatcher's life.
const swept = new Set();
async function sweep(run, claimed, ended) {
  if (!claimed || claimed === ended || swept.has(claimed)) return;
  swept.add(claimed);
  const g = await rp("GET", `/pods/${claimed}`);
  if (g.s === 200 && g.j && g.j.desiredStatus && g.j.desiredStatus !== "TERMINATED") { log(`run ${run}: its pod ${claimed} from an earlier dispatcher is still up; deleting it`); await del(claimed); }
}
async function del(id) {
  for (let i = 0; i < 6; i++) {
    const r = await rp("DELETE", `/pods/${id}`);
    const g = await rp("GET", `/pods/${id}`);
    if (g.s === 404 || g.s === 400 || (g.j && g.j.desiredStatus === "TERMINATED")) { log(`pod ${id} deleted`); return true; }
    await sleep(10000 * (i + 1));
  }
  log(`!!! pod ${id} may still be running: delete it at runpod.io/console/pods`); return false;
}
let stopping = false;
async function stopAll() {
  if (stopping) return; stopping = true;
  log("stopping: deleting every pod this dispatcher started");
  await Promise.all([...running.values()].filter(Boolean).map(del)); process.exit(0);
}
process.on("SIGINT", stopAll); process.on("SIGTERM", stopAll); process.on("SIGHUP", stopAll);

if (!process.send) quickEditOff();   // no supervisor (SELF_UPDATE=0): this process owns the window
log(`dispatcher up (${hash(fs.readFileSync(SELF, "utf8"))}${E.SELF_UPDATE !== "0" ? `, updates itself from ${SELF_BRANCH}` : ""}): ${REPO}, up to ${MAX_PODS} pods, floor $${FLOOR}${BUDGET !== null ? `, budget $${BUDGET} (spent $${spent.toFixed(2)})` : ""}, ${GPUS.join("/")}, ${FREE_MIB} MiB free on the card`);
for (;;) {
  if (Date.now() >= nextLimitCheck) { nextLimitCheck = Date.now() + RELOAD_MIN * 60000; await applyLimit(); }
  // between runs only: no pod running and no rental being started
  // A newer copy loads when no pod runs. While pods run it waits for them and starts no new test (at most one pod's life,
  // HARD_MIN), so a fix never waits behind a busy queue (Dec 8: a busy night kept an old copy, and its bug, for hours).
  if (E.STANDIN_CHILD === "1" && (draining || Date.now() >= nextSelfCheck)) {
    nextSelfCheck = Date.now() + RELOAD_MIN * 60000;
    if (running.size === 0) { if (await selfUpdate()) process.exit(RELOAD); draining = false; }
    else if (!draining && await selfUpdate(true)) { draining = true; log(`a newer dispatcher is on ${SELF_BRANCH}: no new tests until the ${running.size} running end, then it loads`); }
  }
  // a new balance from the owner: put the number in standin-dispatch/balance.txt and the budget becomes balance - floor
  // with nothing spent yet (no restart needed); the file is renamed balance.used.txt once read
  const balFile = path.join(HOME, "balance.txt");
  if (fs.existsSync(balFile)) {
    const nb = parseFloat(fs.readFileSync(balFile, "utf8").replace(/[^0-9.]/g, ""));
    if (nb > 0) { BUDGET = +(nb - FLOOR).toFixed(2); spent = 0; limited = false; addSpent(0); log(`new balance $${nb}: budget now $${BUDGET}, spent reset to $0`); }
    else log("balance.txt has no number in it; ignored");
    fs.renameSync(balFile, path.join(HOME, "balance.used.txt"));
  }
  const q = branchDir("standin-queue");
  if (q && fs.existsSync(path.join(q, "requests"))) {
    const resDir = branchDir("standin-results");
    const have = resDir && fs.existsSync(path.join(resDir, "runs")) ? fs.readdirSync(path.join(resDir, "runs")).join(" ") : "";
    const all = fs.readdirSync(path.join(q, "requests")).filter((f) => f.endsWith(".json")).sort()
      .map((f) => { try { return JSON.parse(fs.readFileSync(path.join(q, "requests", f), "utf8")); } catch { return null; } }).filter(Boolean).flatMap(expandCards);
    for (const req of all) {
      const run = String(req.run);
      if (running.has(run) || (waiting.has(run) && waiting.get(run) > Date.now())) continue;
      if (!waiting.has(run) && !running.has(run)) {
        const mine = have.split(" ").find((d) => d.endsWith(`-${run}`));
        const sum = mine ? path.join(resDir, "runs", mine, "summary.txt") : "";
        const first = sum && fs.existsSync(sum) ? fs.readFileSync(sum, "utf8").split("\n")[0] : "";
        if (first.startsWith("waiting:") || first.startsWith("retry:")) { folders.set(run, `runs/${mine}`); waiting.set(run, 0); }
        // a run that still says RUNNING is not this dispatcher's (its runs are in `running`): the window was closed mid-run.
        // Run it again (its old pod was deleted on close, or deletes itself at its cap).
        // pod.txt is written only by the final push: a folder with it ended (cap, timeout), it was not cut off, unless
        // CLAIMED names a later pod (a rerun). A run cut off while building has no summary yet, only CLAIMED (Dec 8,
        // 48033481417). Its pod may still be up and billing (a crash or reload leaves it), so it is deleted first.
        else if (mine && cutOff(path.join(resDir, "runs", mine), first)) {
          const claimed = podOf(path.join(resDir, "runs", mine, "CLAIMED"));
          await sweep(run, claimed);
          const again = fs.existsSync(path.join(resDir, "runs", mine, "cut-off.txt"));   // one rerun at most
          if (again || onePod(req) || (req.queued && (Date.now() - Date.parse(req.queued)) / 3600e3 >= MAX_AGE_H)) {
            done.add(run); saveDone();
            pushResults(`runs/${mine}`, { "summary.txt": `CHECK - cut off mid-run when the dispatcher stopped${again ? " twice" : onePod(req) ? " (own cap: one pod only, 0456)" : `, and the request is over ${MAX_AGE_H} h old`}; push Standin: go again to rerun\n` }, `stand-in ${run}: cut off, not run again`);
            continue;
          }
          folders.set(run, `runs/${mine}`); waiting.set(run, 0); done.delete(run);
          log(`run ${run}: was cut off mid-run (the dispatcher restarted); running it again`);
          pushResults(`runs/${mine}`, { "summary.txt": "waiting: the first try was cut off when the dispatcher stopped; running it again\n", "cut-off.txt": `pod ${claimed || "?"} cut off, noticed ${new Date().toISOString()}\n` }, `stand-in ${run}: cut off, running again`);
        }
        else if (mine) await sweep(run, podOf(path.join(resDir, "runs", mine, "CLAIMED")), podOf(path.join(resDir, "runs", mine, "pod.txt")));
      }
      if (!waiting.has(run) && (done.has(run) || have.includes(`-${run}`))) continue;
      if (waiting.has(run)) reqs.set(run, req);
      const age = req.queued ? (Date.now() - Date.parse(req.queued)) / 3600e3 : 0;
      if (age > MAX_AGE_H) { if (waiting.has(run)) { waiting.delete(run); pushResults(folders.get(run) || `runs/expired-${run}`, { "summary.txt": `not run: no card free on RunPod for ${MAX_AGE_H} h\n` }, `stand-in ${run}: gave up`); } done.add(run); saveDone(); continue; }
      // Batching (the owner, Dec 7; pruning Dec 8): one test at a time per commit, and one live request per branch: a newer
      // commit on the branch (queued, running or finished) replaces a test not started yet. Requests older than MAX_AGE_H (6) drop.
      const key = (o) => `${o.runs || ""}|${o.rows || ""}`;
      if (/^(lamplight|lamplight-next|master|main)$/.test(String(req.branch)) && !req.cap_set) {   // a "Standin: go" carried in by a merge
        done.add(run); saveDone(); log(`run ${run}: on shared branch ${req.branch} from a merge; not run`);
        pushResults(folderFor(req), { "summary.txt": `not run: a "Standin: go" line carried into ${req.branch} by a merge; push it on a thread branch to test\n` }, `stand-in ${run}: shared branch`);
        continue;
      }
      const newer = all.find((o) => o !== req && o.branch === req.branch && o.ref !== req.ref && String(o.queued) > String(req.queued));
      if (newer) {   // not started yet (a running test is skipped above)
        waiting.delete(run); done.add(run); saveDone();
        log(`run ${run}: replaced by run ${newer.run} (newer commit ${String(newer.ref).slice(0, 8)} on ${req.branch})`);
        pushResults(folderFor(req), { "summary.txt": `not run: replaced by run ${newer.run}, a newer commit (${String(newer.ref).slice(0, 8)}) on the same branch\n` }, `stand-in ${run}: replaced`);
        continue;
      }
      const busy = [...running.keys(), ...waiting.keys()].filter((r) => r !== run && reqs.has(r)).map((r) => reqs.get(r));
      const twin = busy.find((o) => o.ref === req.ref && String(o.run).replace(/c\d$/, "") !== String(req.run).replace(/c\d$/, ""));   // 0360: card siblings run side by side
      if (twin && key(twin) === key(req)) {
        done.add(run); saveDone();
        log(`run ${run}: same commit and tests as run ${twin.run}, which is already running or waiting`);
        pushResults(folderFor(req), { "summary.txt": `not run: the same commit and tests as run ${twin.run}; its results are the answer\n` }, `stand-in ${run}: same as ${twin.run}`);
        continue;
      }
      if (twin) { if (!held_.has(run)) { held_.add(run); log(`run ${run}: held until run ${twin.run} (same commit) ends`); } continue; }
      // npc first (the owner, Dec 8): a request that fits the 16 GB desktop is left to npc-runner.mjs, which claims it
      // within minutes. Rented only when npc has not taken it after NPC_WAIT_MIN (the runner is off), never for
      // "Standin-Where: npc". Kits from before npc runs (no STANDIN_HOST) rent at once.
      if (NPC_WAIT_MIN > 0 && fitsNpc(req) && await kitKnowsNpc(req.ref)) {
        const mins = req.queued ? (Date.now() - Date.parse(req.queued)) / 60000 : 0;
        if (String(req.where) === "npc" || mins < NPC_WAIT_MIN) { if (!npcLeft.has(run)) { npcLeft.add(run); log(`run ${run}: fits npc; left to npc's job queue${String(req.where) === "npc" ? "" : ` (rented if npc has not taken it in ${NPC_WAIT_MIN} min)`}`); } continue; }
        if (!npcLate.has(run)) { npcLate.add(run); log(`run ${run}: npc did not take it in ${NPC_WAIT_MIN} min; renting`); }
      }
      if (draining || running.size >= MAX_PODS) break;
      reqs.set(run, req); done.add(run); saveDone(); running.set(run, null);   // counts as busy from now, the pod id comes later
      job(req).then((r) => { if (r === "nocard") { done.delete(run); saveDone(); } }).catch((e) => log(`run ${run}: error ${e}`)).finally(() => running.delete(run));
    }
  }
  if (E.ONCE === "1") { while (running.size) await sleep(10000); process.exit(0); }
  await sleep(POLL_S * 1000);
}
