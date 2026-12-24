// Lamplight 0453/0455/0456 test: how long the stand-in dispatcher lets a pod live, run offline against a pretend RunPod.
// The real dispatch.mjs runs once (ONCE=1) on a local git origin with one queued request, with its RunPod calls sent to
// a local server. One "minute" is MIN_MS (200 ms) so the caps end in seconds. The pretend pods never say DONE, so every
// pod must be deleted by the dispatcher's own cost cap.
//   node lamplight/tests/standin-life.mjs <checkout>
// Checks: a pod with its own cap on its own cards lives cap / (listed price + disk) and is told so (CAP_MIN); a card
// listed over $1.50/h is skipped before renting; no listed price (a CPU pod, or the lookup fails) = the old cap / $1.50;
// a card request without its own cap keeps the old life; a request's own cards go card first, then cloud (0455); a cap over $4 is cut to $4; every pod is deleted at its cap;
// 0485: a two-card pod is skipped, told its life and stopped by the price of both cards, also when RunPod's answer names
// one card's price; a two-card pod left up by an earlier dispatcher is deleted and not run again; one-card asks are as before;
// an own-cap pod that restarts mid-run gets no second pod (0456); a CPU pod asks for at most 80 GB disk (0458).
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs"; import http from "node:http"; import os from "node:os"; import path from "node:path";
const root = path.resolve(process.argv[2] || ".");
const disp = path.join(root, "lamplight/bench/standin/dispatch.mjs");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "standin-life-"));
const git = (d, ...a) => execFileSync("git", ["-C", d, "-c", "user.name=t", "-c", "user.email=t@localhost", ...a], { encoding: "utf8" });
let fails = 0; const check = (n, ok, why = "") => { console.log((ok ? "PASS " : "FAIL ") + n + (ok ? "" : ` (${why})`)); fails += !ok; };

// the origin: standin-queue with one request (four card groups), standin-results empty
const origin = path.join(tmp, "origin.git"); execFileSync("git", ["init", "-q", "--bare", origin]);
const work = path.join(tmp, "work"); fs.mkdirSync(work); git(work, "init", "-q"); git(work, "remote", "add", "origin", origin);
git(work, "checkout", "-q", "--orphan", "standin-results"); fs.writeFileSync(path.join(work, "README"), "results\n");
const orphan = path.join(work, "runs", "2026-12-24-orphan-abc12345-78"); fs.mkdirSync(orphan, { recursive: true });   // 0485
fs.writeFileSync(path.join(orphan, "CLAIMED"), "pod orphan78 at $0.54/h, started\n"); fs.writeFileSync(path.join(orphan, "summary.txt"), "Lamplight stand-in bench: RUNNING (so far 1 row)\n");
git(work, "add", "-A"); git(work, "commit", "-qm", "results"); git(work, "push", "-q", "origin", "standin-results");
git(work, "checkout", "-q", "--orphan", "standin-queue"); git(work, "rm", "-q", "-rf", "."); fs.mkdirSync(path.join(work, "requests"));
const req = { run: "77", branch: "claude/life-test", ref: "abc12345", runs: "kit:pinned", queued: new Date().toISOString(),
  card: "3090|a5000@0.5, none@0.5, a40|a6000@0.5, 4090, l4@9, l40x2|l4x2|a4000x2@0.5, a6000x2@0.5, l40sx2@0.5" };
fs.writeFileSync(path.join(work, "requests", "77.json"), JSON.stringify(req));
fs.writeFileSync(path.join(work, "requests", "78.json"), JSON.stringify({ ...req, run: "78", branch: "claude/orphan-test", card: "a5000x2@0.5" })); git(work, "add", "-A"); git(work, "commit", "-qm", "q"); git(work, "push", "-q", "origin", "standin-queue");

// the pretend RunPod: listed prices, real prices, pods that never finish
const listed = { "NVIDIA GeForce RTX 3090": 2.0, "NVIDIA RTX A5000": 1.0, "NVIDIA GeForce RTX 4090": 0.7, "NVIDIA L4": 1.4, "NVIDIA RTX A6000": 0.49, "NVIDIA RTX A4000": 0.25 };   // A40: lookup fails
const real = { "NVIDIA RTX A5000": 1.0, "NVIDIA A40": 0.44, "NVIDIA GeForce RTX 4090": 0.7, "NVIDIA L4": 1.4, cpu: 0.2, "NVIDIA RTX A4000": 0.25, "NVIDIA RTX A6000": 0.49 };   // one card's
const pods = new Map([["orphan78", { card: "NVIDIA RTX A5000", count: 2, name: "orphan", t0: Date.now(), deleted: null }]]); let n = 0; const asked = [];
const cpuPods = () => [...pods.values()].filter((p) => p.card === "cpu").length;
const srv = http.createServer((q, r) => {
  let body = ""; q.on("data", (d) => (body += d)); q.on("end", () => {
    const send = (code, o) => { r.writeHead(code, { "content-type": "application/json" }); r.end(typeof o === "string" ? o : JSON.stringify(o)); };
    if (q.url === "/graphql") {
      const s = JSON.parse(body).query;
      if (/clientBalance/.test(s)) return send(200, { data: { myself: { clientBalance: 470, currentSpendPerHr: 0 } } });
      const id = (s.match(/id: "([^"]+)"/) || [])[1];
      if (id === "NVIDIA A40") return send(200, { errors: [{ message: "nope" }] });
      return send(200, { data: { gpuTypes: listed[id] ? [{ id, securePrice: listed[id], communityPrice: listed[id] }] : [] } });
    }
    if (q.method === "POST" && q.url === "/v2/pods") {
      const b = JSON.parse(body), card = b.gpu ? b.gpu.id : "cpu"; asked.push(`${b.cloud} ${card}${b.gpu && b.gpu.count !== 1 ? ` x${b.gpu.count}` : ""}`);
      if (card === "cpu" && b.disk > 80) return send(400, { detail: "Container Disk must be less than or equal to 80" });   // 0458: as RunPod
      if (card === "NVIDIA A40" && b.cloud === "SECURE") return send(500, { error: "no stock" });   // 0455: only on community
      const id = `pod${++n}`; pods.set(id, { card, count: b.gpu ? b.gpu.count : 0, cloud: b.cloud, cap_min: +b.env.CAP_MIN, name: b.name, t0: Date.now(), deleted: null });
      return send(201, { id, cost: { perHour: (real[card] ?? 0.5) * (card === "NVIDIA RTX A6000" ? 1 : b.gpu ? b.gpu.count : 1) } });
    }
    const m = q.url.match(/^\/v2\/pods\/(\w+)$/);
    if (m) { const p = pods.get(m[1]); if (q.method === "DELETE") { if (p && !p.deleted) p.deleted = Date.now(); return send(200, {}); }
      return send(200, { desiredStatus: p && p.deleted ? "TERMINATED" : "RUNNING" }); }
    const st = q.url.match(/^\/pod\/(\w+)\/STATUS$/);
    if (st) { const p = pods.get(st[1]); p.polls = (p.polls || 0) + 1;   // 0456: the first CPU pod restarts mid-run
      if (p.card === "cpu" && p.polls > 4 && cpuPods() === 1) return send(200, "booting 00:00\n");
      return send(200, "booting 00:00\nrunning 00:01\n"); }
    if (/\/pod-bench\.sh$/.test(q.url)) return send(200, "compute_cap CARCH");
    return send(404, "no");
  });
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const base = `http://127.0.0.1:${srv.address().port}`;
const MIN_MS = 200;
const env = { ...process.env, RUNPOD_API_KEY: "test", REST_URL: `${base}/v2`, GQL_URL: `${base}/graphql`, POD_URL: `${base}/pod/{id}`,
  KIT_URL: `${base}/kit`, LIMIT_URL: `${base}/limit`, GIT_URL: origin, STANDIN_HOME: path.join(tmp, "home"), SELF_UPDATE: "0", ONCE: "1",
  POLL_S: "1", STEP_MS: "100", MIN_MS: String(MIN_MS), NPC_WAIT_MIN: "0", MAX_PODS: "9", CPU_FLAVORS: "cpu5c:8" };
const t0 = Date.now();
const kid = spawn(process.execPath, [disp], { env, stdio: ["ignore", "pipe", "pipe"] });
let out = ""; kid.stdout.on("data", (d) => (out += d)); kid.stderr.on("data", (d) => (out += d));
const killer = setTimeout(() => kid.kill("SIGKILL"), 120000);
const code = await new Promise((ok) => kid.on("exit", ok)); clearTimeout(killer); srv.close();
fs.writeFileSync(path.join(tmp, "dispatch.out"), out);

const byRun = (r) => [...pods.values()].find((p) => p.name === `lamplight-standin-77${r}`);
const byRun8 = (r) => [...pods.values()].find((p) => p.name === `lamplight-standin-${r}`);
const lived = (p) => (p && p.deleted ? (p.deleted - p.t0) / MIN_MS : NaN);   // in test minutes
const c1 = byRun("c1"), c2 = byRun("c2"), c3 = byRun("c3"), c4 = byRun("c4"), c5 = byRun("c5");
check("dispatcher ran once and exited", code === 0, `exit ${code}, log in ${tmp}/dispatch.out`);
check("3090 listed over $1.50/h: skipped before renting, A5000 rented", !asked.some((a) => /3090/.test(a)) && c1 && c1.card === "NVIDIA RTX A5000", asked.join());
const want1 = Math.floor(0.5 / (1.0 + 0.015) * 60);   // 29, the old life was 0.5 / 1.5 * 60 = 20
check(`own cap by listed price: pod told CAP_MIN ${want1}`, c1 && c1.cap_min === want1, c1 && c1.cap_min);
check("own cap by price: deleted at its cap, not before, not long after", lived(c1) > want1 && lived(c1) < want1 + 6, lived(c1).toFixed(1));
check("CPU pod (no listed price): told the old life 20", c2 && c2.cap_min === 20, c2 && c2.cap_min);
// ONCE=1 makes one pass, so a second pod would come on the next pass: the pushed summary says which it would be
const sums = git(origin, "log", "-p", "standin-results", "--", "*77c2*summary.txt");
check("0456: own cap, the pod restarted mid-run: deleted, no second pod", c2 && c2.deleted && lived(c2) < 20 && cpuPods() === 1
  && /CHECK - the pod restarted mid-run.*one pod only/.test(sums) && !/trying once more/.test(sums), `${cpuPods()} CPU pods; ${sums.slice(-300)}`);
check("0455: the first card on both clouds before the second (A40 community, not A6000 secure)", c3 && c3.card === "NVIDIA A40" && c3.cloud === "COMMUNITY" && !asked.includes("SECURE NVIDIA RTX A6000"), asked.join());
check("price lookup fails: old life", c3 && c3.cap_min === 20 && lived(c3) > 20 && lived(c3) < 26, c3 && `${c3.cap_min} ${lived(c3).toFixed(1)}`);
check("card request without its own cap: old life (default $1.50 / $1.50 = 60)", c4 && c4.cap_min === 60 && lived(c4) > 60 && lived(c4) < 66, c4 && `${c4.cap_min} ${lived(c4).toFixed(1)}`);
const want5 = Math.floor(4 / (1.4 + 0.015) * 60);
check(`a $9 cap is cut to $4 (L4 told ${want5})`, c5 && c5.cap_min === want5, c5 && c5.cap_min);
// 0485
const c6 = byRun("c6"), c7 = byRun("c7"), c8 = byRun("c8");
const want6 = Math.floor(0.5 / (0.5 + 0.015) * 60), want7 = Math.floor(0.5 / (0.98 + 0.015) * 60);
check("0485: two L4 cost $2.80/h together: skipped; two A4000 rented in one pod", c6 && c6.card === "NVIDIA RTX A4000" && c6.count === 2 && !asked.some((a) => /L4 x2/.test(a)), asked.join());
check(`0485: both cards' price sets the life (told ${want6}), deleted at the cap`, c6 && c6.cap_min === want6 && lived(c6) > want6 && lived(c6) < want6 + 6, c6 && `${c6.cap_min} ${lived(c6).toFixed(1)}`);
check(`0485: RunPod names one card's price: both are still counted (told ${want7})`, c7 && c7.count === 2 && c7.cap_min === want7 && lived(c7) < want7 + 6 && /pod \w+ at \$0\.98\/h, life at most 30 min/.test(out), c7 && `${c7.cap_min} ${lived(c7).toFixed(1)}`);
check("0485: several cards with no listed price: nothing rented", !c8 && !asked.some((a) => /L40S/.test(a)), asked.join());
const o78 = git(origin, "log", "-p", "standin-results", "--", "*-78/summary.txt");
check("0485: a two-card pod left by an earlier dispatcher is deleted, not run again", pods.get("orphan78").deleted && !byRun8(78) && /cut off mid-run.*one pod only/.test(o78), o78.slice(-300));
check("one-card requests still ask for one card", [c1, c3, c4, c5].every((p) => p && p.count === 1));
check("every pod deleted", [...pods.values()].every((p) => p.deleted), [...pods.values()].map((p) => `${p.name}:${!!p.deleted}`).join());
check("the log names the price-based life", /life at most 29 min \(cap \$0\.5 \/ \(\$1 \+ \$0\.015 disk\) per hour\)/.test(out));
console.log(`(${((Date.now() - t0) / 1000).toFixed(0)} s; files in ${tmp})`);
console.log(fails ? `${fails} FAILED` : "ALL PASS"); process.exit(fails ? 1 : 0);
