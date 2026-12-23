// Bob's checks on his engine patches, moved here from Bob's own tests when the engine left Bob's repo for Lamplight
// (Dec 1 2026). Each check is the one Bob ran on app/engine/patches/<name>.patch, now run on the commit
// "Lamplight <NNNN> <name>" (git show prints the same diff), on lamplight/PATCHES.md (was engine/README.md),
// lamplight/ENGINE-MAP.md and lamplight/tests/. The Bob half of a mixed check stays in Bob's test of the same name.
// Run from anywhere inside a Lamplight checkout: node lamplight/tests/bob-checks.mjs
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

const git = (...a) => execFileSync('git', a, { encoding: 'utf8', maxBuffer: 1 << 28 });
const root = git('rev-parse', '--show-toplevel').trim();
// Lamplight 0452: llama.cpp's files live in llama.cpp/ (the top folder on branches from before the move)
const code = fs.existsSync(path.join(root, 'llama.cpp', 'CMakeLists.txt')) ? path.join(root, 'llama.cpp') : root;
const at = (p) => (/^(lamplight|\.github)\//.test(p) || !fs.existsSync(path.join(code, p))) ? path.join(root, p) : path.join(code, p);
const read = (p) => fs.readFileSync(at(p), 'utf8').replace(/\r\n/g, '\n');
const subjects = git('-C', root, 'log', '--format=%H %s', 'HEAD').split('\n').filter(Boolean);
// The patch as Bob's file had it: the commit "Lamplight NNNN name" (its message, then its diff).
const patch = (n) => {
  const row = subjects.find((s) => new RegExp(`^\\S+ Lamplight ${n} `).test(s));
  if (!row) return '';
  return git('-C', root, 'show', '--format=Subject: %s%n%n%b', row.split(' ')[0]).replace(/\r\n/g, '\n');
};
const README = read('lamplight/PATCHES.md'), MAP = read('lamplight/ENGINE-MAP.md');
const has = (p) => fs.existsSync(at(p));

let pass = 0, fail = 0;
const check = (name, ok, extra = '') => { ok ? pass++ : fail++; console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${extra && !ok ? ' ' + extra : ''}`); };

// ---- every patch is mapped (from Bob's run-code-map-test) ----
{
  const named = subjects.map((s) => /^\S+ Lamplight (\d{4}) ([a-z0-9_-]+)$/.exec(s)).filter(Boolean).map((m) => `${m[1]}-${m[2]}`);
  const unmapped = named.filter((p) => !MAP.includes(`### ${p}`));
  check('ENGINE-MAP.md has a section for every engine patch', named.length >= 100 && unmapped.length === 0, unmapped.join(', '));
  const empty = subjects.filter((s) => / Lamplight \d{4} /.test(s)).filter((s) => !/^diff --git /m.test(git('-C', root, 'show', '--format=', s.split(' ')[0])));
  check('every engine patch commit holds a diff (Nov 22: a hand-over once came with an empty 0065)', empty.length === 0, empty.join(', '));
}

// ---- 0002 expert trace (run-lab-watch-test) ----
{
  const p = patch('0002');
  check('the expert trace patch, and the patch list says what it does', /"expert_trace"/.test(p) && /llama_set_eval_callback/.test(p) && /"neurons"/.test(p) && /ffn_moe_topk-/.test(p) && /0002-expert-trace\.patch/.test(README) && /expert_trace/.test(README));
  check('the patch leaves no debugging lines behind', !/DBG|fprintf\(stderr/.test(p));
  check('the chat endpoint carries the trace with the last piece of a reply', /with the last piece of a streamed chat reply/.test(p));
  check('the patch reports heads and floor activity', /expert_trace_heads/.test(p) && /kqv_out-/.test(p) && /"heads"/.test(p));
}
// ---- 0003 dials (run-lab-watch-test) ----
{
  const p3 = patch('0003');
  check('the dials patch: experts, heads, attention and feed-forward, set over /dials and cleared with the prompt caches', /llama_set_dials/.test(p3) && /LLAMA_DIAL_EXPERT/.test(p3) && /LLAMA_DIAL_HEAD/.test(p3) && /"\/dials"/.test(p3) && /ffn_moe_weights_dialed/.test(p3) && /cached prompts were computed with the old dials/.test(p3) && /0003-dials\.patch/.test(README) && !/thoth|heretic/i.test(p3));
  check('the dials patch leaves ggml and the card backends alone', [...p3.matchAll(/^diff --git a\/(\S+)/gm)].every((m) => /^(include\/llama\.h|src\/|tools\/server\/|lamplight\/)/.test(m[1])));
}
// ---- 0006 SCUT seal (run-scut-seal-test) ----
{
  const p = patch('0006');
  check('sealed offers, a check on every datagram, replays refused', /OF_SEAL/.test(p) && /VERSION_SEALED = 2/.test(p) && /scut_seal::open/.test(p) && /replay_window/.test(p));
  check('a datagram is checked before anything in it is used', /if \(!unseal\(buf\.data\(\), n\)\) continue;[^\n]*\n\s*n_recv\+\+/.test(p));
  check('both sealed or neither, and "off" means no SCUT with that card', /theirs_sealed != b->have_key/.test(p) && /hex == "off"/.test(p));
  check('ChaCha20-Poly1305 written from RFC 8439, no outside library to ship', /RFC 8439/.test(p) && !/#include <openssl/.test(p));
  check('the patch list has 0006', /0006-scut-seal\.patch/.test(README));
}
// ---- 0007 expert trace stream, 0010 trace once, 0012 load progress (run-lab-watch-test) ----
{
  const p7 = patch('0007');
  check('0007 is there (Real experts, live)', p7.length > 0);
  check('a streamed piece costs the same at any context length (running counts, at most 64 rows, a long prompt sends only its end)', /static constexpr size_t part_max_rows = 64;/.test(p7) && /for \(; etrace\.seen_tag < etrace\.tags\.size\(\); etrace\.seen_tag\+\+\)/.test(p7) && /\{"from",\s+etrace\.sent_rows \+ \(int32_t\) n_skip\}/.test(p7) && !/\+\s+for \(const auto & tag : etrace\.tags\) \{/.test(p7));
  const p9 = patch('0010');
  check('the expert trace keeps every layer\'s picks on the card and reads them once, at the last layer with experts', /LLAMA_API void llama_set_keep_expert_ids\(/.test(p9) && /LLAMA_API void llama_get_tensors\(/.test(p9) && /\+\s+ggml_set_output\(selected_experts->view_src \? selected_experts->view_src : selected_experts\);/.test(p9) && /cparams\.keep_expert_ids\s+== other\.cparams\.keep_expert_ids/.test(p9) && /sched_need_reserve = true;/.test(p9) && /return il >= tr->last_moe_il;/.test(p9) && /llama_get_tensors\(tr->ctx, srcs\.data\(\), dsts\.data\(\), sizes\.data\(\), \(int32_t\) n\);/.test(p9) && /llama_set_keep_expert_ids\(ctx_tgt, false\);/.test(p9) && /etrace\.keep = want && !etrace\.neurons && !etrace\.heads && !etrace\.mass;/.test(p9));
  const p12 = patch('0012');
  check('0012 prints load_progress lines only when no router runs the server, touches only server.cpp, and is listed and mapped', /SRV_INF\("load_progress: %s %d\\n"/.test(p12) && /\+    \} else \{/.test(p12) && !/^\+\+\+ b\/(?!tools\/server\/server\.cpp|lamplight\/)/m.test(p12) && /0012-load-progress\.patch/.test(README) && /0012-load-progress/.test(MAP));
}
// ---- 0008 SCUT live, 0011 read ahead (run-link-log-test) ----
{
  const p = patch('0008');
  check('0008 writes the link lines, with the reason SCUT isn\'t used', /\[link\] %s over %s/.test(p) && /GGML_RPC_STATS/.test(p) && /not SCUT: /.test(p));
  check('0008 has SCUT report what arrives and retune itself, and say each change', /T_RXR = 7/.test(p) && /OF_TUNE = 4/.test(p) && /GGML_RPC_SCUT_TUNE/.test(p) && /\[scut\] tuned: /.test(p));
  check('the patch list and map list 0008', /0008-scut-live\.patch/.test(README) && /0008-scut-live/.test(MAP));
  const ahead = patch('0011');
  check('0011 (read ahead) touches only the card-sharing client, forgets on a write, and can be switched off', /GGML_RPC_AHEAD/.test(ahead) && /ahead_forget\(\)/.test(ahead) && !/^\+\+\+ b\/(?!ggml\/src\/ggml-rpc\/ggml-rpc\.cpp|lamplight\/)/m.test(ahead));
  check('the patch list and map list 0011, and its test is kept', /0011-rpc-read-ahead\.patch/.test(README) && /0011-rpc-read-ahead/.test(MAP) && has('lamplight/tests/rpc-ahead.cpp') && /three results each/.test(read('lamplight/tests/rpc-ahead.cpp')));
}
// ---- 0016 MoE cache ranking (run-hot-experts-test) ----
{
  const p = patch('0016');
  check('the patch reads LLAMA_MOE_CACHE_RANKING, not a "seed"', /getenv\("LLAMA_MOE_CACHE_RANKING"\)/.test(p) && !/LLAMA_MOE_CACHE_SEED/.test(p));
  check('the patch refuses before touching a slot, out loud', /!!! MoE cache ranking NOT USED/.test(p) && p.indexOf('refuse("not a bob-moe-ranking 2 file")') < p.indexOf('g.lru.slot_map[kl][ke] = s'));
  check('the patch checks the brain fingerprint', /fp != fingerprint/.test(p) && /MoE cache brain fingerprint = /.test(p));
  check('the patch says prompt reading never gains', /never speeds up prompt reading/.test(p));
  check('the engine map names the key as a file path', /LLAMA_MOE_CACHE_RANKING=<path of a ranking file>/.test(MAP));
}
// ---- 0043 stand-ins (run-standins-test), 0120 keep guesses (run-keep-guesses-test), 0122 KV sink (run-kv-sink-test) ----
check('0043 moe-standins is there', patch('0043').length > 0);
check('0120 and its test are there', patch('0120').length > 0 && has('lamplight/tests/spec-mb.py'));
check('0120 credits llamAmpere and its licence', /llamAmpere \(github\.com\/JakeATX\/llamAmpere, MIT/.test(patch('0120') + README + MAP));
check('0122 is there and reads LLAMA_KV_SINK', /LLAMA_KV_SINK/.test(patch('0122')));
// ---- 0121 prompt cache (run-chat-places-test) ----
check('the 0121 engine test is listed beside the patch', /0121-prompt-cache-ram-floor\.patch/.test(README) && /tests\/prompt-cache\.py/.test(README + MAP));
// ---- 0140 to 0142 (run-polystrata-tricks-test) ----
{
  const p140 = patch('0140'), p141 = patch('0141');
  check('the engine leaves throttling to Windows unless LLAMA_POWER_THROTTLING_OFF=1', /getenv\("LLAMA_POWER_THROTTLING_OFF"\)/.test(p140) && /strcmp\(on, "1"\) == 0/.test(p140));
  check('and warms pages only with LLAMA_PAGE_WARM=1', /warm_env && strcmp\(warm_env, "1"\) == 0/.test(p141));
  for (const [n, key] of [['0140', 'LLAMA_POWER_THROTTLING'], ['0141', 'LLAMA_PAGE_WARM'], ['0142', 'LLAMA_SPEC_GATE_TIME']]) check(`patch ${n} is there and reads ${key}`, patch(n).includes(key));
  check('the patch list has 0140, 0141 and 0142', ['0140-power-throttling-off.patch', '0141-page-warm.patch', '0142-spec-gate-time.patch'].every((n) => README.includes(n)));
  check('their tests are there', ['page-warm.py', 'spec-gate-time.py'].every((n) => has(`lamplight/tests/${n}`)));
}
// ---- 0150 output bands (run-bits-by-word-test) ----
{
  const p = patch('0150');
  check('band names the converter writes are the ones the engine reads', /"output\.band0\.weight"|output\.band0\.weight/.test(p) && /"band31\.weight"/.test(p) && /output\.band32\.weight/.test(p));
  check('positions are cast to I32 by the engine', /ggml_cast\(ctx0, model\.output_band_pos, GGML_TYPE_I32\)/.test(p));
  check('the engine refuses bands that do not add up or are the wrong width', /the output head's bands hold %lld rows, the vocabulary has %lld/.test(p) && /wrong shape for a band of the output head/.test(p));
  check('the patch list has 0150', /`0150-output-bands\.patch`/.test(README));
  check('every plain head multiply in the brains goes through the band-aware step', !/\+.*ggml_mul_mat\(ctx0, model\.output, cur\)/.test(p) && (p.match(/\+\s+cur = build_output_mm\(/g) || []).length >= 15);
}
// ---- 0151 copy per pass (run-step-fit-test) ----
check('0151 is there and in the engine map', /GGML_SCHED_WEIGHT_COPY_PER_SPLIT/.test(patch('0151')) && /### 0151-loop-copy-per-pass/.test(MAP));
// ---- 0171 live dials (run-live-dials-test) ----
check('0171 and its test are there', patch('0171').length > 0 && has('lamplight/tests/live-dials.py'));

// ---- the build names its files and release the way Bob reads them (run-engine-name-test, run-llama-tools-test) ----
{
  const wf = read('.github/workflows/lamplight.yml'), linux = read('lamplight/ci/linux-build.sh'), prep = read('lamplight/ci/prepare.sh'), pub = read('lamplight/ci/publish.sh');
  for (const t of ['llama-bench', 'llama-gguf-split', 'ggml-rpc-server', 'llama-diffusion-cli']) check(`the build makes and packs ${t}`, (wf.match(new RegExp(t, 'g')) || []).length >= 3);
  check('RPC and the examples (the diffusion runner) on, Windows and Linux', /-DGGML_RPC=ON -DLLAMA_BUILD_EXAMPLES=ON/.test(wf) && /-DGGML_RPC=ON -DLLAMA_BUILD_EXAMPLES=ON/.test(linux));
  check('--version says the tag\'s build number, not "build 1" from a one-commit clone', /set\(BUILD_NUMBER \$\{tag#b\}\)/.test(prep));
  check('Windows and Linux files take the name lamplight-<N>b<llama.cpp build>', /out=lamplight-\$BEV-win-x64/.test(wf) && /out=lamplight-\$BEV-linux-x64/.test(wf));
  check('publish.sh names the release by Lamplight\'s own version, with both parts in the title', /ver="\$1"; tag="\$2"; file="\$3"/.test(pub) && /rel="lamplight-\$ver"/.test(pub) && /Lamplight \$\{ver#v\} \(Lamplight \$\{ver%%b\*\} on llama\.cpp \$tag/.test(pub));
  check('the patch list says how builds are named, and lists the extra tools and how the card server is kept to Tailscale', /\*\*N1bN2\*\*/.test(README) && /lamplight-5b12282-win-x64\.zip/.test(README) && /ggml-rpc-server/.test(README) && /llama-diffusion-cli/.test(README) && /Tailscale/.test(README));
}

// ---- our saved copy of llama.cpp (run-llama-copy-test; the workflow moved here from Bob's repo) ----
{
  const wf = read('.github/workflows/llama-copy.yml');
  check('saving the copy runs only by hand', /workflow_dispatch/.test(wf) && !/^\s+(push|pull_request|schedule):/m.test(wf));
  check('the copy is a pre-release, never the latest', /--prerelease --latest=false/.test(wf));
  check('each official file is checked against GitHub\'s sha256, and the MIT licence goes with it', /"sha256:\$got" != "\$digest"/.test(wf) && /LICENSE-llama\.cpp/.test(wf));
  check('the tag and commit come from lamplight/BASE, and the copy is proven to work without ggml-org', /cut -d' ' -f1 lamplight\/BASE/.test(wf) && /cut -d' ' -f2 lamplight\/BASE/.test(wf) && /clone -q --branch "\$tag" l\.bundle proof/.test(wf));
  check('the llama.cpp code map is here', /## /.test(read('lamplight/llama-cpp-map.md')));
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
