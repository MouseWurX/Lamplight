#!/usr/bin/env python3
# Lamplight 0326 test: LoRAs on expert weights next to the MoE cache.
# (1) The processor share with a LoRA loaded (on; LLAMA_MOE_CACHE_LORA_SHARE=0 turns it off as before). The card's part
#     and the processor's part each add the LoRA to their own picks only, so a share gives the same words as no share
#     and as no cache at all. On the stand-in card (ggml-rpc-server on this machine) both parts compute alike, so the words
#     must match exactly; on a real card the processor's part may differ in the last bits, as the share does without a LoRA.
# (2) Heal adapters (Turbo only): with LLAMA_MOE_STANDIN_HEAL=1 an adapter marked adapter.lora.moe_heal = true adds its
#     expert part only where a stand-in (LLAMA_MOE_STANDIN) plays a missed expert, at the missed expert's row. Checked:
#     without the key, or without stand-ins, or with every expert cached (no stand-in plays), a heal adapter changes
#     nothing; with stand-ins playing, it does; =all treats a plain adapter as a heal adapter; a plain adapter is unchanged.
# The brain and the adapters are tiny and made up (random weights, 16 experts, 4 a word, every weight F32).
# On a real card (-dev CUDA0 or Vulkan0; LT_BIN = that build's bin folder) the share is judged by the odds instead of the
# words: KL divergence against the same adapter with no cache (one-word batches) must stay at rounding level (a part that
# added the LoRA twice, or to the other part's picks, moves it by orders of magnitude).
#   python3 lamplight/tests/moe-lora-share.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder] [-dev CUDA0]
import os, re, subprocess, sys, tempfile, time
ARGS = [a for a in sys.argv[1:]]
DEV = None
if '-dev' in ARGS:
    i = ARGS.index('-dev'); DEV = ARGS[i + 1]; del ARGS[i:i + 2]
SRC = os.path.abspath(ARGS[0]) if ARGS else sys.exit('usage: moe-lora-share.py <llama.cpp checkout, built> [work folder] [-dev CUDA0]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(ARGS[1]) if len(ARGS) > 1 else tempfile.mkdtemp(prefix='lorashare-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def make_moe'):src.index("MODEL = ")])
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-k4.gguf')
if not os.path.exists(brain): make_moe(brain, used=4)
E, L, D, FF, R = 16, 4, 64, 32, 8

def make_lora(out, tensors, heal=None, seed=7, s=0.6):
    # tensors: which expert weights get a LoRA ('down', 'up', 'gate'); lora_a [E, R, in], lora_b [E, out, R] (numpy order)
    w = GGUFWriter(out, 'qwen3moe')
    w.add_type('adapter'); w.add_string('adapter.type', 'lora'); w.add_float32('adapter.lora.alpha', float(R))
    if heal is not None: w.add_bool('adapter.lora.moe_heal', heal)
    rng = np.random.default_rng(seed)
    for i in range(L):
        for t in tensors:
            n_in, n_out = (FF, D) if t == 'down' else (D, FF)
            name = f'blk.{i}.ffn_{t}_exps.weight'
            w.add_tensor(name + '.lora_a', (rng.standard_normal((E, R, n_in)) * s).astype(np.float32))
            w.add_tensor(name + '.lora_b', (rng.standard_normal((E, n_out, R)) * s).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

lora_all  = os.path.join(WORK, 'lora-all.gguf');  make_lora(lora_all, ('gate', 'up', 'down'))
lora_down = os.path.join(WORK, 'lora-down.gguf'); make_lora(lora_down, ('down',), seed=8)
heal      = os.path.join(WORK, 'heal-down.gguf'); make_lora(heal, ('down',), heal=True, seed=9, s=1.0)
prompt = os.path.join(WORK, 'prompt.txt')
with open(prompt, 'w') as f: f.write(' '.join(f'word{i}' for i in range(40)))

text = os.path.join(WORK, 'text.txt')
with open(text, 'w') as f:
    f.write(('The little shop on the corner sold bread in the morning and soup at night. People came from the next '
             'street and the one after it, because the soup was warm and the bread was cheap. ') * 12)
PORT = 50263
rpc = None
if DEV is None:
    rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
CARD = ['--rpc', f'127.0.0.1:{PORT}'] if DEV is None else ['-dev', DEV]
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
KEYS = ('LLAMA_MOE_STANDIN', 'LLAMA_MOE_STANDIN_MAX', 'LLAMA_MOE_STANDIN_HEAL', 'LLAMA_MOE_CACHE_LORA_SHARE', 'LLAMA_MOE_CACHE_RANKING')
def env_of(keys):
    e = {k: v for k, v in os.environ.items() if k not in KEYS}
    e['LLAMA_MOE_CACHE_LOG_EVERY'] = '1000000'
    e.update({k: str(v) for k, v in keys.items()})
    return e
def opts(lora, cache, share, mib):
    args = [*CARD, '-ngl', '99', '-t', '2']
    if cache: args += ['--n-cpu-moe', str(L), '--moe-cache-mib', mib, '--moe-cache-cpu-share', share]
    for l in ([lora] if isinstance(lora, str) else lora or []): args += ['--lora', l]
    return args
def kl(lora, base, cache=True, share='0', save=False, **keys):
    args = [os.path.join(BIN, 'llama-perplexity'), '-m', brain, *opts(lora, cache, share, '1'), '-f', text, '-c', '128', '-b', '1', '-ub', '1',
            '--kl-divergence-base', base] + ([] if save else ['--kl-divergence'])
    r = subprocess.run(args, capture_output=True, text=True, errors='replace', env=env_of(keys), timeout=900)
    out = r.stdout + r.stderr
    same = re.findall(r'Same top p:\s*([\d.]+)', out); kld = re.findall(r'Mean\s+KLD:\s*([-\d.e]+)', out)
    return r.returncode, out, (float(same[-1]) if same else None), (float(kld[-1]) if kld else None)
def run(lora=None, cache=True, share='0', mib='1', n=48, **keys):
    e = env_of(keys)
    args = [os.path.join(BIN, 'llama-completion'), '-m', brain, *opts(lora, cache, share, mib),
            '-f', prompt, '-n', str(n), '-c', '512', '-no-cnv', '--temp', '0', '-lv', '4']
    r = subprocess.run(args, capture_output=True, text=True, errors='replace', env=e, timeout=300)
    st = re.findall(r'llama_moe_cache: ([^:\n]+): hits = (\d+), misses = (\d+) \((\d+) on the CPU\)', r.stderr)
    cpu = sum(int(x[3]) for x in st)
    sp = re.findall(r'stood in \(\w+, at most \d+ a layer a word\): (\d+) stand-ins', r.stderr)
    return r.returncode, r.stdout, r.stderr, cpu, int(sp[-1]) if sp else 0

try:
    # ---- (1) the processor share with a LoRA
    code, plain, err, _, _ = run(None, cache=False)
    check('no adapter, no cache: answers', code == 0, err[-300:])
    code, ref, err, _, _ = run(lora_all, cache=False)
    check('adapter on gate, up and down, no cache: answers and changes the words', code == 0 and ref != plain, err[-300:])
    EXACT = DEV is None  # on a real card the processor's part may differ in the last bits: judged by the odds below
    def same_words(a, b): return a == b if EXACT else True
    code, out, err, cpu, _ = run(lora_all, share='0')
    check('adapter, cache, share 0: the same words as no cache', code == 0 and same_words(out, ref) and cpu == 0, err[-300:])
    for share in ('0.5', '1'):
        code, out, err, cpu, _ = run(lora_all, share=share)
        check(f'adapter, cache, share {share}: misses go to the processor', code == 0 and cpu > 0, f'{cpu} on the CPU; ' + err[-300:])
        check(f'adapter, cache, share {share}: the same words as no cache', same_words(out, ref), f'{out[-120:]!r} vs {ref[-120:]!r}')
    code, out, err, cpu, _ = run(lora_down, cache=False)
    code2, out2, err2, cpu2, _ = run(lora_down, share='1')
    check('adapter on down only, share 1: the same words as no cache, misses on the processor', code == 0 and code2 == 0 and same_words(out2, out) and cpu2 > 0 and out != plain, err2[-300:])
    code, out, err, cpu, _ = run([lora_all, lora_down], cache=False)
    code2, out2, err2, cpu2, _ = run([lora_all, lora_down], share='1')
    check('two adapters, share 1: the same words as no cache', code == 0 and code2 == 0 and same_words(out2, out) and cpu2 > 0, err2[-300:])
    code, out, err, cpu, _ = run(lora_all, share='1', LLAMA_MOE_CACHE_LORA_SHARE='0')
    check('LLAMA_MOE_CACHE_LORA_SHARE=0: no processor part with an adapter (as before), the same words', code == 0 and cpu == 0 and same_words(out, ref), err[-300:])
    code, out, err, cpu, _ = run(None, share='1')
    check('no adapter, share 1: unchanged (the same words as no cache)', code == 0 and same_words(out, plain) and cpu > 0, err[-300:])
    # the odds: the adapter with no cache is the base; a share must stay at rounding level, no adapter must not
    basef = os.path.join(WORK, 'lora-nocache.kld')
    code, out, _, _ = kl(lora_all, basef, cache=False, save=True)
    check('odds: the base (adapter, no cache) is saved', code == 0 and os.path.exists(basef) and os.path.getsize(basef) > 1024, out[-300:])
    code, out, same, kld = kl(lora_all, basef, cache=False)
    floor = kld
    check('odds: the base against itself (the floor)', code == 0 and same == 100.0 and kld is not None and abs(kld) < 1e-6, f'same {same}, KL {kld}')
    # the card's own rounding floor: no adapter, share 1 against no adapter, no cache (the processor's misses round
    # differently from the card's; npc's 5070 Ti: the adapter at share 1 gave KL 2.8e-4)
    plainf = os.path.join(WORK, 'plain-nocache.kld')
    kl(None, plainf, cache=False, save=True)
    code, out, same0, floor1 = kl(None, plainf, share='1')
    bar = 1e-4 if DEV is None else max(1e-4, 5 * (floor1 or 0))
    print(f'  no adapter, share 1 against no cache: same top {same0}%, mean KL {floor1} (the card\'s floor; bar {bar:.1e})')
    for share in ('0', '1'):
        code, out, same, kld = kl(lora_all, basef, share=share)
        check(f'odds: adapter, cache, share {share}: KL at rounding level (< {bar:.1e}) and the same top word', code == 0 and kld is not None and abs(kld) < bar and same is not None and same >= 99.0, f'same {same}, KL {kld}')
        print(f'  share {share}: same top {same}%, mean KL {kld}')
    code, out, same, kld = kl(None, basef, share='1')
    check('odds: no adapter against the base: far off (the check can see an adapter go missing)', code == 0 and kld is not None and kld > 1e-2, f'same {same}, KL {kld}')
    print(f'  no adapter: same top {same}%, mean KL {kld}')

    # ---- (2) heal adapters
    code, nostand, err, _, _ = run(None)
    code, out, err, _, _ = run(heal)
    check('heal adapter, no key: its expert part adds nothing (the same words as no adapter)', code == 0 and out == nostand and 'heal adapter' in err, err[-300:])
    code, out, err, _, _ = run(heal, LLAMA_MOE_STANDIN_HEAL=1)
    check('heal key without stand-ins: NOT USED, the same words as no adapter', code == 0 and out == nostand and 'LLAMA_MOE_STANDIN_HEAL NOT USED' in err, err[-300:])
    for way in ('rank', 'near'):
        code, base, err, _, n_sp = run(None, LLAMA_MOE_STANDIN=way, LLAMA_MOE_STANDIN_MAX=2)
        check(f'{way}: stand-ins play', code == 0 and n_sp > 0, err[-300:])
        code, out, err, _, n_sp2 = run(heal, LLAMA_MOE_STANDIN=way, LLAMA_MOE_STANDIN_MAX=2)
        check(f'{way}, heal adapter without the key: the same words as no adapter', code == 0 and out == base, err[-300:])
        code, healed, err, _, n_sp3 = run(heal, LLAMA_MOE_STANDIN=way, LLAMA_MOE_STANDIN_MAX=2, LLAMA_MOE_STANDIN_HEAL=1)
        check(f'{way}, heal on: says so, stand-ins play and the heal changes the words', code == 0 and 'stand-in heal ON' in err and n_sp3 > 0 and healed != base, err[-300:])
        code, out, err, cpu, n_sp4 = run(heal, share='1', LLAMA_MOE_STANDIN=way, LLAMA_MOE_STANDIN_MAX=2, LLAMA_MOE_STANDIN_HEAL=1)
        check(f'{way}, heal on, share 1: runs, stand-ins play and misses go to the processor', code == 0 and n_sp4 > 0 and cpu > 0, err[-300:])
    # every expert cached: no stand-in plays, so a heal adapter must change nothing at all
    code, _, err, _, _ = run(None)
    fp = re.search(r'brain fingerprint = ([0-9a-f]+)', err)
    rank_file = os.path.join(WORK, 'all.ranking')
    with open(rank_file, 'w') as f:
        f.write(f'bob-moe-ranking 2 {fp.group(1) if fp else 0} test\n' + ''.join(f'{l} {e} 1\n' for l in range(L) for e in range(E)))
    code, full, err, _, _ = run(None, mib='8', LLAMA_MOE_CACHE_RANKING=rank_file)
    check('every expert cached: the ranked fill takes them all', code == 0 and 'ranked fill: 64 experts' in err, err[-300:])
    code, out, err, _, n_sp = run(heal, mib='8', LLAMA_MOE_CACHE_RANKING=rank_file, LLAMA_MOE_STANDIN='rank', LLAMA_MOE_STANDIN_HEAL=1)
    check('every expert cached, heal on: no stand-in, the very same words as no adapter', code == 0 and n_sp == 0 and out == full, err[-300:])
    code, ref_down, err, _, _ = run(lora_down, mib='8', LLAMA_MOE_CACHE_RANKING=rank_file)
    code, out, err, _, _ = run(lora_down, mib='8', LLAMA_MOE_CACHE_RANKING=rank_file, LLAMA_MOE_STANDIN='rank', LLAMA_MOE_STANDIN_HEAL=1)
    check('a plain adapter with the heal key=1: unchanged (adds everywhere)', code == 0 and out == ref_down and ref_down != full, err[-300:])
    code, out, err, _, _ = run(lora_down, mib='8', LLAMA_MOE_CACHE_RANKING=rank_file, LLAMA_MOE_STANDIN='rank', LLAMA_MOE_STANDIN_HEAL='all')
    check('heal key=all: a plain adapter acts as a heal adapter (no stand-in here: the same words as no adapter)', code == 0 and out == full, err[-300:])
    code, out, err, _, _ = run(heal, cache=False, LLAMA_MOE_STANDIN='rank', LLAMA_MOE_STANDIN_HEAL=1)
    check('heal on, no cache: nothing to stand in, the same words as no adapter', code == 0 and out == plain, err[-300:])
finally:
    if rpc: rpc.kill()
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
