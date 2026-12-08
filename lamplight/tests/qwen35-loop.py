#!/usr/bin/env python3
# Lamplight 0176 test: qwen35_loop (looped Qwen3.5 core, shared first-pass memory, per-word pass router).
# A tiny random Qwen3.5 (12 layers, value heads 4 over key heads 2 so the converter's head reordering is exercised) gets
# a loop over layers 3-8 (2 full-attention and 4 linear-attention layers, up to 4 passes, the router from pass 2) with
# random loop weights, folded into a GGUF by loop_gguf.py (f32). The same weights in PyTorch (loop_router.py, the
# training code) are the reference. Checks that can see a fault:
#   - fixed 1, 2, 3 and 4 passes (LLAMA_LOOP_PASSES): Lamplight's odds = the reference's, whole prompt and one word
#     at a time and a split prompt; 1 pass differs from 4 (so the loop is not blind); 1 pass gives bit for bit the odds
#     of the plain qwen35 file of the same brain
#   - the router (LLAMA_LOOP_ROUTER=1): same odds as the reference with its own stops, the stops are mixed (some words
#     stop at 2, some go on), and the result differs from every fixed pass count
#   - q8_0 keeps the loop's tensors in F32 and still runs with the router
#   - the loop file refuses a bad core
# Numbers on a random brain are mechanics only.
#   python3 lamplight/tests/qwen35-loop.py <Lamplight checkout, built (build/bin)> [work folder]
# Needs torch and transformers (5.x, with Qwen3.5) in the Python that runs it, or LOOP_PY naming one that has them,
# and LOOP_TRAIN naming the folder with loop_router.py and loop_gguf.py (the rehearsal kit's train folder).
import os, subprocess, sys, tempfile

SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: qwen35-loop.py <Lamplight checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='q35loop-')
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.environ.get('LOOP_TRAIN') or sys.exit('set LOOP_TRAIN to the folder with loop_router.py and loop_gguf.py')
PY = os.environ.get('LOOP_PY', sys.executable)
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)

if os.environ.get('Q35LOOP_INNER') != '1':
    # re-run under the Python that has torch
    sys.exit(subprocess.call([PY, os.path.abspath(__file__)] + sys.argv[1:2] + [WORK], env={**os.environ, 'Q35LOOP_INNER': '1'}))

import numpy as np
import torch
sys.path.insert(0, TRAIN)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
from loop_router import LoopCfg, LoopedQwen35, save_loop  # noqa: E402
from transformers import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402
from gguf import GGUFReader  # noqa: E402

fails = 0


def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok


n_vocab = len(GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf')).fields['tokenizer.ggml.tokens'].contents())
torch.manual_seed(0)
c = Qwen3_5TextConfig(vocab_size=n_vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=12,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                      layer_types=['linear_attention'] * 3 + ['full_attention'] + ['linear_attention'] * 3 + ['full_attention']
                      + ['linear_attention'] * 3 + ['full_attention'],
                      rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.5,
                                       'mrope_section': [2, 1, 1], 'mrope_interleaved': True},
                      rms_norm_eps=1e-6, tie_word_embeddings=False, max_position_embeddings=4096)
c.architectures = ['Qwen3_5ForCausalLM']
hf = Qwen3_5ForCausalLM(c).float().eval()
with torch.no_grad():
    for n, p in hf.named_parameters():
        if 'norm' in n:
            p.normal_(0, 0.2)
        elif 'embed_tokens' in n or 'lm_head' in n:
            p.normal_(0, 0.5)
base = os.path.join(WORK, 'base-hf')
hf.save_pretrained(base, safe_serialization=True)

cfg = LoopCfg(core_start=3, core_end=9, max_passes=4, min_passes=2, lora_rank=4, entry_rank=8, mixer_rank=8,
              coda_lora_rank=4, coda_lora_layers=2)
lm = LoopedQwen35(hf, cfg).eval()
torch.manual_seed(1)
with torch.no_grad():
    for n, p in lm.named_parameters():
        if not n.startswith('hf.'):
            p.normal_(0, 0.08)
    lm.router.w.normal_(0, 2.0)
    lm.router.bias.zero_()
loop_pt = os.path.join(WORK, 'loop.pt')
save_loop(lm, loop_pt)

gguf = os.path.join(WORK, 'loop.gguf')
subprocess.check_call([PY, os.path.join(TRAIN, 'loop_gguf.py'), '--base', base, '--loop', loop_pt, '--lamplight', SRC,
                       '--out', gguf, '--outtype', 'f32', '--vocab-from', os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf')])

exe = os.path.join(WORK, 'qwen35-loop-check')
subprocess.check_call(['c++', '-std=c++17', '-O1', os.path.join(HERE, 'qwen35-loop-check.cpp'), '-o', exe,
                       '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                       '-L', BIN, '-lllama', '-lggml', '-lggml-base', f'-Wl,-rpath,{BIN}'])

rng = np.random.default_rng(4)
ids = rng.integers(0, 5000, 37).tolist()
words = os.path.join(WORK, 'words.txt')
open(words, 'w').write(' '.join(map(str, ids)))
S = len(ids)


def engine(mode, env):
    out = os.path.join(WORK, 'out.f32')
    r = subprocess.run([exe, gguf, words, mode, out], capture_output=True, text=True,
                       env={**{k: v for k, v in os.environ.items() if not k.startswith('LLAMA_LOOP_')}, **env})
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-2500:])
        return None
    return torch.from_numpy(np.fromfile(out, np.float32).reshape(S, n_vocab))


def compare(name, got, ref):
    # float32 sums in another order (ggml's against torch's) differ by about 1e-4 of the largest logit; the plain brain
    # (1 pass, no loop work at all) shows the same size, so the loop adds no error of its own
    if got is None:
        check(name, False, 'engine failed')
        return
    d = (got - ref).abs().max().item()
    tol = 3e-4 * ref.abs().max().item()
    p, q = torch.softmax(ref.double(), -1), torch.log_softmax(got.double(), -1)
    kld = (p * (torch.log(p.clamp_min(1e-300)) - q)).sum(-1).max().item()
    same_top = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
    check(name, d < tol and kld < 1e-6 and same_top == 1.0,
          f'max diff {d:.1e} (limit {tol:.1e}), KLD {kld:.1e}, same top word {same_top:.0%}')


x = torch.tensor([ids])
refs = {}
with torch.no_grad():
    for n in range(1, cfg.max_passes + 1):
        refs[n] = lm(x, exits=torch.full((1, S), n))[0]
    ref_r, taken = lm(x, return_exits=True)
    ref_r, taken = ref_r[0], taken[0]
check('1 pass differs from 4 (the loop does something)', (refs[1] - refs[4]).abs().max().item() > 1e-2,
      f'{(refs[1] - refs[4]).abs().max().item():.2e}')

for n in range(1, cfg.max_passes + 1):
    env = {'LLAMA_LOOP_PASSES': str(n)}
    for mode in ('batch', 'single', 'split:13'):
        compare(f'{n} passes, {mode}: odds = training code', engine(mode, env), refs[n])

# 1 pass is the plain brain: the same brain (coda change folded in) as a plain qwen35 file gives the same odds bit for bit
import loop_gguf  # noqa: E402
from loop_router import load_loop  # noqa: E402
folded = os.path.join(WORK, 'folded-hf')
loop_gguf.fold_coda(load_loop(base, loop_pt)).save_pretrained(folded, safe_serialization=True)
plain = os.path.join(WORK, 'plain.gguf')
loop_gguf.convert(folded, plain, SRC, 'f32', os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'), PY)
gguf_loop, gguf = gguf, plain
got_plain = engine('batch', {})
gguf = gguf_loop
got_one = engine('batch', {'LLAMA_LOOP_PASSES': '1'})
check('1 pass = the plain qwen35 file of the same brain, bit for bit',
      got_plain is not None and got_one is not None and torch.equal(got_plain, got_one),
      '' if got_plain is None or got_one is None else f'max diff {(got_plain - got_one).abs().max().item():.1e}')

# router: how close is any stop decision to the line? (a stop within a hair of 0.5 could go either way in float)
with torch.no_grad():
    margins = []
    from loop_router import Cache
    c0 = Cache()
    xh, cos, sin, allon = lm._prelude(x, c0)
    m, running = None, allon.clone()
    for p in range(cfg.max_passes - 1):
        new = lm._core_pass(p, xh, m, cos, sin, c0, running)
        m = new if m is None else torch.where(running[..., None], new, m)
        if p + 1 >= cfg.min_passes:
            lg = lm.router(m, p)
            margins.append(lg[running].abs().min().item() if running.any() else 9.0)
            running = running & ~(torch.sigmoid(lg) > 0.5)
hist = torch.bincount(taken, minlength=cfg.max_passes + 1)[1:].tolist()
print(f'     router stops (words at 1..{cfg.max_passes} passes): {hist}; closest stop logit to the line {min(margins):.3f}')
check('router stops are mixed', sum(1 for h in hist if h) >= 2, str(hist))
check('no stop is a coin flip in float (margin > 1e-3)', min(margins) > 1e-3, f'{min(margins):.2e}')
for mode in ('batch', 'single', 'split:13'):
    got = engine(mode, {'LLAMA_LOOP_ROUTER': '1'})
    compare(f'router, {mode}: odds = training code', got, ref_r)
    if mode == 'batch' and got is not None:
        diff = min((got - refs[n]).abs().max().item() for n in refs)
        check('router result differs from every fixed pass count', diff > 1e-3, f'{diff:.2e}')

# squeezed to q8_0: the loop's own tensors stay as made (its gates are multiplied word by word), and it still runs
q8 = os.path.join(WORK, 'loop-q8_0.gguf')
rq = subprocess.run([os.path.join(BIN, 'llama-quantize'), gguf, q8, 'q8_0'], capture_output=True, text=True)
loop_types = {t.name: t.tensor_type.name for t in GGUFReader(q8).tensors if 'loop_' in t.name} if rq.returncode == 0 else {}
check('q8_0 keeps every loop tensor in F32', bool(loop_types) and set(loop_types.values()) == {'F32'},
      str(sorted(set(loop_types.values()))))
gguf_loop, gguf = gguf, q8
got_q8 = engine('batch', {'LLAMA_LOOP_ROUTER': '1'})
gguf = gguf_loop
if got_q8 is None:
    check('q8_0 with the router runs', False, 'engine failed')
else:
    st = (got_q8.argmax(-1) == ref_r.argmax(-1)).float().mean().item()
    check('q8_0 with the router runs and mostly agrees (same top word >= 90%)', st >= 0.9, f'{st:.0%}')

# a bad file is refused: core end past the last layer
import shutil
from gguf import GGUFWriter, GGUFValueType
bad = os.path.join(WORK, 'bad.gguf')
r = GGUFReader(gguf)
w = GGUFWriter(bad, 'qwen35_loop')
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name == 'general.architecture':
        continue
    v = f.contents()
    if f.name == 'qwen35_loop.loop.end':
        v = 12
    if f.types[0] == GGUFValueType.ARRAY:
        if len(f.data):
            w.add_key_value(f.name, v, GGUFValueType.ARRAY, sub_type=f.types[-1])
    else:
        w.add_key_value(f.name, v, f.types[0])
for t in r.tensors:
    w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
rb = subprocess.run([exe, bad, words, 'batch', os.path.join(WORK, 'bad.f32')], capture_output=True, text=True)
check('a core that reaches the last layer is refused', rb.returncode != 0 and 'invalid loop core' in rb.stderr,
      rb.stderr.strip().splitlines()[-1] if rb.stderr.strip() else '')

print(f'\n{"ALL PASS" if not fails else f"{fails} FAILED"}')
sys.exit(1 if fails else 0)
