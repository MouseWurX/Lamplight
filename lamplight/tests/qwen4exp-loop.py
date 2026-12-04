#!/usr/bin/env python3
# Lamplight 0177 test: the looped qwen4exp core (looped Flash-Next adapter, version 3).
# A tiny random Qwen4-Exp (12 layers: linear attention with 4 value heads over 2 key heads, so the value-head reordering
# is exercised, and a QSA layer every 4th; 8 experts and a shared expert; 4 hc streams) is converted by Lamplight's own
# converter. A random version-3 adapter (core layers 4-7, two coda layers, every site the adapters use: GDN qkv / z /
# a / b / out, QSA q / k / v / o, the shared expert and the router; pass and remaining-pass gates, t_max 3) is added
# by lamplight/tools/loop_adapter_gguf.py. The reference is the same adapter in PyTorch on the transformers model,
# written from the looped Flash-Next sums (alesha-pro Strata / vLLM plugin, jasontitus/loopedqwen-next, MIT): pass 0
# plain, later passes from the workspace entry, a mixer reading the last pass's exit before every core layer, pass-gated
# LoRA in the core, the coda's LoRA on while looped, each pass attending over its own pass of the earlier words.
# Checks that can see a fault:
#   - 1, 2, 3 passes on a 3-pass file and 4 passes on a 4-pass file (slots past t_max reuse the last trained one):
#     Lamplight's odds = the reference's, whole prompt, one word at a time, and split
#   - 1 pass = the plain file of the same brain, bit for bit; 2 passes differ from 1 (the loop is not blind)
#   - Lamplight 0178 LoopCD (2 and 3 passes, reference the last but one or the first pass, RMS over all streams or
#     each stream, or none as the paper) = the reference; LoopCD changes the odds, and does nothing at 1 pass
#   - Lamplight 0179 LoopCD-Logits (fixed and adaptive omega, 2 and 3 passes, whole prompt / one word at a time / split)
#     = z_T + omega (z_T - z_ref) from the reference; nothing at 1 pass
#   - q8_0 of the looped file keeps every loop tensor in F32 and mostly agrees
# Numbers on a random brain are mechanics only.
#   python3 lamplight/tests/qwen4exp-loop.py <Lamplight checkout, built (build/bin)> [work folder]
# Needs torch and transformers (with Qwen4-Exp) in the Python that runs it, or LOOP_PY naming one that has them.
import os, subprocess, sys, tempfile

SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: qwen4exp-loop.py <Lamplight checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='q4loop-')
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get('LOOP_PY', sys.executable)
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)

if os.environ.get('Q4LOOP_INNER') != '1':
    sys.exit(subprocess.call([PY, os.path.abspath(__file__)] + sys.argv[1:2] + [WORK], env={**os.environ, 'Q4LOOP_INNER': '1'}))

import json  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
from gguf import GGUFReader  # noqa: E402
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM  # noqa: E402

fails = 0


def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok


VOCAB = os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf')
n_vocab = len(GGUFReader(VOCAB).fields['tokenizer.ggml.tokens'].contents())
torch.manual_seed(0)
NL, CS, CE, NCODA, TMAX = 12, 4, 8, 2, 3
types = (['linear_attention'] * 3 + ['full_attention']) * 3
c = Qwen4ExpTextConfig(vocab_size=n_vocab, hidden_size=64, num_hidden_layers=NL, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                       linear_key_head_dim=16, linear_value_head_dim=16, moe_intermediate_size=32,
                       shared_expert_intermediate_size=48, num_experts=8, num_experts_per_tok=2, layer_types=types,
                       hc_count=4, hc_lowrank=8, ple_layer_ids=[], indexer_n_heads=2, indexer_kv_heads=1,
                       indexer_head_dim=16, indexer_budget=int(os.environ.get('Q4LOOP_BUDGET', '64')), indexer_compress_ratio=4,
                       rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.5,
                                        'mrope_section': [2, 1, 1], 'mrope_interleaved': True},
                       rms_norm_eps=1e-6, tie_word_embeddings=False, max_position_embeddings=4096, eos_token_id=151643, output_gate_type='sigmoid')
c.architectures = ['Qwen4ExpForCausalLM']
c._experts_implementation = 'eager'  # the plain loop (it also runs in float64)
hf = Qwen4ExpForCausalLM(c).float().eval()
with torch.no_grad():
    for n, p in hf.named_parameters():
        if 'norm' in n and p.dim() <= 2:
            p.normal_(0, 0.2) if p.abs().max() == 0 else p.mul_(1.0).add_(torch.randn_like(p) * 0.1)
        elif 'embed_tokens' in n or 'lm_head' in n:
            p.normal_(0, 0.5)
        elif p.abs().max() == 0 and p.dim() >= 2:
            p.normal_(0, 0.05)
base_hf = os.path.join(WORK, 'base-hf')
hf.save_pretrained(base_hf, safe_serialization=True)

# --- a random version-3 adapter -----------------------------------------------------------------------------------
D, HC = c.hidden_size, c.hc_count
HD = D * HC
NS = 7  # pass slots in the adapter (max_passes 8)
g = torch.Generator().manual_seed(1)
rnd = lambda *s, sd=0.05: (torch.randn(*s, generator=g) * sd).float()
A = {}
A['workspace_entry.norm_s.weight'] = 1.0 + rnd(HD, sd=0.1)
A['workspace_entry.norm_a.weight'] = 1.0 + rnd(HD, sd=0.1)
A['workspace_entry.entry_a'] = rnd(16, 2 * HD, sd=0.05)
A['workspace_entry.entry_b'] = rnd(HD, 16, sd=0.05)
for k in ('g_state', 'g_mix'):
    A[f'workspace_entry.{k}_base'] = rnd(HD, sd=0.3)
    A[f'workspace_entry.{k}_pass'] = rnd(NS, HD, sd=0.2)
    A[f'workspace_entry.{k}_rem'] = rnd(NS, HD, sd=0.2)
for i in range(CE - CS):
    m = f'core_steps.{i}.mixer.'
    A[m + 'norm.weight'] = 1.0 + rnd(HD, sd=0.1)
    A[m + 'mix_a'] = rnd(8, HD, sd=0.05)
    A[m + 'mix_b'] = rnd(HD, 8, sd=0.05)
    for k in ('gamma', 'delta_kappa'):
        A[m + k] = rnd(HD, sd=0.1)
    for k in ('gamma', 'dkappa'):
        A[m + k + '_pass'] = rnd(NS, HD, sd=0.1)
        A[m + k + '_rem'] = rnd(NS, HD, sd=0.1)

nk, nv, hk = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim
q_n = c.num_attention_heads * c.head_dim
site_dims = {
    'linear_attn.in_proj_qkv': (D, 2 * nk * hk + nv * hk), 'linear_attn.in_proj_z': (D, nv * hk),
    'linear_attn.in_proj_a': (D, nv), 'linear_attn.in_proj_b': (D, nv), 'linear_attn.out_proj': (nv * hk, D),
    'self_attn.q_proj': (D, 2 * q_n), 'self_attn.k_proj': (D, c.num_key_value_heads * c.head_dim),
    'self_attn.v_proj': (D, c.num_key_value_heads * c.head_dim), 'self_attn.o_proj': (q_n, D),
    'mlp.shared_expert.gate_proj': (D, 48), 'mlp.shared_expert.up_proj': (D, 48), 'mlp.shared_expert.down_proj': (48, D),
    'mlp.gate': (D, 8),
}
R = 4
for il in range(CS, CE + NCODA):
    pre = f'core_steps.{il - CS}.layer.' if il < CE else f'coda.{il - CE}.'
    lin = types[il] == 'linear_attention'
    for s, (n_in, n_out) in site_dims.items():
        if (s.startswith('linear_attn') and not lin) or (s.startswith('self_attn') and lin):
            continue
        A[pre + s + '.lora_a'] = rnd(R, n_in, sd=0.15)
        A[pre + s + '.lora_b'] = rnd(n_out, R, sd=0.15)
        if il < CE:
            A[pre + s + '.pass_delta'] = rnd(NS, R, sd=0.3)
            A[pre + s + '.rem_delta'] = rnd(NS, R, sd=0.3)
ALPHA = 8.0
for drop in filter(None, os.environ.get('Q4LOOP_DROP', '').split(',')):  # debugging: leave a part out
    for k in [k for k in A if drop in k]:
        A[k] = torch.zeros_like(A[k])
ad_path = os.path.join(WORK, 'ckpt_final.safetensors')
save_file({k: v.contiguous() for k, v in A.items()}, ad_path)
json.dump({'version': 3, 'core_start': CS, 'core_end': CE, 'coda_lora_layers': NCODA, 't_max': TMAX, 'lora_alpha': ALPHA,
           'mode': 'gated_workspace'}, open(os.path.join(WORK, 'ckpt_final.json'), 'w'))


# --- the reference: the adapter on the transformers model ---------------------------------------------------------
def clamp_slot(idx):
    return max(0, min(idx, NS - 1, TMAX - 2))


def rmsnorm4(x, w):  # per hc stream, weight 1-centred (version 3)
    x4 = x.reshape(*x.shape[:-1], HC, D)
    y = x4 * torch.rsqrt(x4.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (y * w.reshape(HC, D)).reshape(x.shape)


state = {'pass': 0, 'p': 0, 'r': 0, 'coda': False}
tm = hf.model


def lora_delta(il, s, x):
    pre = f'core_steps.{il - CS}.layer.' if il < CE else f'coda.{il - CE}.'
    a, b = A[pre + s + '.lora_a'], A[pre + s + '.lora_b']
    h = x @ a.T
    if il < CE:
        h = h * (1.0 + A[pre + s + '.pass_delta'][state['p']] + A[pre + s + '.rem_delta'][state['r']])
    return (h @ b.T) * (ALPHA / R)


def active(il):
    return (CS <= il < CE and state['pass'] >= 1) or (il >= CE and state['coda'])


for il in range(CS, CE + NCODA):
    layer = tm.layers[il]
    for s in site_dims:
        pre = f'core_steps.{il - CS}.layer.' if il < CE else f'coda.{il - CE}.'
        if pre + s + '.lora_a' not in A:
            continue
        mod = layer
        for part in s.split('.'):
            mod = getattr(mod, part)
        if s == 'mlp.gate':
            def router_fwd(hidden_states, _m=mod, _il=il, _s=s):
                hs = hidden_states.reshape(-1, _m.hidden_dim)
                logits = F.linear(hs, _m.weight)
                if active(_il):
                    logits = logits + lora_delta(_il, _s, hs)
                probs = torch.softmax(logits, dtype=torch.float, dim=-1)
                top, idx = torch.topk(probs, _m.top_k, dim=-1)
                if _m.norm_topk_prob:
                    top = top / top.sum(-1, keepdim=True)
                return logits, top.to(logits.dtype), idx
            mod.forward = router_fwd
        else:
            mod.register_forward_hook(lambda m, inp, out, _il=il, _s=s: out + lora_delta(_il, _s, inp[0]) if active(_il) else out)


def gate(name_base, pass_name, rem_name):
    return A[name_base] + A[pass_name][state['p']] + A[rem_name][state['r']]


class Passthru(torch.nn.Module):
    def forward(self, h, **kw):
        return h


class Core(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.core = torch.nn.ModuleList(layers)
        self.T = 1
        self.cd = None  # Lamplight 0178 LoopCD: (omega, ref 'first'|'prev', rms 'global'|'stream'|'off')
        self.ret_ref = None  # Lamplight 0179: return this reference state ('first'|'prev') instead (the logits readout)

    def forward(self, h, **kw):
        anchor = h
        state['pass'] = 0
        for l in self.core:
            h = l(h, **kw)
        s_prev = h
        s_first = s_ref = h
        T = self.T
        for p in range(1, T):
            state.update({'pass': p, 'p': clamp_slot(p - 1), 'r': clamp_slot(T - 1 - p)})
            e = 'workspace_entry.'
            na = rmsnorm4(anchor, A[e + 'norm_a.weight'])
            ns = rmsnorm4(s_prev, A[e + 'norm_s.weight'])
            a4 = anchor.reshape(*anchor.shape[:-1], HC, D)
            rms_a = torch.sqrt(a4.pow(2).mean(-1, keepdim=True) + 1e-6)
            s_hat = (ns.reshape(a4.shape) * rms_a).reshape(anchor.shape)
            delta = torch.cat([ns, na], -1) @ A[e + 'entry_a'].T @ A[e + 'entry_b'].T
            gs = torch.tanh(gate(e + 'g_state_base', e + 'g_state_pass', e + 'g_state_rem'))
            gm = gate(e + 'g_mix_base', e + 'g_mix_pass', e + 'g_mix_rem')
            x = anchor + gs * (s_hat - anchor) + gm * delta
            for i, l in enumerate(self.core):
                m = f'core_steps.{i}.mixer.'
                u = rmsnorm4(s_prev, A[m + 'norm.weight'])
                d = u @ A[m + 'mix_a'].T @ A[m + 'mix_b'].T
                gg = gate(m + 'gamma', m + 'gamma_pass', m + 'gamma_rem')
                dk = gate(m + 'delta_kappa', m + 'dkappa_pass', m + 'dkappa_rem')
                x = x + dk * x + gg * d
                x = l(x, **kw)
            s_ref, s_prev = s_prev, x
        if self.ret_ref and T >= 2:
            s_prev = s_first if self.ret_ref == 'first' else s_ref
        elif self.cd and T >= 2 and self.cd[2] == 'off':
            om, ref, _ = self.cd
            s_prev = s_prev + om * (s_prev - (s_first if ref == 'first' else s_ref))
        elif self.cd and T >= 2:
            om, ref, how = self.cd
            r = s_first if ref == 'first' else s_ref
            c = s_prev + om * (s_prev - r)
            sh = s_prev.shape if how == 'global' else (*s_prev.shape[:-1], HC, D)
            rms = lambda t: torch.sqrt(t.reshape(sh).pow(2).mean(-1, keepdim=True) + 1e-6)
            s_prev = (c.reshape(sh) * (rms(s_prev) / rms(c))).reshape(s_prev.shape)
        state['pass'] = 0
        state['coda'] = T >= 2
        return s_prev


orig_layers = list(tm.layers)
core_mod = Core(orig_layers[CS:CE])
tm.layers = torch.nn.ModuleList(orig_layers[:CS] + [core_mod] + [Passthru() for _ in range(CS + 1, CE)] + orig_layers[CE:])


def reference(ids, T, cd=None, ret_ref=None):
    core_mod.T, core_mod.cd, core_mod.ret_ref = T, cd, ret_ref
    state.update({'pass': 0, 'p': 0, 'r': 0, 'coda': False})
    with torch.no_grad():
        out = hf(torch.tensor([ids]), use_cache=False).logits[0]
    state['coda'] = False
    return out


# --- Lamplight files ----------------------------------------------------------------------------------------------
CONVERT_WRAPPER = r"""
import sys
src, vocab, argv = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, src); sys.path.insert(0, src + '/gguf-py')
import convert_hf_to_gguf as c
from gguf import GGUFReader, GGUFValueType
def set_vocab(self):
    r = GGUFReader(vocab)
    for f in r.fields.values():
        if not f.name.startswith('tokenizer.'): continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY: self.gguf_writer.add_array(f.name, f.contents())
        else: self.gguf_writer.add_key_value(f.name, f.contents(), t)
c.get_model_class('Qwen4ExpForCausalLM').set_vocab = set_vocab
sys.argv = ['convert_hf_to_gguf.py'] + argv
c.main()
"""
wrapper = os.path.join(WORK, 'convert_wrapper.py')
open(wrapper, 'w').write(CONVERT_WRAPPER)
plain = os.path.join(WORK, 'plain.gguf')
subprocess.check_call([PY, wrapper, SRC, VOCAB, base_hf, '--outfile', plain, '--outtype', 'f32', '--no-mtp'])
looped = {}
for n in (3, 4):
    looped[n] = os.path.join(WORK, f'looped{n}.gguf')
    subprocess.check_call([PY, os.path.join(SRC, 'lamplight', 'tools', 'loop_adapter_gguf.py'), '--base', plain,
                           '--adapter', ad_path, '--out', looped[n], '--passes', str(n)])

exe = os.path.join(WORK, 'loop-check')
subprocess.check_call(['c++', '-std=c++17', '-O1', os.path.join(HERE, 'qwen35-loop-check.cpp'), '-o', exe,
                       '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                       '-L', BIN, '-lllama', '-lggml', '-lggml-base', f'-Wl,-rpath,{BIN}'])

rng = np.random.default_rng(4)
ids = rng.integers(0, 5000, 37).tolist()
words = os.path.join(WORK, 'words.txt')
open(words, 'w').write(' '.join(map(str, ids)))
S = len(ids)


def engine(gguf, mode, env, exact=True):
    # exact: keys and values in F32 and no flash attention, so only float32 sums in another order differ from the
    # reference (a random loop magnifies half-precision attention noise many times over)
    out = os.path.join(WORK, 'out.f32')
    base_env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_LOOP_') and k != 'LOOP_CHECK_KV_F32'}
    if exact:
        base_env['LOOP_CHECK_KV_F32'] = '1'
    r = subprocess.run([exe, gguf, words, mode, out], capture_output=True, text=True, env={**base_env, **env})
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-2500:])
        return None
    return torch.from_numpy(np.fromfile(out, np.float32).reshape(S, n_vocab))


def compare(name, got, ref):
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


refs = {n: reference(ids, n) for n in (1, 2, 3, 4)}
if os.environ.get('Q4LOOP_F64'):
    hf.double()
    for k in A:
        A[k] = A[k].double()
    for n in (1, 2, 3, 4):
        r64 = reference(ids, n).float()
        print(f'     float32 reference against float64, {n} passes: max diff {(r64 - refs[n]).abs().max().item():.1e}')
    hf.float()
    for k in A:
        A[k] = A[k].float()
check('2 passes differ from 1 (the loop does something)', (refs[1] - refs[2]).abs().max().item() > 1e-2,
      f'{(refs[1] - refs[2]).abs().max().item():.2e}')
check('3 passes differ from 2', (refs[3] - refs[2]).abs().max().item() > 1e-2, f'{(refs[3] - refs[2]).abs().max().item():.2e}')
compare('plain file = transformers (no loop)', engine(plain, 'batch', {}), refs[1])
for n in (1, 2, 3):
    for mode in ('batch', 'single', 'split:13'):
        compare(f'{n} passes, {mode}: odds = reference', engine(looped[3], mode, {'LLAMA_LOOP_PASSES': str(n)}), refs[n])
for mode in ('batch', 'single'):
    compare(f'4 passes (past t_max), {mode}: odds = reference', engine(looped[4], mode, {}), refs[4])

got_f16 = engine(looped[3], 'batch', {'LLAMA_LOOP_PASSES': '2'}, exact=False)
if got_f16 is None:
    check('2 passes with the default settings (F16 keys and values, flash attention) runs', False, 'engine failed')
else:
    st = (got_f16.argmax(-1) == refs[2].argmax(-1)).float().mean().item()
    check('2 passes with the default settings (F16 keys and values, flash attention): same top word >= 95%', st >= 0.95, f'{st:.0%}')
got_plain, got_one = engine(plain, 'batch', {}), engine(looped[3], 'batch', {'LLAMA_LOOP_PASSES': '1'})
check('1 pass = the plain file, bit for bit', got_plain is not None and got_one is not None and torch.equal(got_plain, got_one),
      '' if got_plain is None or got_one is None else f'max diff {(got_plain - got_one).abs().max().item():.1e}')

# Lamplight 0178 LoopCD: the core's exit nudged along the last pass's change, RMS matched, before the coda
for n, om, ref, how in ((2, 0.3, 'prev', 'global'), (3, 0.3, 'prev', 'global'), (3, 0.5, 'first', 'stream')):
    env = {'LLAMA_LOOP_PASSES': str(n), 'LLAMA_LOOP_CD': str(om), 'LLAMA_LOOP_CD_REF': ref, 'LLAMA_LOOP_CD_RMS': how}
    rcd = reference(ids, n, (om, ref, how))
    if n == 2 and how == 'global':
        check('LoopCD changes the odds', (rcd - refs[2]).abs().max().item() > 1e-3, f'{(rcd - refs[2]).abs().max().item():.2e}')
    for mode in ('batch', 'single'):
        compare(f'LoopCD omega {om}, {n} passes, reference {ref}, RMS {how}, {mode}: odds = reference', engine(looped[3], mode, env), rcd)
# Lamplight 0179: the paper's own hidden form (no RMS match), and LoopCD-Logits: z' = z_T + omega (z_T - z_ref), z_ref read
# out from the reference state through the layers after the core (their own cache slots), optionally adaptive per word
rcd = reference(ids, 2, (0.5, 'first', 'off'))
compare('LoopCD hidden, RMS off (the paper), 2 passes: odds = reference',
        engine(looped[3], 'batch', {'LLAMA_LOOP_PASSES': '2', 'LLAMA_LOOP_CD': '0.5', 'LLAMA_LOOP_CD_REF': 'first', 'LLAMA_LOOP_CD_RMS': 'off'}), rcd)
for n, om, ref, adapt in ((2, 0.5, 'first', False), (3, 0.5, 'first', False), (3, 1.5, 'prev', True)):
    zr, z1 = refs[n], reference(ids, n, None, ref)
    if adapt:
        top = torch.softmax(zr.double(), -1).topk(2, -1).values
        w = (om * (1 - (top[:, 0] - top[:, 1]))).float()[:, None]
    else:
        w = om
    want = zr + w * (zr - z1)
    if n == 2 and not adapt:
        check('LoopCD-Logits changes the odds', (want - zr).abs().max().item() > 1e-3, f'{(want - zr).abs().max().item():.2e}')
    env = {'LLAMA_LOOP_PASSES': str(n), 'LLAMA_LOOP_CD': str(om), 'LLAMA_LOOP_CD_REF': ref, 'LLAMA_LOOP_CD_MODE': 'logits'}
    if adapt:
        env['LLAMA_LOOP_CD_ADAPT'] = '1'
    for mode in ('batch', 'single', 'split:13'):
        compare(f'LoopCD-Logits omega {om}{" adaptive" if adapt else ""}, {n} passes, reference {ref}, {mode}: odds = reference',
                engine(looped[3], mode, env), want)
got_cdl1 = engine(looped[3], 'batch', {'LLAMA_LOOP_PASSES': '1', 'LLAMA_LOOP_CD': '0.5', 'LLAMA_LOOP_CD_MODE': 'logits'})
check('LoopCD-Logits does nothing at 1 pass', got_cdl1 is not None and got_one is not None and torch.equal(got_cdl1, got_one))
got_cd1 = engine(looped[3], 'batch', {'LLAMA_LOOP_PASSES': '1', 'LLAMA_LOOP_CD': '0.3'})
check('LoopCD does nothing at 1 pass', got_cd1 is not None and got_one is not None and torch.equal(got_cd1, got_one))

q8 = os.path.join(WORK, 'looped-q8_0.gguf')
rq = subprocess.run([os.path.join(BIN, 'llama-quantize'), looped[3], q8, 'q8_0'], capture_output=True, text=True)
loop_types = {t.name: t.tensor_type.name for t in GGUFReader(q8).tensors if 'loop_' in t.name} if rq.returncode == 0 else {}
check('q8_0 keeps every loop tensor in F32', bool(loop_types) and set(loop_types.values()) == {'F32'}, str(sorted(set(loop_types.values()))))
got_q8 = engine(q8, 'batch', {'LLAMA_LOOP_PASSES': '2'}) if loop_types else None
if got_q8 is None:
    check('q8_0 looped file runs', False, 'engine failed')
else:
    st = (got_q8.argmax(-1) == refs[2].argmax(-1)).float().mean().item()
    check('q8_0 looped file runs and mostly agrees (same top word >= 90%)', st >= 0.9, f'{st:.0%}')

print(f'\n{"ALL PASS" if not fails else f"{fails} FAILED"}')
sys.exit(1 if fails else 0)
