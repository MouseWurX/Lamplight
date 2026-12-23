#!/usr/bin/env python3
# Lamplight 0351 test: route ahead (LLAMA_MOE_ROUTE_AHEAD=1) on a tiny made-up Mistral Nano 5 (nemochonk) brain.
# Its shortcut MoE picks its experts from the layer's input, before the mixer, so the expert cache can upload the misses
# while the mixer runs. Only where experts sit changes, never which are used: the words must be identical. The cache
# needs a card, so a stand-in card runs on this machine (ggml-rpc-server; build the checkout with GGML_RPC=ON).
# The speed can only be seen on a real card.
#   python3 lamplight/tests/moe-route-ahead.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
import os, re, subprocess, sys, tempfile, time
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: moe-route-ahead.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='route-ahead-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

def make_nemochonk(out):
    vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'))
    D, H, HD, E, USED, FF, FFE, LAT = 64, 4, 32, 16, 4, 64, 256, 32
    SH, SS, SV, R, K = 2, 128, 128, 3, 4           # GDP heads, state, inner (64 a head), Householder steps, conv
    IH, IK = 2, 16                                 # indexer heads, key length
    kinds = ['recr', 'attn', 'recr', 'attn']       # layer 0 dense FFN, the others MoE
    L = len(kinds)
    w = GGUFWriter(out, 'nemochonk')
    a = 'nemochonk'
    w.add_context_length(4096); w.add_embedding_length(D); w.add_block_count(L)
    w.add_array(f'{a}.feed_forward_length', [FF] + [0]*(L-1))
    w.add_head_count(H); w.add_array(f'{a}.attention.head_count_kv', [1 if k == 'attn' else 0 for k in kinds])
    w.add_key_length(HD); w.add_value_length(HD)
    w.add_layer_norm_rms_eps(1e-6); w.add_layer_norm_eps(1e-5)
    w.add_uint32(f'{a}.attention.indexer.head_count', IH); w.add_uint32(f'{a}.attention.indexer.key_length', IK)
    w.add_uint32(f'{a}.attention.indexer.top_k', 8)
    w.add_uint32(f'{a}.ssm.conv_kernel', K); w.add_uint32(f'{a}.ssm.inner_size', SV); w.add_uint32(f'{a}.ssm.state_size', SS)
    w.add_uint32(f'{a}.ssm.time_step_rank', SH); w.add_uint32(f'{a}.ssm.group_count', SH)
    w.add_uint32(f'{a}.hyper_connection.count', 3); w.add_uint32(f'{a}.moe_latent_size', LAT)
    w.add_expert_count(E); w.add_expert_used_count(USED); w.add_uint32(f'{a}.expert_shared_count', 1)
    w.add_float32(f'{a}.expert_weights_scale', 2.0); w.add_bool(f'{a}.expert_weights_norm', True)
    w.add_uint32(f'{a}.expert_gating_func', 2)
    w.add_array(f'{a}.expert_feed_forward_length', [0] + [FFE]*(L-1))
    w.add_string(f'{a}.router_bias_space', 'logit')
    w.add_file_type(0)
    n_vocab = 0
    for f in vocab.fields.values():
        if not f.name.startswith('tokenizer.'): continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            vals = f.contents(); w.add_array(f.name, vals)
            if f.name == 'tokenizer.ggml.tokens': n_vocab = len(vals)
        else:
            w.add_key_value(f.name, f.contents(), t)
    rng = np.random.default_rng(3)
    def r(*shape, s=0.08): return (rng.standard_normal(shape) * s).astype(np.float32)
    def ones(n): return np.ones(n, np.float32)
    w.add_tensor('token_embd.weight', r(n_vocab, D, s=0.5))
    w.add_tensor('output_norm.weight', ones(D))
    w.add_tensor('output.weight', r(n_vocab, D, s=0.5))
    w.add_tensor('hc_head_read.weight', r(3, s=0.5))
    d = SS*SH
    for i, k in enumerate(kinds):
        p = f'blk.{i}.'
        w.add_tensor(p+'attn_norm.weight', ones(D))
        w.add_tensor(p+'hc_attn_read.weight', r(3, s=0.5)); w.add_tensor(p+'hc_attn_write.weight', r(3, s=0.5))
        w.add_tensor(p+'hc_attn_mix.weight', (np.eye(3) + r(3, 3, s=0.05)).astype(np.float32))
        if k == 'recr':
            w.add_tensor(p+'attn_q.weight', r(d, D)); w.add_tensor(p+'attn_k.weight', r(d*R, D)); w.add_tensor(p+'attn_v.weight', r(SV*R, D))
            w.add_tensor(p+'attn_output.weight', r(D, SV)); w.add_tensor(p+'attn_gate.weight', r(SV, D))
            w.add_tensor(p+'ssm_conv1d.weight', r(d + R*(d + SV), K, s=0.3))
            w.add_tensor(p+'ssm_alpha.weight', r(SH, D)); w.add_tensor(p+'ssm_beta.weight', r(SH*R, D))
            w.add_tensor(p+'ssm_a.weight', -np.abs(r(SH, s=0.5))); w.add_tensor(p+'ssm_dt.bias', r(SH, s=0.5)); w.add_tensor(p+'ssm_norm.weight', ones(SV))
        else:
            w.add_tensor(p+'attn_q.weight', r(HD*H, D)); w.add_tensor(p+'attn_k.weight', r(HD, D)); w.add_tensor(p+'attn_v.weight', r(HD, D))
            w.add_tensor(p+'attn_output.weight', r(D, HD*H))
            w.add_tensor(p+'indexer.q_norm.weight', ones(D)); w.add_tensor(p+'indexer.q_norm.bias', r(D))
            w.add_tensor(p+'indexer.k_norm.weight', ones(IK)); w.add_tensor(p+'indexer.k_norm.bias', r(IK))
            w.add_tensor(p+'indexer.attn_q_b.weight', r(IK*IH, D)); w.add_tensor(p+'indexer.attn_k.weight', r(IK, D))
            w.add_tensor(p+'indexer.proj.weight', r(IH, D))
        w.add_tensor(p+'ffn_norm.weight', ones(D))
        w.add_tensor(p+'hc_ffn_read.weight', r(3, s=0.5)); w.add_tensor(p+'hc_ffn_write.weight', r(3, s=0.5))
        w.add_tensor(p+'hc_ffn_mix.weight', (np.eye(3) + r(3, 3, s=0.05)).astype(np.float32))
        if i == 0:
            w.add_tensor(p+'ffn_up.weight', r(FF, D)); w.add_tensor(p+'ffn_down.weight', r(D, FF))
        else:
            w.add_tensor(p+'hc_moe_read.weight', r(3, s=0.5)); w.add_tensor(p+'ffn_pre_exp_norm.weight', ones(D))
            w.add_tensor(p+'ffn_gate_inp.weight', r(E, D, s=0.6)); w.add_tensor(p+'exp_probs_b.bias', r(E, s=0.1))
            w.add_tensor(p+'ffn_latent_down.weight', r(LAT, D)); w.add_tensor(p+'ffn_latent_up.weight', r(D, LAT))
            w.add_tensor(p+'ffn_routed_norm.weight', ones(LAT))
            w.add_tensor(p+'ffn_up_exps.weight', r(E, FFE, LAT, s=0.3)); w.add_tensor(p+'ffn_down_exps.weight', r(E, LAT, FFE, s=0.3))
            w.add_tensor(p+'ffn_up_shexp.weight', r(FFE, D)); w.add_tensor(p+'ffn_down_shexp.weight', r(D, FFE))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'nemochonk-tiny.gguf')
if not os.path.exists(brain): make_nemochonk(brain)
prompt = os.path.join(WORK, 'prompt.txt')
with open(prompt, 'w') as f: f.write(' '.join(f'word{i}' for i in range(120)))
PORT = 50251
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def run(env, share='0', rpc_on=True):
    args = [os.path.join(BIN, 'llama-completion'), '-m', brain, '-f', prompt, '-n', '48', '-c', '2048', '-no-cnv', '--temp', '0', '-t', '2', '-lv', '4']
    if rpc_on:
        args += ['--rpc', f'127.0.0.1:{PORT}', '-ngl', '99', '--n-cpu-moe', '4', '--moe-cache-mib', '1', '--moe-cache-cpu-share', share]
    r = subprocess.run(args, capture_output=True, text=True, errors='replace', env={**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_MOE_CACHE_LOG_EVERY': '1000000', **env}, timeout=600)
    ra = re.findall(r'routed ahead: (\d+) lookups, (\d+) experts uploaded', r.stderr)
    return r.returncode, r.stdout, r.stderr, ((int(ra[-1][0]), int(ra[-1][1])) if ra else (-1, -1))
try:
    code, plain, err, _ = run({}, rpc_on=False)
    check('the made-up brain answers on the processor alone', code == 0 and len(plain) > 0, err[-600:])
    # Lamplight 0364: GUPPI sets LLAMA_KQ_MASK_POS=1 (0026: positions instead of the mask table), which the indexer can't read
    code, out, err, _ = run({'LLAMA_KQ_MASK_POS': '1'}, rpc_on=False)
    check('0364: LLAMA_KQ_MASK_POS=1 stands down for this brain: no assert, the same words', code == 0 and out == plain, err[-600:])
    code, base, err, _ = run({})
    check('the expert cache answers without routing ahead, the same words as the processor alone', code == 0 and base == plain, err[-600:])
    code, out, err, (n1, up1) = run({'LLAMA_MOE_ROUTE_AHEAD': '1', 'LLAMA_MOE_ROUTE_AHEAD_INLINE': '1'})
    check('routing ahead says it is on', 'routes ahead' in err, err[-600:])
    check('route-ahead lookups run and upload experts', n1 > 0 and up1 > 0, f'{n1} lookups, {up1} up')
    check('the same words routing ahead (inline)', code == 0 and out == base, (out[-200:], base[-200:]))
    code, out, err, (n2, up2) = run({'LLAMA_MOE_ROUTE_AHEAD': '1'})
    check('on a second stream: the same words (or no lookups where the stand-in card has none)', code == 0 and out == base, err[-600:])
    # Lamplight 0389: with the drive tier, guesses on the drive alone are left to it (every miss: LLAMA_MOE_DRIVE_ALL)
    DR = {'LLAMA_MOE_ROUTE_AHEAD': '1', 'LLAMA_MOE_ROUTE_AHEAD_INLINE': '1', 'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1'}
    code, out, err, (n3, up3) = run(DR)
    sk = re.findall(r'guessed ahead: (\d+) experts on the drive alone left to the drive tier', err)
    check('0389: with the drive tier, guesses on the drive alone are left to it (none uploaded ahead), the same words',
          code == 0 and out == base and n3 > 0 and up3 == 0 and sk and int(sk[-1]) > 0, (n3, up3, sk, err[-400:]))
    code, out, err, (n4, up4) = run({**DR, 'LLAMA_MOE_LOOKAHEAD_DRIVE_SKIP': '0'})
    check('0389: LLAMA_MOE_LOOKAHEAD_DRIVE_SKIP=0 uploads them from the map as before, the same words', code == 0 and out == base and up4 > 0, (n4, up4))
    code, out, err, _ = run({'LLAMA_MOE_ROUTE_AHEAD': '1'}, share='1')
    check('with the CPU share above 0 it says NOT USED and answers', code == 0 and 'ROUTE_AHEAD NOT USED' in err, err[-400:])
    code, out, err, _ = run({'LLAMA_MOE_ROUTE_AHEAD': '1', 'LLAMA_MOE_LOOKAHEAD': '4'})
    check('beside LLAMA_MOE_LOOKAHEAD it says NOT USED and answers the same', code == 0 and 'ROUTE_AHEAD NOT USED' in err and out == base, err[-400:])
    # Lamplight 0365: a long read (in-place zone, 0071) then writing, with routing ahead: no slot of the zone is given away
    # before the zone is handed back (rented L40S: GGML_ASSERT(lru.key_of[s] < 0) in ip_end on a 1,260-word prompt)
    longp = os.path.join(WORK, 'long.txt')
    open(longp, 'w').write(' '.join(f'word {i}' for i in range(400)))
    def run_long(env):
        args = [os.path.join(BIN, 'llama-completion'), '-m', brain, '-f', longp, '-n', '32', '-c', '2048', '-b', '256', '-ub', '256',
                '-no-cnv', '--temp', '0', '-t', '2', '-lv', '4', '--rpc', f'127.0.0.1:{PORT}', '-ngl', '99', '--n-cpu-moe', '4',
                '--moe-cache-mib', '8', '--moe-cache-cpu-share', '0']
        r = subprocess.run(args, capture_output=True, text=True, errors='replace', env={**os.environ, 'LLAMA_GUPPI': '0', **env}, timeout=600)
        return r.returncode, r.stdout, r.stderr
    c0, o0, e0 = run_long({})
    c1, o1, e1 = run_long({'LLAMA_MOE_ROUTE_AHEAD': '1'})
    check('0365: a long read in place, then writing with routing ahead: no assert, the same words',
          c0 == 0 and c1 == 0 and o0 == o1 and 'in-place long reads: 1 reads' in e1 and 'routed ahead' in e1, (e1[-600:], o0[-120:], o1[-120:]))
finally:
    rpc.kill()
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
