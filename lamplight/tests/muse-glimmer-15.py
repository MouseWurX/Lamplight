#!/usr/bin/env python3
# Lamplight 0352 muse-glimmer-15: Muse Glimmer 1.5's vision and video (projector muse-glimmer-1.5), ported from
# llama.cpp #35153, #35170 and #35195. Processor only, no real weights: a tiny made-up Glimmer 1.5 (transformers'
# own classes, through trainable-roundtrip.py) is converted with Lamplight's converter and run by llama-mtmd-cli.
# Usage: muse-glimmer-15.py <Lamplight checkout, built: llama-mtmd-cli, test-mtmd-impl> [work]
# Needs: python with torch + transformers (5.27 has MuseGlimmer), ffmpeg on PATH.
# Checks:
#   the converter writes projector muse-glimmer-1.5 and both temporal slabs (v.patch_embd.weight, .weight.1);
#   1.5 file: a picture runs (3 chunks); a 2 s video runs as 2 frame pairs (5 chunks:
#     <|vid_start|>Time: 0.0s, pair, <|vid_frame_separator|>Time: 1.2s, pair, <|vid_end|>);
#   the same tower as a 1.0 file (projector muse-glimmer, split slabs) and as an old folded 1.0 file (one summed
#     slab, no .1) still runs a picture;
#   test-mtmd-impl: Glimmer's frame picks match torch.linspace(...).long().
import os, re, shutil, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='glimmer15-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402
import numpy as np  # noqa: E402

fails = 0
def check(name, ok, info=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok else f'  [{info}]')); fails += 0 if ok else 1

def copy_gguf(src, dst, kv=None, tensors=None, vocab=False):
    """Copy a GGUF; kv: {key: (value, type)} overrides; tensors(list of (name, array, type)) -> list; vocab: made-up BPE."""
    r = GGUFReader(src)
    w = GGUFWriter(dst, r.fields['general.architecture'].contents())
    skip = {'GGUF.version', 'GGUF.tensor_count', 'GGUF.kv_count', 'general.architecture'}
    for k, f in r.fields.items():
        if k in skip or (vocab and k.startswith('tokenizer.')):
            continue
        if kv and k in kv:
            w.add_key_value(k, kv[k][0], kv[k][1]); continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), t, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), t)
    if vocab:
        # byte-level BPE, 512 rows like the tiny brain, with Glimmer's media tokens as control tokens
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]; n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        toks = [chr(c) for c in cs]
        sp = ['<|eot|>', '<|eom|>', '<|image_start|>', '<|image_end|>', '<|vid_start|>', '<|vid_end|>',
              '<|vid_frame_separator|>', '<|image|>', '<|begin_of_text|>']
        types = [1] * len(toks) + [3] * len(sp); toks += sp
        while len(toks) < 512:
            toks.append(f'<|filler_{len(toks)}|>'); types.append(3)
        w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('default')
        w.add_token_list(toks); w.add_token_types(types); w.add_token_merges(['Ġ t'])
        w.add_eos_token_id(toks.index('<|eot|>')); w.add_bos_token_id(toks.index('<|begin_of_text|>'))
        w.add_add_bos_token(False)
    ts = [(t.name, np.array(t.data), t.tensor_type) for t in r.tensors]
    if tensors:
        ts = tensors(ts)
    for name, data, typ in ts:
        w.add_tensor(name, data, raw_dtype=typ)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

# 1. tiny Glimmer 1.5 through the converter
rt = os.path.join(WORK, 'rt')
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trainable-roundtrip.py'),
                    'MuseGlimmerForConditionalGeneration@1.5', '--out', rt, '--keep'], capture_output=True, text=True)
fx = os.path.join(rt, 'work', 'MuseGlimmerForConditionalGeneration@1.5')
summ = open(os.path.join(rt, 'summary.tsv')).read() if os.path.exists(os.path.join(rt, 'summary.tsv')) else ''
check('round trip of tiny Glimmer 1.5 (text and tower)', re.search(r'@1\.5\tmuse-glimmer\t(LOSSLESS|NEAR-EXACT)\t', summ) is not None,
      summ.strip()[-300:] or r.stderr[-300:])
mm15 = os.path.join(fx, 'mm-f32.gguf')
rd = GGUFReader(mm15)
check('mmproj projector is muse-glimmer-1.5', rd.fields['clip.vision.projector_type'].contents() == 'muse-glimmer-1.5')
names = {t.name for t in rd.tensors}
check('both temporal slabs kept (v.patch_embd.weight, .weight.1)', {'v.patch_embd.weight', 'v.patch_embd.weight.1'} <= names)

text = os.path.join(WORK, 'text.gguf'); copy_gguf(os.path.join(fx, 'f32.gguf'), text, vocab=True)
mm10 = os.path.join(WORK, 'mm-10.gguf')
copy_gguf(mm15, mm10, kv={'clip.vision.projector_type': ('muse-glimmer', GGUFValueType.STRING)})
def fold(ts):
    d = {n: (a, t) for n, a, t in ts}
    a0, t0 = d.pop('v.patch_embd.weight'); a1, _ = d.pop('v.patch_embd.weight.1')
    return [('v.patch_embd.weight', (a0 + a1).astype(a0.dtype), t0)] + [(n, a, t) for n, (a, t) in d.items()]
mm10f = os.path.join(WORK, 'mm-10-folded.gguf')
copy_gguf(mm15, mm10f, kv={'clip.vision.projector_type': ('muse-glimmer', GGUFValueType.STRING)}, tensors=fold)

# 2. media
img = os.path.join(WORK, 'i.png'); vid = os.path.join(WORK, 'v.mp4')
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=320x240:rate=10', '-t', '2', vid], check=True)
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', vid, '-frames:v', '1', img], check=True)

def run(tag, mm, media):
    log = os.path.join(WORK, f'{tag}.log')
    p = subprocess.run([os.path.join(BIN, 'llama-mtmd-cli'), '-m', text, '--mmproj', mm, '--image', media, '-p', 'describe',
                        '-n', '2', '--temp', '0', '-t', '4', '--chat-template', 'chatml', '-lv', '4'],
                       stdout=subprocess.PIPE, stderr=open(log, 'w'), text=True, env={**os.environ, 'LLAMA_GUPPI': '0'}, timeout=600)
    s = open(log, errors='replace').read()
    totals = [int(x) for x in re.findall(r'encoding mtmd batch, n_chunks = \d+ \(done = \d+, total = (\d+)\)', s)]
    return p.returncode, s, (totals[-1] if totals else None)

rc, s, tot = run('15-image', mm15, img)
check('1.5 picture runs (projector muse-glimmer-1.5, 3 chunks)', rc == 0 and 'muse-glimmer-1.5' in s and tot == 3, f'rc={rc} total={tot}')
rc, s, tot = run('15-video', mm15, vid)
check('1.5 video runs (4 frames: 5 chunks)', rc == 0 and tot == 5, f'rc={rc} total={tot}')
rc, s, tot = run('10-image', mm10, img)
check('1.0 picture runs (split slabs)', rc == 0 and tot == 3, f'rc={rc} total={tot}')
rc, s, tot = run('10f-image', mm10f, img)
check('old folded 1.0 picture runs (one slab)', rc == 0 and tot == 3, f'rc={rc} total={tot}')

# 3. frame picks
p = subprocess.run([os.path.join(BIN, 'test-mtmd-impl')], capture_output=True, text=True)
out = p.stdout + p.stderr
check('test-mtmd-impl: Glimmer frame picks', re.search(r'test_video_frame_indices_muse_glimmer \(\d+ assertion\(s\)\)\s+\[PASS\]', out) is not None,
      out[-300:])

print('ALL PASS' if fails == 0 else f'{fails} FAILED'); print('work:', WORK)
sys.exit(1 if fails else 0)
