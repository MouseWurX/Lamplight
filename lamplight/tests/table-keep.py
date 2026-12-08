#!/usr/bin/env python3
# Lamplight 0305 test: a live row mask for a qwen4exp brain's word-pair table (LLAMA_TABLE_KEEP, Models ask A11).
#  - every row kept gives the same words as no key, with LLAMA_TABLE_DIRECT=1 on and off, from text, .u32 and .bits lists
#  - a mask that drops rows gives exactly the words of a copy of the brain whose dropped rows are zeros in the file
#    (memory map and table window), from a text list, a .bits list, tiles of 16 and a TOP cut of an ordered list
#  - --table-keep FILE works like the key; a list that can't be read stops the load
#   python3 lamplight/tests/table-keep.py <llama.cpp checkout with the patches, built with LLAMA_BUILD_TESTS=ON> [work folder]
import os, re, shutil, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: table-keep.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='tk-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader

brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
prompt = os.path.join(WORK, 'prompt.txt')
with open(prompt, 'w') as f:
    f.write(' '.join(f'word{i}' for i in range(300)))

def table_of(path):
    for t in GGUFReader(path).tensors:
        if t.name == 'per_layer_token_embd.weight':
            return t
    sys.exit('the tiny brain has no per_layer_token_embd')

# the tiny brain's table is too quiet to change its words; a copy with the table 40 times louder lets the test see
# every dropped row
loud = os.path.join(WORK, 'qwen4exp-loud.gguf')
if not os.path.exists(loud):
    shutil.copyfile(brain, loud)
    t = table_of(loud)
    assert t.tensor_type.name == 'F32', t.tensor_type.name
    with open(loud, 'r+b') as f:
        f.seek(t.data_offset)
        a = np.frombuffer(f.read(t.n_bytes), dtype='<f4') * 40.0
        f.seek(t.data_offset)
        f.write(a.astype('<f4').tobytes())
brain = loud

T = table_of(brain)
N = int(T.shape[1])                       # rows (gguf-py lists ne0 first)
ROW = T.n_bytes // N
print(f'table: {N} rows of {ROW} bytes, {T.tensor_type.name}')

def zeroed_copy(name, keep_rows):
    # the brain with every row not in keep_rows written as zeros
    out = os.path.join(WORK, name)
    shutil.copyfile(brain, out)
    t = table_of(out)
    off = t.data_offset
    with open(out, 'r+b') as f:
        for r in range(N):
            if r not in keep_rows:
                f.seek(off + r * ROW)
                f.write(b'\0' * ROW)
    return out

fails = 0
def run(env, extra=(), model=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_TABLE_')}
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', model or brain, '-f', prompt, '-n', '32', '-c', '2048', '-fa', 'on',
                        '-no-cnv', '--temp', '0', '-t', '2', '--lazy-mode', 'on', '-lv', '4', *extra],
                       capture_output=True, text=True, env={**e, **env}, timeout=300)
    return r.returncode, r.stdout, r.stderr
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def kept_of(err):
    m = re.search(r'keeps (\d+) of (\d+) rows', err)
    return (int(m.group(1)), int(m.group(2))) if m else None
def dropped_of(err):
    m = re.search(r'table keep: (\d+) of (\d+) lookups', err)
    return (int(m.group(1)), int(m.group(2))) if m else None

def write(name, text=None, data=None):
    p = os.path.join(WORK, name)
    with open(p, 'w' if text is not None else 'wb') as f:
        f.write(text if text is not None else data)
    return p

DIRECT = ({}, {'LLAMA_TABLE_DIRECT': '1', 'LLAMA_TABLE_DIRECT_MIB': '0.04'})
code, base, _ = run({})
check('no key answers', code == 0 and len(base) > 0)
code, base_d, _ = run(DIRECT[1])
check('no key, table window, same words', code == 0 and base_d == base)

# 1) every row kept: the same words
all_txt  = write('all.txt', f'# every row\n0-{N-1}\n')
all_u32  = write('all.u32', data=np.arange(N, dtype='<u4').tobytes())
all_bits = write('all.bits', data=np.packbits(np.ones(N, dtype=np.uint8), bitorder='little').tobytes())
for lname, lp in (('text', all_txt), ('.u32', all_u32), ('.bits', all_bits)):
    for dname, d in zip(('map', 'window'), DIRECT):
        code, out, err = run({**d, 'LLAMA_TABLE_KEEP': lp})
        k = kept_of(err)
        check(f'every row kept ({lname}, {dname}) gives the same words', code == 0 and k == (N, N) and out == base,
              f'exit {code}' if code else f'kept {k}' if k != (N, N) else 'different words')
code, out, err = run({'LLAMA_TABLE_KEEP': all_u32, 'LLAMA_TABLE_KEEP_TOP': '100'})
check('every row kept with TOP=100 gives the same words', code == 0 and out == base)

# 2) dropped rows read as zeros: the same words as a copy whose dropped rows are zeros
rng = np.random.default_rng(7)
half = set(int(r) for r in rng.choice(N, N // 2, replace=False))
z_half = zeroed_copy('half-zero.gguf', half)
code, zout, _ = run({}, model=z_half)
check('the half-zeroed copy answers', code == 0 and len(zout) > 0)
check('the half-zeroed copy writes other words than the brain (so the test can tell)', zout != base)
half_txt  = write('half.txt', ', '.join(str(r) for r in sorted(half)))
bits = np.zeros(N, dtype=np.uint8); bits[sorted(half)] = 1
half_bits = write('half.bits', data=np.packbits(bits, bitorder='little').tobytes())
for lname, lp in (('text', half_txt), ('.bits', half_bits)):
    for dname, d in zip(('map', 'window'), DIRECT):
        code, out, err = run({**d, 'LLAMA_TABLE_KEEP': lp})
        k, dr = kept_of(err), dropped_of(err)
        check(f'half the rows kept ({lname}, {dname}) gives the zeroed copy\'s words', code == 0 and k == (len(half), N) and out == zout,
              f'exit {code}' if code else f'kept {k}' if k != (len(half), N) else 'different words')
        check(f'half the rows kept ({lname}, {dname}) says lookups were dropped', dr is not None and 0 < dr[0] < dr[1], str(dr))

# tiles of 16: keep every other tile
tiles = list(range(0, (N + 15) // 16, 2))
rows_t = set(r for t in tiles for r in range(t * 16, min(N, t * 16 + 16)))
z_t = zeroed_copy('tiles-zero.gguf', rows_t)
_, ztout, _ = run({}, model=z_t)
code, out, err = run({'LLAMA_TABLE_KEEP': write('tiles.txt', '\n'.join(map(str, tiles))), 'LLAMA_TABLE_KEEP_TILE': '16'})
check('every other tile of 16 kept gives the zeroed copy\'s words', code == 0 and kept_of(err) == (len(rows_t), N) and out == ztout,
      f'exit {code}, kept {kept_of(err)}')

# TOP: an ordered list (here: last rows first) cut at 25%
order = np.arange(N - 1, -1, -1, dtype='<u4')
q = -(-N // 4)
rows_q = set(int(r) for r in order[:q])
z_q = zeroed_copy('top-zero.gguf', rows_q)
_, zqout, _ = run({}, model=z_q)
code, out, err = run({**DIRECT[1], 'LLAMA_TABLE_KEEP': write('order.u32', data=order.tobytes()), 'LLAMA_TABLE_KEEP_TOP': '25'})
check('TOP=25 of an ordered .u32 list keeps its first quarter (window)', code == 0 and kept_of(err) == (q, N) and out == zqout,
      f'exit {code}, kept {kept_of(err)}')

# 3) the flag, a broken list, off
code, out, err = run({}, ('--table-keep', half_txt))
check('--table-keep FILE works like the key', code == 0 and out == zout and kept_of(err) == (len(half), N))
code, out, err = run({'LLAMA_TABLE_KEEP': os.path.join(WORK, 'no-such-list.txt')})
check('a list that can\'t be read stops the load', code != 0 and "can't be opened" in err)
code, out, err = run({'LLAMA_TABLE_KEEP': write('bad.txt', '1 2 x')})
check('a list with a bad id stops the load', code != 0 and 'not an id' in err)
code, out, err = run({'LLAMA_TABLE_KEEP': ''})
check('an empty key leaves it off', code == 0 and out == base and 'table keep' not in err)
help_out = subprocess.run([os.path.join(BIN, 'llama-completion'), '--help'], capture_output=True, text=True).stdout
check('--help names the key', 'LLAMA_TABLE_KEEP' in help_out and 'LLAMA_TABLE_KEEP_TOP' in help_out)
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
