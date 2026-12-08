#!/usr/bin/env python3
# Lamplight 0306 test: the busiest rows of a qwen4exp brain's word-pair table kept in RAM, the rest read on demand
# (LLAMA_TABLE_HOT, Models ask A13). Speed only: the words must not change.
#  - every row hot, a ranking from LLAMA_TABLE_COUNT cut by LLAMA_TABLE_HOT_MIB or LLAMA_TABLE_HOT_TOP, tiles of 16, with a
#    tiny window that keeps giving pages back: the same words as the memory map; the hot pages are never given back
#  - LLAMA_TABLE_HOT_COUNTS (pages by summed reads), 1 and 16 reader threads, the old faulting pages: the same words
#  - the hot list alone turns the window on; with --lazy-mode off it says NOT USED; --table-hot FILE works like the key
#   python3 lamplight/tests/table-hot.py <llama.cpp checkout with the patches, built with LLAMA_BUILD_TESTS=ON> [work folder]
import os, re, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: table-hot.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='th-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
import numpy as np

brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
# the tiny brain's table is too quiet to change its words; a copy with the table 40 times louder shows any wrong row
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
from gguf import GGUFReader
loud = os.path.join(WORK, 'qwen4exp-loud.gguf')
if not os.path.exists(loud):
    import shutil
    shutil.copyfile(brain, loud)
    t = next(t for t in GGUFReader(loud).tensors if t.name == 'per_layer_token_embd.weight')
    with open(loud, 'r+b') as f:
        f.seek(t.data_offset)
        a = np.frombuffer(f.read(t.n_bytes), dtype='<f4') * 40.0
        f.seek(t.data_offset)
        f.write(a.astype('<f4').tobytes())
brain = loud
prompt = os.path.join(WORK, 'prompt.txt')
with open(prompt, 'w') as f:
    f.write(' '.join(f'word{i}' for i in range(300)))

fails = 0
def run(env, extra=()):
    e = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_TABLE_')}
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', brain, '-f', prompt, '-n', '32', '-c', '2048', '-fa', 'on',
                        '-no-cnv', '--temp', '0', '-t', '2', '--lazy-mode', 'on', '-lv', '4', *extra],
                       capture_output=True, text=True, env={**e, **env}, timeout=300)
    return r.returncode, r.stdout, r.stderr
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def write(name, data):
    p = os.path.join(WORK, name)
    with open(p, 'wb') as f:
        f.write(data)
    return p
def hot_of(err):   # (hot rows taken, rows listed, pages) from the load line; pages kept from the close line
    m = re.search(r'(\d+) of (\d+) hot rows on (\d+) pages', err)
    k = re.search(r'(\d+) hot pages kept', err)
    return (tuple(map(int, m.groups())) if m else None), (int(k.group(1)) if k else None)
def given_back(err):
    m = re.search(r'(\d+) pages given back', err)
    return int(m.group(1)) if m else None

code, base, _ = run({})
check('the memory map answers', code == 0 and len(base) > 0)
cnt = os.path.join(WORK, 'count.u32')
code, out, err = run({'LLAMA_TABLE_COUNT': cnt})
c = np.fromfile(cnt, dtype='<u4')
N = c.size
check('LLAMA_TABLE_COUNT gives a ranking (0305)', code == 0 and out == base and N > 0 and c.sum() > 0)
used = np.nonzero(c)[0]
ranked = write('ranked.u32', np.array(sorted(used, key=lambda r: (-int(c[r]), int(r))), dtype='<u4').tobytes())
every = write('every.u32', np.arange(N, dtype='<u4').tobytes())
TINY = {'LLAMA_TABLE_DIRECT_MIB': '0.04'}

code, out, err = run({**TINY, 'LLAMA_TABLE_HOT': every, 'LLAMA_TABLE_HOT_MIB': '64'})
(h, kept) = hot_of(err)
check('every row hot gives the same words (and turns the window on by itself)', code == 0 and out == base and 'read on demand' in err,
      f'exit {code}' if code else 'no window' if 'read on demand' not in err else 'different words')
check('every row hot: all listed rows taken and their pages kept', h is not None and h[0] == N and h[1] == N and kept == h[2], f'{h} kept {kept}')

code, out, err = run({**TINY, 'LLAMA_TABLE_HOT': ranked, 'LLAMA_TABLE_HOT_MIB': str(2 * 4096 / 1048576)})
(h, kept) = hot_of(err)
check('the ranking cut to 2 pages by LLAMA_TABLE_HOT_MIB gives the same words', code == 0 and out == base, f'exit {code}')
check('the cut keeps exactly 2 hot pages, and the rest of the window still gives pages back', h is not None and h[2] == 2 and kept == 2
      and (given_back(err) or 0) > 0, f'{h} kept {kept} given back {given_back(err)}')

code, out, err = run({**TINY, 'LLAMA_TABLE_HOT': ranked, 'LLAMA_TABLE_HOT_TOP': '10'})
(h, kept) = hot_of(err)
check('LLAMA_TABLE_HOT_TOP=10 of the ranking gives the same words and takes 10% of the rows', code == 0 and out == base
      and h is not None and h[0] == min(len(used), -(-N // 10)), f'{h}')

code, out, err = run({**TINY, 'LLAMA_TABLE_HOT_COUNTS': cnt, 'LLAMA_TABLE_HOT_MIB': str(4 * 4096 / 1048576)})
check('LLAMA_TABLE_HOT_COUNTS (busiest pages by summed reads) gives the same words', code == 0 and out == base, f'exit {code}')
m = re.search(r'the (\d+) busiest pages .* hold ([\d.]+)% of the counted reads', err)
check('LLAMA_TABLE_HOT_COUNTS keeps exactly 4 pages and says what share of reads they hold', m is not None and int(m.group(1)) == 4
      and hot_of(err)[1] == 4, f'{m.groups() if m else None} kept {hot_of(err)[1]}')
code, out, err = run({**TINY, 'LLAMA_TABLE_HOT_COUNTS': write('short.u32', b'\0' * 8)})
check('a counts file of the wrong size stops the load', code != 0 and 'one uint32 per row' in err)
for name, env in (('one reader thread', {'LLAMA_TABLE_DIRECT_THREADS': '1'}), ('16 reader threads', {'LLAMA_TABLE_DIRECT_THREADS': '16'}),
                  ('the old faulting pages (LLAMA_TABLE_DIRECT_GUARD=1)', {'LLAMA_TABLE_DIRECT_GUARD': '1'})):
    code, out, err = run({**TINY, **env, 'LLAMA_TABLE_HOT': ranked, 'LLAMA_TABLE_HOT_MIB': str(2 * 4096 / 1048576)}, ('-b', '64', '-ub', '64'))
    check(f'{name}, tiny window, small steps: the same words', code == 0 and out == base, f'exit {code}')

tiles = write('tiles.txt', b'0 2 4 6')
code, out, err = run({**TINY, 'LLAMA_TABLE_HOT': tiles, 'LLAMA_TABLE_HOT_TILE': '16'})
(h, kept) = hot_of(err)
check('4 hot tiles of 16 rows give the same words', code == 0 and out == base and h is not None and h[0] == 64, f'{h}')

code, out, err = run({'LLAMA_TABLE_HOT': ranked}, ('--lazy-mode', 'off'))
check('--lazy-mode off: NOT USED, same words', code == 0 and out == base and 'LLAMA_TABLE_HOT NOT USED' in err)
code, out, err = run(TINY, ('--table-hot', ranked))
check('--table-hot FILE works like the key', code == 0 and out == base and hot_of(err)[0] is not None)
code, out, err = run({'LLAMA_TABLE_HOT': os.path.join(WORK, 'no-such.u32')})
check('a hot list that can\'t be read stops the load', code != 0)
help_out = subprocess.run([os.path.join(BIN, 'llama-completion'), '--help'], capture_output=True, text=True).stdout
check('--help names the keys', all(k in help_out for k in ('LLAMA_TABLE_HOT_MIB', 'LLAMA_TABLE_HOT_TOP', 'LLAMA_TABLE_HOT_TILE', 'LLAMA_TABLE_HOT_COUNTS', 'LLAMA_TABLE_DIRECT_THREADS')))
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
