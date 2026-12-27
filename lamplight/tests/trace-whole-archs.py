#!/usr/bin/env python3
# Lamplight 0551 test: every architecture's graph with each kind of kept trace (trace-whole-step.cpp) gives the same bytes as
# without one, on the tiny random brains of test-llama-archs.
#   python3 lamplight/tests/trace-whole-archs.py <build>/bin <work folder> [ngl, 0 = processor] [name filter]
# TRACE_STEP = the step program already built (Windows).
import glob, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
BIN, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
NGL, ONLY = sys.argv[3] if len(sys.argv) > 3 else '0', sys.argv[4] if len(sys.argv) > 4 else ''
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, '..', '..', 'llama.cpp')
os.makedirs(WORK, exist_ok=True)
exe = os.environ.get('TRACE_STEP') or os.path.join(WORK, 'trace-whole-step')
if 'TRACE_STEP' not in os.environ: subprocess.run(['c++', '-O1', '-std=c++17', '-I', f'{SRC}/include', '-I', f'{SRC}/ggml/include', os.path.join(HERE, 'trace-whole-step.cpp'),
                    '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN, '-o', exe], check=True)
if not glob.glob(WORK + '/*.gguf'):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-o', WORK + os.sep], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def one(f):
    try: r = subprocess.run([exe, f, NGL], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired: return f, -99, 'timeout', ''
    return f, r.returncode, r.stdout.strip(), r.stderr.strip()[-300:]
files = [f for f in sorted(glob.glob(WORK + '/*.gguf')) if ONLY in os.path.basename(f)]
n_ok = n_skip = n_bad = 0
with ThreadPoolExecutor(3) as pool:
    for f, code, out, err in pool.map(one, files):
        kind = 'PASS' if code == 0 else 'SKIP' if code == 4 else 'FAIL'
        n_ok += kind == 'PASS'; n_skip += kind == 'SKIP'; n_bad += kind == 'FAIL'
        print(kind, os.path.basename(f), out, '' if kind != 'FAIL' else f'(exit {code}) {err}', flush=True)
print(f'{n_ok} passed, {n_skip} skipped, {n_bad} failed'); sys.exit(n_bad != 0 or n_ok == 0)
