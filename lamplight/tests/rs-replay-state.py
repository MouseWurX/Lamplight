#!/usr/bin/env python3
# Lamplight 0558 rs-replay-state test: a chat state saved with LLAMA_RS_REPLAY=1 carries only the pending rows in use.
#   python3 lamplight/tests/rs-replay-state.py <llama.cpp checkout with the patches, built with LLAMA_BUILD_TESTS=ON> [work folder]
# Builds rs-replay-state.cpp and runs it on tiny random Qwen 4 and Qwen 3.5 MoE brains: whole states and checkpoints, with 0 to
# 16 pending rows, loaded into another chat full of other text, must go on with the same numbers to the last bit.
import os, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: rs-replay-state.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='rs-state-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin'); exe = os.path.join(WORK, 'rs-replay-state')
subprocess.run(['c++', '-std=c++17', '-O1', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rs-replay-state.cpp'),
                '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN, '-o', exe], check=True)
fails = 0
for arch in ('qwen4exp', 'qwen35moe'):
    brain = os.path.join(WORK, f'{arch}-moe.gguf')
    if not os.path.exists(brain):
        subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', arch, '-s', '4', '-o', WORK], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r = subprocess.run([exe, brain], capture_output=True, text=True, env={**os.environ, 'LLAMA_RS_REPLAY': '1'}, timeout=300)
    print(f'{"PASS" if r.returncode == 0 else "FAIL"} {arch}: ' + ' / '.join(l for l in r.stdout.splitlines() if l.strip('. ')), flush=True)
    fails += r.returncode != 0
print('all passed' if fails == 0 else f'{fails} failed'); sys.exit(1 if fails else 0)
