#!/usr/bin/env python3
# Lamplight 0477 test: chats that share a batch can always take their guesses back. Tiny made-up brains with a recurrent state
# (test-llama-archs) run rollback-slots-step.cpp: four chats, some in a guess round and some reading, then rollbacks; the odds must be
# those of each chat run alone. Without 0477 the first round already fails ("could not take back"), which stopped the server.
#   python3 lamplight/tests/rollback-slots.py <build>/bin [device: CPU, Vulkan0] [work folder]
import os, subprocess, sys, tempfile
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: rollback-slots.py <build>/bin [device] [work folder]')
DEV = sys.argv[2] if len(sys.argv) > 2 else 'CPU'
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='rbslots-')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
os.makedirs(WORK, exist_ok=True)
base = {k: v for k, v in os.environ.items() if k != 'LLAMA_RS_REPLAY'}
base.setdefault('GGML_VK_VISIBLE_DEVICES', '0')
exe = os.path.join(WORK, 'rollback-slots-step')
subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                os.path.join(HERE, 'rollback-slots-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN, '-o', exe], check=True)
subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', '^(qwen4exp|qwen35moe|lfm2)$', '-o', WORK + os.sep], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
brains = sorted(f for f in os.listdir(WORK) if f.endswith('.gguf'))
fails = not brains
for b in brains:
    for kvu in '1', '0':
        for replay in '0', '1':
            r = subprocess.run([exe, os.path.join(WORK, b), DEV, kvu, '150'], capture_output=True, text=True, env={**base, 'LLAMA_RS_REPLAY': replay})
            fails += r.returncode != 0
            print(('PASS ' if r.returncode == 0 else 'FAIL ') + f'{b[:-5]}, {"one chat memory" if kvu == "1" else "a memory per chat"}, '
                  f'{"replay" if replay == "1" else "snapshots"}: {(r.stdout or r.stderr[-300:]).strip()}', flush=True)
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
