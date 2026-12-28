#!/usr/bin/env python3
# Lamplight 0624 test: GGML_FLOAT_MUL_F32=1 keeps products of float weights (F32, F16, BF16) in 32 bits, experts too.
#   python3 lamplight/tests/float-mul-f32.py [device, default Vulkan0]
# LT_BIN = the build's bin folder. FLOAT_MUL_STEP = float-mul-f32-step built by hand (Windows); otherwise it is built here with
# g++. Software Vulkan (llvmpipe) needs GGML_VK_VISIBLE_DEVICES=0. Without the key the errors are only printed.
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
DEV = sys.argv[1] if len(sys.argv) > 1 else 'Vulkan0'
STEP = os.environ.get('FLOAT_MUL_STEP')
if not STEP:
    BIN = os.environ.get('LT_BIN') or sys.exit('set LT_BIN to the build\'s bin folder')
    STEP = os.path.join(tempfile.mkdtemp(prefix='floatmul-'), 'float-mul-f32-step')
    subprocess.run(['g++', '-O2', '-std=c++17', '-I' + os.path.join(HERE, '..', '..', 'llama.cpp', 'ggml', 'include'),
                    os.path.join(HERE, 'float-mul-f32-step.cpp'), '-o', STEP, '-L' + BIN, '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN], check=True)
code = 0
for key, bar in (('0', '0'), ('1', '1e-6')):
    print(f'-- GGML_FLOAT_MUL_F32={key} on {DEV}', flush=True)
    r = subprocess.run([STEP, DEV, bar], env=dict(os.environ, GGML_FLOAT_MUL_F32=key), stdout=subprocess.PIPE, text=True)
    print(r.stdout, end='', flush=True)
    if r.returncode: code = 1
print('ALL PASS' if not code else 'FAIL'); sys.exit(code)
