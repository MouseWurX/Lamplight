#!/usr/bin/env python3
# Lamplight 0583 test: a long text tokenized on several threads gives the tokens of one thread, for every pre-tokenizer that the
# patch takes. Uses the vocabularies in llama.cpp/models; tekken and gpt-4o are Llama 3's vocabulary with their splitting rules.
#   python3 lamplight/tests/tokenize-threads.py <build>/bin [work folder]
import os, random, subprocess, sys, tempfile
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: tokenize-threads.py <build>/bin [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='tokenize-threads-')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'llama.cpp')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
from gguf import GGUFReader, GGUFWriter, GGUFValueType

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

exe = os.path.join(WORK, 'tokenize-threads-step')
subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                os.path.join(HERE, 'tokenize-threads-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base',
                '-Wl,-rpath,' + BIN, '-o', exe], check=True)

def with_pre(src, pre):
    out = os.path.join(WORK, f'vocab-{pre}.gguf')
    r = GGUFReader(src)
    w = GGUFWriter(out, r.get_field('general.architecture').contents())
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture':
            continue
        value = pre if f.name == 'tokenizer.ggml.pre' else f.contents()
        w.add_key_value(f.name, value, f.types[0], f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return out

models = os.path.join(SRC, 'models')
llama3 = os.path.join(models, 'ggml-vocab-llama-bpe.gguf')
vocabs = {'qwen2': os.path.join(models, 'ggml-vocab-qwen2.gguf'), 'qwen35': os.path.join(models, 'ggml-vocab-qwen35.gguf'),
          'llama3': llama3, 'tekken': with_pre(llama3, 'tekken'), 'gpt-4o': with_pre(llama3, 'gpt-4o')}

rng = random.Random(5)
WORDS = ['the', 'Hello', 'naïve', '日本語', 'foo_bar', 'x=1;', '"quoted"', '//comment', '123456', "don't", "'s", '<|im_start|>user',
         '<|im_end|>', '<|eot_id|>', '  indent', '\ttab', 'e\u0301', '\u0301', '\u00a0nb', '…', '🙂', 'C++', '/path/a', '!!!', '...\n/', '\n/\n/']
ENDS = ['\n', '\n', '\n\n', '\r\n', '\n  \n', '\n\u3000', ' \n', '\t\n', '\n\n\n ']
def mixed(lines):
    return ''.join(' '.join(rng.choice(WORDS) for _ in range(rng.randint(0, 12))) + rng.choice(ENDS) for _ in range(lines))
def source():  # real code, about 1 MB
    with open(os.path.join(SRC, 'src', 'llama-context.cpp'), encoding='utf-8') as f:
        return (f.read()*8)[:1_000_000]
texts = {'mixed text': mixed(30000), 'source code': source(), 'no line breaks': 'word, and 12 more ' * 8000,
         'short text': mixed(200)}
for name, text in texts.items():
    path = os.path.join(WORK, name.replace(' ', '-') + '.txt')
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    for vocab, gguf in vocabs.items():
        for threads in '38':
            r = subprocess.run([exe, gguf, path, threads], capture_output=True, text=True)
            check(f'{vocab}, {name}, {threads} threads', r.stdout.startswith('same'), r.stdout.strip() or r.stderr[-200:])
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
