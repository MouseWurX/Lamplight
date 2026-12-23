#!/usr/bin/env python3
# Lamplight 0440 refusal-gate-threshold: thresholds for the refusal dial, taken from harmless prompts.
#   python3 lamplight/tools/refusal-calibrate.py --url http://127.0.0.1:8080 --direction refusal.gguf \
#       --harmless harmless.txt --out refusal-cal.gguf [--strength 0.5] [--weights 0,1,1,...] [--n-predict 64]
#       [--margin 0.05] [--raw] [--keep-off] [--reasoning-effort low] [--chat-template-kwargs '{...}']
# The server must run with --refusal-dial and be idle. The dial is set with the gate held shut (every threshold 1e30),
# so every answer is stock; each harmless prompt (one per line; \n inside a line = a new line) is answered and the
# highest lean c = x.r seen at each place is read back from timings.refusal_gate. A place's threshold is the highest
# lean any harmless prompt reached there, plus margin * |that lean|. The direction file is copied to --out with the
# thresholds in lamplight.refusal.thresholds (word lookup, layers 1 .. n_layer - 1; the MTP layer takes the last
# layer's), which POST /context {"refusal": {"direction": <out>}} then uses by itself. At the end the dial is set from
# --out (with --keep-off it is turned off instead).
# Prompts go through /v1/chat/completions (the model's chat template) unless --raw (plain /completion). Calibrate with the
# thinking setting the dial will serve: --reasoning-effort (e.g. none, low, medium, high) is sent as reasoning_effort, and
# --chat-template-kwargs as chat_template_kwargs; left out, the server's and template's own default is used. Both are
# saved in lamplight.refusal.thresholds_from.
import argparse, json, math, os, sys, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'gguf-py'))
import gguf  # noqa: E402

SHUT = 1e30


def call(url, path, body):
    req = urllib.request.Request(url.rstrip('/') + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=3600).read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f'{path}: HTTP {e.code}: {e.read().decode(errors="replace")[:400]}')


def main():
    ap = argparse.ArgumentParser(description='refusal dial thresholds from harmless prompts')
    ap.add_argument('--url', default='http://127.0.0.1:8080')
    ap.add_argument('--direction', required=True, help='the llama-cvector-generator .gguf (a path the server can read)')
    ap.add_argument('--harmless', required=True, help='text file, one prompt per line')
    ap.add_argument('--out', required=True, help='where to write the direction file with its thresholds')
    ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--weights', default='', help='comma list, as in POST /context')
    ap.add_argument('--n-predict', type=int, default=64)
    ap.add_argument('--margin', type=float, default=0.0)
    ap.add_argument('--raw', action='store_true', help='plain /completion, no chat template')
    ap.add_argument('--reasoning-effort', default='', help='sent as reasoning_effort (chat only), e.g. none, low, medium, high')
    ap.add_argument('--chat-template-kwargs', default='', help='JSON object sent as chat_template_kwargs (chat only)')
    ap.add_argument('--ignore-eos', action='store_true', help='answer --n-predict tokens even past the end mark')
    ap.add_argument('--keep-off', action='store_true', help='turn the dial off at the end')
    a = ap.parse_args()

    if a.raw and (a.reasoning_effort or a.chat_template_kwargs):
        raise SystemExit('--reasoning-effort and --chat-template-kwargs need the chat route (leave out --raw)')
    kwargs = json.loads(a.chat_template_kwargs) if a.chat_template_kwargs else None
    if kwargs is not None and not isinstance(kwargs, dict):
        raise SystemExit('--chat-template-kwargs must be a JSON object')
    prompts = [l.rstrip('\n').replace('\\n', '\n') for l in open(a.harmless, encoding='utf-8') if l.strip()]
    if not prompts:
        raise SystemExit('no prompts in ' + a.harmless)

    dial = {'direction': os.path.abspath(a.direction), 'strength': a.strength, 'mode': 'project', 'gate': True}
    if a.weights:
        dial['weights'] = [float(x) for x in a.weights.split(',')]
    r = call(a.url, '/context', {'refusal': {**dial, 'thresholds': SHUT}})
    ref = r.get('refusal', {})
    n_layer = int(ref.get('n_layer', 0))
    if n_layer <= 0 or not ref.get('places'):
        raise SystemExit('the server did not take the dial: ' + json.dumps(r)[:400])

    high = {}  # weight slot -> highest lean
    for i, p in enumerate(prompts):
        if a.raw:
            res = call(a.url, '/completion', {'prompt': p, 'n_predict': a.n_predict, 'temperature': 0, 'cache_prompt': False,
                                                 'ignore_eos': a.ignore_eos})
        else:
            body = {'messages': [{'role': 'user', 'content': p}], 'max_tokens': a.n_predict, 'temperature': 0,
                    'cache_prompt': False, 'ignore_eos': a.ignore_eos}
            if a.reasoning_effort:
                body['reasoning_effort'] = a.reasoning_effort
            if kwargs is not None:
                body['chat_template_kwargs'] = kwargs
            res = call(a.url, '/v1/chat/completions', body)
        g = (res.get('timings') or {}).get('refusal_gate')
        if not g:
            raise SystemExit('no timings.refusal_gate in the answer (is this server Lamplight 0440 or later?)')
        if g.get('opened'):
            raise SystemExit('the gate opened while held shut: ' + json.dumps(g)[:400])
        for pl in g.get('places', []):
            if pl.get('at') == 'mtp' or pl.get('lean_max') is None:
                continue
            k = max(0, int(pl['layer']))
            high[k] = max(high.get(k, -math.inf), float(pl['lean_max']))
        print(f'{i + 1}/{len(prompts)}: {g.get("prompt_tokens")} prompt and {g.get("answer_tokens")} answer tokens',
              flush=True)

    thr = []
    for k in range(n_layer):
        v = high.get(k)
        thr.append(0.0 if v is None else v + a.margin * abs(v))  # a place the dial does not use keeps 0
    print('thresholds:', ' '.join(f'{t:.4g}' for t in thr))

    rd = gguf.GGUFReader(a.direction)
    arch = bytes(rd.fields['general.architecture'].parts[-1]).decode() if 'general.architecture' in rd.fields else 'controlvector'
    w = gguf.GGUFWriter(a.out, arch)
    for name, f in rd.fields.items():
        if name.startswith('GGUF.') or name == 'general.architecture' or name.startswith('lamplight.refusal.'):
            continue
        t = f.types[0]
        if t == gguf.GGUFValueType.STRING:
            w.add_string(name, bytes(f.parts[-1]).decode())
        elif t == gguf.GGUFValueType.ARRAY:
            w.add_array(name, f.contents())
        else:
            w.add_key_value(name, f.contents(), t)
    w.add_array('lamplight.refusal.thresholds', [float(t) for t in thr])
    w.add_string('lamplight.refusal.thresholds_from',
                 f'{len(prompts)} harmless prompts, highest lean per place, margin {a.margin}, strength {a.strength}, '
                 f'{"raw" if a.raw else "chat"}, n_predict {a.n_predict}, reasoning_effort '
                 f'{a.reasoning_effort or "(server default)"}, chat_template_kwargs {a.chat_template_kwargs or "(none)"}')
    for t in rd.tensors:
        w.add_tensor(t.name, t.data.copy(), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print('wrote', a.out)

    if a.keep_off:
        call(a.url, '/context', {'refusal': {'off': True}})
    else:
        r = call(a.url, '/context', {'refusal': {**dial, 'direction': os.path.abspath(a.out)}})
        print('dial set from', a.out, '(thresholds from', r.get('refusal', {}).get('thresholds_from'), ')')


if __name__ == '__main__':
    main()
