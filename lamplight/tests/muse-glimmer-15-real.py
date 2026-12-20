#!/usr/bin/env python3
# Lamplight 0352/0353 on a card: the real Muse Glimmer 1.5 (30B dense) with its 1.5 picture reader, through llama-server
# with GUPPI on (its default) and no hand-set dials. Run by the stand-in rows lt-glimmer-cuda / lt-glimmer-vk.
# Usage: muse-glimmer-15-real.py <bin dir> <model.gguf> <mmproj.gguf> <picture> <video> <work> [server args...]
# Records (stdout and <work>/result.json): GUPPI's plan (chat size, picture reader room, notes), writing speed on a plain
# text prompt, then a picture question and a 10 s video question with their answers, prompt sizes and speeds, and the
# card's memory after each. Checks:
#   the server loads with GUPPI and the reader ("loaded multimodal model" in the log); the plan counts the reader
#   (mmproj_mib > 0, 0353) or sends it to RAM (mmproj_ram, 0361); text, picture and video each answer (some words back, no error); the video prompt is laid out
#   as Glimmer's (<|vid_start|> ... <|vid_end|> reach the prompt, so more prompt rows than the text question alone).
# Answers are printed in full for a person to judge; this script does not grade what they say.
import base64, json, os, subprocess, sys, time, urllib.error, urllib.request
BIN, MODEL, MMPROJ, PIC, VID, WORK = sys.argv[1:7]
EXTRA = sys.argv[7:]
os.makedirs(WORK, exist_ok=True)
PORT = int(os.environ.get('LT_PORT', '8095'))
fails = 0
res = {'checks': []}
def check(name, ok, info=''):
    global fails
    line = ('PASS ' if ok else 'FAIL ') + name + ('' if ok else f'  [{str(info)[:400]}]')
    print(line, flush=True); res['checks'].append(line); fails += 0 if ok else 1
def post(path, body, timeout=1800):
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        return {'error': e.read().decode(errors='replace')[:2000]}
def card_mib():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        u, t = [int(x) for x in out.split(',')]
        return {'used_mib': u, 'total_mib': t}
    except Exception as e:
        return {'error': str(e)}
def data_url(path, mime):
    return f'data:{mime};base64,' + base64.b64encode(open(path, 'rb').read()).decode()

log = os.path.join(WORK, 'server.log')
args = [os.path.join(BIN, 'llama-server'), '-m', MODEL, '--mmproj', MMPROJ, '--host', '127.0.0.1', '--port', str(PORT),
        '--no-webui', '-lv', '3', *EXTRA]
print('server:', ' '.join(args), flush=True)
t0 = time.time()
srv = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ})
up = False
try:
    for _ in range(1200):
        if srv.poll() is not None:
            break
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).read(); up = True; break
        except Exception:
            time.sleep(1)
    res['load_s'] = round(time.time() - t0, 1)
    lt = open(log, errors='replace').read()
    check('server loads the brain and the 1.5 picture reader', up and 'loaded multimodal model' in lt, lt[-1500:])
    if not up:
        raise SystemExit
    plan = (post('/context', {'guppi': True}) or {}).get('plan') or {}
    res['plan'] = {k: plan.get(k) for k in ('n_ctx', 'native_ctx', 'cache_type', 'chat_memory', 'chat_mib', 'n_ubatch',
                                            'experts_in_ram', 'card_room_mib', 'margin_mib', 'mmproj_mib', 'mmproj_ram', 'plan_need_mib', 'notes')}
    print('plan:', json.dumps(res['plan'], indent=1), flush=True)
    check('GUPPI planned and counted the picture reader (0353) or sent it to RAM (0361)', (plan.get('mmproj_mib') or 0) > 0 or plan.get('mmproj_ram') is True, res['plan'])
    res['card_after_load'] = card_mib()

    kw = {'chat_template_kwargs': {'reasoning_effort': os.environ.get('LT_EFFORT', 'low')}}
    def ask(tag, content, n):
        body = {'messages': [{'role': 'user', 'content': content}], 'max_tokens': n, 'temperature': 0, **kw}
        t = time.time(); r = post('/v1/chat/completions', body); wall = time.time() - t
        msg = ((r.get('choices') or [{}])[0].get('message') or {}) if 'error' not in r else {}
        tm = r.get('timings') or {}
        out = {'wall_s': round(wall, 1), 'error': r.get('error'), 'content': msg.get('content'),
               'reasoning': msg.get('reasoning_content'), 'usage': r.get('usage'),
               'prompt_n': tm.get('prompt_n'), 'prompt_per_s': tm.get('prompt_per_second'),
               'gen_n': tm.get('predicted_n'), 'gen_per_s': tm.get('predicted_per_second'), 'card': card_mib()}
        res[tag] = out
        print(f'--- {tag}: prompt {out["prompt_n"]} rows at {out["prompt_per_s"]} tok/s, wrote {out["gen_n"]} at '
              f'{out["gen_per_s"]} tok/s, {out["wall_s"]} s, card {out["card"]}', flush=True)
        print('reasoning:', (out['reasoning'] or '')[:1500], flush=True)
        print('answer:', out['content'], flush=True)
        return out
    txt = ask('text', 'Explain in about 200 words how a lighthouse lens makes its beam visible so far out at sea.', 400)
    check('text answers', not txt['error'] and bool((txt['content'] or '') + (txt['reasoning'] or '')), txt['error'])
    pic = ask('picture', [{'type': 'image_url', 'image_url': {'url': data_url(PIC, 'image/jpeg')}},
                          {'type': 'text', 'text': 'Describe this picture in two or three sentences.'}], 400)
    check('picture answers', not pic['error'] and bool((pic['content'] or '') + (pic['reasoning'] or '')), pic['error'])
    vid = ask('video', [{'type': 'video_url', 'video_url': {'url': data_url(VID, 'video/mp4')}},
                        {'type': 'text', 'text': 'What happens in this video? Two or three sentences.'}], 400)
    check('video answers', not vid['error'] and bool((vid['content'] or '') + (vid['reasoning'] or '')), vid['error'])
    check('the video reaches the prompt as frames (more rows than the text question)',
          (vid.get('prompt_n') or 0) > (txt.get('prompt_n') or 0) + 64, (vid.get('prompt_n'), txt.get('prompt_n')))
    lt = open(log, errors='replace').read()
    bad = [w for w in ('out of memory', 'CUDA error', 'ErrorOutOfDeviceMemory', 'GGML_ASSERT', 'failed to allocate') if w in lt]
    check('no memory or assert errors in the server log', not bad, bad)
finally:
    if srv.poll() is None:
        srv.terminate()
        try: srv.wait(timeout=30)
        except subprocess.TimeoutExpired: srv.kill(); srv.wait()
    json.dump(res, open(os.path.join(WORK, 'result.json'), 'w'), indent=1)
print('ALL PASS' if fails == 0 else f'{fails} FAILED', flush=True)
sys.exit(1 if fails else 0)
