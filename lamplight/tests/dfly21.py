#!/usr/bin/env python3
# Lamplight 0492 test: Hy4.1 flash's own guesser, DFly 2.1 (draft-dfly). Tiny or real files.
#   dfly21.py <build>/bin <main.gguf> <guesser.gguf> [work folder] [-- engine flags]
#       llama-server gives the same words with the guesser as without: one chat (also over 2048 words, where the guesser
#       reads the cells the main brain's indexer picked), then three chats at once. Where a word differs, the plain
#       engine is asked for both words' odds there: closer than a tie (0.002 for one chat; 0.01 for
#       three, where the plain engine's own odds move by up to 0.005 with what the other chats hold; DFLY_TIE sets both)
#       is decided by rounding, as a tiny random brain's odds are nearly flat; anything else fails.
#       DFLY_WORDS (48), DFLY_MAX (7 guesses), DFLY_STEPS "1 3" (chats), DFLY_MMPROJ=<mmproj gguf> adds a picture.
#       GUPPI on a software Vulkan card needs LLAMA_GUPPI_VK_WARM=0 (its warm-up reads one whole step).
#   dfly21.py recompute <main HF folder> <guesser HF folder> <dump>
#       a second, separate PyTorch version of vLLM's recipe over a dump the engine wrote (LLAMA_DFLY_DUMP=<file>, also
#       written by the first form as <work>/dfly-<chats>.dump): every guess must be the same
#   dfly21.py make <main HF folder> <new folder> [replies.json]
#       tiny random guesser weights for a tiny main brain (hidden 256, 4 heads, 6 layers); with replies.json (token lists,
#       the first form writes <work>/replies.json) its correction head learns most of their word pairs, so that some
#       guesses are kept and some are not
#   Convert either with convert_hf_to_gguf.py --dfly. The last two need torch and safetensors.
import json, os, signal, socket, subprocess, sys, tempfile, threading, time, urllib.request

def make(src, dst, replies=None):
    import shutil, torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    os.makedirs(dst, exist_ok=True)
    c=json.load(open(src+'/config.json'))
    c.update(dfly_num_hidden_layers=3,dfly_target_kv_layers=[0,1,5],dfly_target_index_layer=[0,1,5],dfly_intermediate_size=512,dfly_logit_correction_rank=16,
     dfly_logit_correction_intermediate_size=128)
    json.dump(c,open(dst+'/config.json','w'),indent=1)
    for f in('tokenizer.json','tokenizer_config.json','generation_config.json','chat_template.jinja'): shutil.copy(src+'/'+f,dst)
    torch.manual_seed(7); d,H,ql,kl,r=256,4,64,32,64; V=c['text_config']['vocab_size']
    def lin(o,i,g=1.0): return (torch.randn(o,i)*g/i**.5).bfloat16()
    def nrm(n): return (1+.2*torch.randn(n)).bfloat16()
    w={}
    P='model.dfly_layers.'
    for i in range(3):
        q=P+f'{i}.'
        w[q+'input_layernorm.weight']=nrm(d); w[q+'post_attention_layernorm.weight']=nrm(d)
        w[q+'mlp.gate_proj.weight']=lin(512,d); w[q+'mlp.up_proj.weight']=lin(512,d); w[q+'mlp.down_proj.weight']=lin(d,512)
        a=q+'self_attn.'
        w[a+'q_a_proj.weight']=lin(ql,d);w[a+'q_a_layernorm.weight']=nrm(ql);w[a+'q_b_proj.weight']=lin(H*256,ql,2)
        w[a+'kv_a_proj_with_mqa.weight']=lin(kl+r,d);w[a+'kv_a_layernorm.weight']=nrm(kl);w[a+'kv_b_proj.weight']=lin(H*(192+256),kl,2)
        w[a+'learnable_sink_param']=torch.randn(H).bfloat16();w[a+'linear_gate.weight']=lin(H*256,d,2)
        w[a+'o_proj.weight']=lin(d,H*256);w[a+'post_proj_norm.weight']=nrm(d)
    w[P+'final_norm.weight']=nrm(d)
    for n in('enorm','hnorm'): w[P+f'mtp_fusion.{n}.weight']=nrm(d)
    w[P+'mtp_fusion.eh_proj.weight']=lin(d,2*d)
    for n in('gate','gate1','gate2'): w[P+f'mtp_fusion.{n}']=torch.randn(d).bfloat16()
    L=P+'logit_correction.'
    for n in('hidden_norm','embed_norm'): w[L+n+'.weight']=nrm(d)
    w[L+'gate_proj.weight']=lin(128,2*d,2);w[L+'up_proj.weight']=lin(128,2*d,2);w[L+'down_proj.weight']=lin(16,128,2);w[L+'out_proj.weight']=lin(V,16)
    w[L+'slot_scale']=(1+.3*torch.randn(7)).bfloat16()
    w[P+'confidence_head.proj.weight']=lin(1,d+16,2);w[P+'confidence_head.proj.bias']=torch.tensor([.3]).bfloat16()
    if replies:
        with safe_open(src+'/model.safetensors','pt') as f:
            E=f.get_tensor([k for k in f.keys() if k.endswith('embed_tokens.weight')][0]).float()
        pairs={}
        for s in json.load(open(replies)):
            for a,b in zip(s,s[1:]): pairs.setdefault(a,b)
        P2=[(a,b) for i,(a,b) in enumerate(pairs.items()) if i%5!=3]
        X=torch.tensor([a for a,_ in P2]); uy,iy=torch.tensor([b for _,b in P2]).unique(return_inverse=True)
        c.update(dfly_logit_correction_rank=64,dfly_logit_correction_intermediate_size=256); json.dump(c,open(dst+'/config.json','w'),indent=1)
        e=E[X]; z=e/torch.sqrt((e*e).mean(-1,keepdim=True)+1e-5)*w[L+'embed_norm.weight'].float()
        g,u,dn,o=(torch.nn.Parameter(torch.randn(*s)/k) for *s,k in ((256,d,8),(256,d,8),(64,256,8),(len(uy),64,4)))
        opt=torch.optim.Adam([g,u,dn,o],3e-3)
        for _ in range(1500):
            loss=torch.nn.functional.cross_entropy(((torch.nn.functional.silu(z@g.T)*(z@u.T))@dn.T)@o.T,iy); opt.zero_grad(); loss.backward(); opt.step()
        O=torch.zeros(V,64); O[uy]=o.detach()*3
        for k,t in (('gate_proj',torch.cat((torch.zeros(256,d),g.detach()),1)),('up_proj',torch.cat((torch.zeros(256,d),u.detach()),1)),('down_proj',dn.detach()),('out_proj',O)): w[L+k+'.weight']=t.bfloat16()
        w[L+'slot_scale']=torch.ones(7).bfloat16(); w[P+'confidence_head.proj.weight']=lin(1,d+64,2)
        print(len(P2),'word pairs learned, loss %.2g'%loss.item())
    save_file({k:v.contiguous() for k,v in w.items()},dst+'/model.safetensors',metadata={'format':'pt'})

def recompute(tdir, ddir, dump):
    import math, numpy as np, torch
    from safetensors import safe_open
    cfg=json.load(open(ddir+'/config.json')); c={**cfg,**cfg.get('text_config',{})}
    W={}
    with safe_open(ddir+'/model.safetensors','pt') as f:
        for k in f.keys(): W[k.removeprefix('model.dfly_layers.')]=f.get_tensor(k).float()
    with safe_open(tdir+'/model.safetensors','pt') as f:
        ks=list(f.keys()); E=f.get_tensor([k for k in ks if k.endswith('embed_tokens.weight')][0]).float(); HD=f.get_tensor([k for k in ks if k.endswith('lm_head.weight')][0]).float()
    H=c['num_attention_heads'];kl=c['kv_lora_rank'];R=c['qk_rope_head_dim'];Nn=c['qk_nope_head_dim'];Vh=c['v_head_dim'];eps=1e-5
    rp=c['rope_parameters'];rp=rp.get('deepseek_sparse_attention') or rp['sparse_attention'];base=rp['rope_theta']
    rms=lambda x,w:x/torch.sqrt((x*x).mean(-1,keepdim=True)+eps)*w
    def rope(x,pos): # interleaved pairs, then the order the cache keeps (NeoX halves)
        th=pos[:,None].double()*base**(-torch.arange(0,R,2).double()/R); cs,sn=th.cos().float(),th.sin().float()
        while cs.dim()<x.dim(): cs,sn=cs.unsqueeze(1),sn.unsqueeze(1)
        a,b=x[...,0::2],x[...,1::2]; return torch.cat((a*cs-b*sn,a*sn+b*cs),-1)
    raw=np.fromfile(dump,dtype=np.int32); o=0
    def I(n):
        nonlocal o; r=raw[o:o+n]; o+=n; return torch.from_numpy(r.copy())
    def F(n):
        nonlocal o; r=raw[o:o+n].view(np.float32); o+=n; return torch.from_numpy(r.copy())
    n=bad=0; md=0; sizes=set(); minmargin=9
    while o<len(raw):
        B,w,L,d,nk=I(5).tolist(); tok=I(w*B).view(B,w);pos=I(w*B).view(B,w);hp=F(d*B).view(B,d)
        kc=[[None]*B for _ in range(L)]
        for l in range(L):
            for b in range(B): m=I(1).item(); kc[l][b]=F(m*nk).view(m,nk); sizes.add((B,m))
        g=torch.zeros(B,w,dtype=torch.int32);cf=torch.zeros(B,w)
        for s in range(w): g[:,s]=I(B); cf[:,s]=F(B)
        for b in range(B):
            x=E[tok[b].long()].clone(); P=pos[b]
            assert (tok[b,1:]==c['dfly_mask_token_id']).all() and (P==P[0]+torch.arange(w)).all()
            fu=torch.cat((rms(x[0],W['mtp_fusion.enorm.weight']),rms(hp[b],W['mtp_fusion.hnorm.weight'])))@W['mtp_fusion.eh_proj.weight'].T
            for s,k in enumerate(('gate','gate1','gate2')):
                if s<w: x[s]+=W['mtp_fusion.'+k]*fu
            for l in range(L):
                w_=lambda k:W[f'{l}.{k}']; a='self_attn.'
                u=rms(x,w_('input_layernorm.weight'))
                q=(rms(u@w_(a+'q_a_proj.weight').T,w_(a+'q_a_layernorm.weight'))@w_(a+'q_b_proj.weight').T).view(w,H,Nn+R)
                qr=rope(q[...,Nn:],P)
                kv=u@w_(a+'kv_a_proj_with_mqa.weight').T
                lat=torch.cat((kc[l][b][:,:kl],rms(kv[:,:kl],w_(a+'kv_a_layernorm.weight')))); kr=torch.cat((kc[l][b][:,kl:],rope(kv[:,kl:],P)))
                KB=(lat@w_(a+'kv_b_proj.weight').T).view(-1,H,Nn+Vh)
                lg=(torch.einsum('qhd,khd->hqk',q[...,:Nn],KB[...,:Nn])+torch.einsum('qhd,kd->hqk',qr,kr))/math.sqrt(Nn+R)
                m=len(kc[l][b]); mask=torch.cat((torch.zeros(w,m),torch.triu(torch.full((w,w),-math.inf),1)),1); lg=lg+mask
                p=torch.softmax(torch.cat((w_(a+'learnable_sink_param')[:,None,None].expand(H,w,1),lg),-1),-1)[...,1:]
                at=torch.einsum('hqk,khd->qhd',p,KB[...,Nn:]).reshape(w,H*Vh)*torch.sigmoid(u@w_(a+'linear_gate.weight').T)
                x=x+rms(at@w_(a+'o_proj.weight').T,w_(a+'post_proj_norm.weight'))
                u=rms(x,w_('post_attention_layernorm.weight'))
                x=x+(torch.nn.functional.silu(u@w_('mlp.gate_proj.weight').T)*(u@w_('mlp.up_proj.weight').T))@w_('mlp.down_proj.weight').T
            hd=rms(x,W['final_norm.weight']); prev=tok[b,0].item(); lc='logit_correction.'
            for s in range(w):
                z=torch.cat((rms(hd[s],W[lc+'hidden_norm.weight']),rms(E[prev],W[lc+'embed_norm.weight'])))
                low=((torch.nn.functional.silu(z@W[lc+'gate_proj.weight'].T)*(z@W[lc+'up_proj.weight'].T))@W[lc+'down_proj.weight'].T)*W[lc+'slot_scale'][s]
                lo=hd[s]@HD.T+low@W[lc+'out_proj.weight'].T; t2=lo.topk(2); t=t2.indices[0].item(); mg=(t2.values[0]-t2.values[1]).item()
                co=torch.sigmoid(torch.cat((hd[s],low))@W['confidence_head.proj.weight'][0]+W['confidence_head.proj.bias'][0]).item()
                n+=1; md=max(md,abs(co-cf[b,s].item()))
                if t!=g[b,s].item():
                    bad+=1; print('differs: chat',b,'slot',s,'ref',t,'ours',g[b,s].item(),'margin %.5f'%mg)
                prev=g[b,s].item()
    print(f'{n} guesses, {bad} differ, confidence off by at most {md:.6f}, (chats, rows) {sorted(sizes)[:4]} .. {sorted(sizes)[-4:]}')
    return bad == 0 and n > 0

if len(sys.argv) > 3 and sys.argv[1] == 'make': make(*sys.argv[2:]); sys.exit(0)
if len(sys.argv) > 4 and sys.argv[1] == 'recompute': sys.exit(0 if recompute(*sys.argv[2:5]) else 1)

args, extra = sys.argv[1:], []
if '--' in args: extra, args = args[args.index('--') + 1:], args[:args.index('--')]
if len(args) < 3: sys.exit('usage: dfly21.py <build>/bin <main.gguf> <guesser.gguf> [work folder] [-- flags]')
BIN, MAIN, DFLY = os.path.abspath(args[0]), args[1], args[2]
WORK = args[3] if len(args) > 3 else tempfile.mkdtemp(prefix='dfly-')
os.makedirs(WORK, exist_ok=True)
NW, NMAX = int(os.environ.get('DFLY_WORDS', 48)), os.environ.get('DFLY_MAX', '7')
if not any(a in extra for a in ('-c', '--ctx-size')): extra += ['-c', '32768']
book = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ENGINE-MAP.md')).read()
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

class Server:
    def __init__(self, tag, np, flags, env={}):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); self.port = s.getsockname()[1]
        self.log = os.path.join(WORK, tag + '.log')
        self.p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', MAIN, '--port', str(self.port), '-np', str(np), *extra, *flags],
                                  stdout=open(self.log, 'w'), stderr=subprocess.STDOUT, env={**os.environ, **env})
        for _ in range(9000):
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=2).status == 200: return
            except OSError: pass
            if self.p.poll() is not None: break
            time.sleep(.2)
        print(open(self.log, errors='replace').read()[-3000:]); self.stop(); sys.exit(f'FAIL the server did not start: {tag}')
    def post(self, path, body):
        r = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        return json.loads(urllib.request.urlopen(r, timeout=3600).read())
    def ask(self, prompts):
        out = [None]*len(prompts)
        def one(i): out[i] = self.post('/completion', dict(prompt=prompts[i], n_predict=NW, temperature=0, top_k=1, ignore_eos=True, return_tokens=True))
        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        [t.start() for t in ts]; [t.join() for t in ts]
        if None in out: print(open(self.log, errors='replace').read()[-3000:]); sys.exit('FAIL a request failed')
        return out
    def stop(self):
        if self.p.poll() is None: self.p.send_signal(signal.SIGINT)
        try: self.p.wait(120)
        except subprocess.TimeoutExpired: self.p.kill()

replies = []
for np in map(int, os.environ.get('DFLY_STEPS', '1 3').split()):
    rounds = [[book[:900]], [book[20000:32000]], [book[100:300]]] if np == 1 else [[book[5000*i:5000*i + 400 + 3000*i] for i in range(np)]]
    dump = os.path.join(WORK, f'dfly-{np}.dump')
    if os.path.exists(dump): os.remove(dump)
    s = Server(f'guided-{np}', np, ['-md', DFLY, '--spec-type', 'draft-dfly', '--spec-draft-n-max', NMAX], {'LLAMA_DFLY_DUMP': dump} if os.environ.get('DFLY_DUMP', '1') != '0' else {})
    guided = [s.ask(r) for r in rounds]; s.stop()
    s = Server(f'plain-{np}', np, [])
    for r, gs in zip(rounds, guided):
        for prompt, a, b in zip(r, s.ask(r), gs):
            replies.append(a['tokens']); x, y, t = a['tokens'], b['tokens'], b['timings']
            why = f"{t.get('draft_n_accepted', 0)} of {t.get('draft_n', 0)} guesses kept"
            at = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), None)
            ok = at is None and len(x) == len(y) == NW
            if at is not None:
                toks = s.post('/tokenize', {'content': prompt, 'add_special': True})['tokens'] + x[:at]
                top  = {q['id']: q['logprob'] for q in s.post('/completion', dict(prompt=toks, n_predict=1, temperature=0, n_probs=20))['completion_probabilities'][0]['top_logprobs']}
                gap  = abs(top[x[at]] - top[y[at]]) if x[at] in top and y[at] in top else 9
                ok   = gap < float(os.environ.get('DFLY_TIE', 0.002 if np == 1 else 0.01))
                why += f', word {at + 1} differs, odds {gap:.5f} apart'
            check(f"{np} chat{'s' * (np > 1)}, {t['prompt_n']} words read: the guesser changes no word", ok and t.get('draft_n', 0) > 0, why)
    s.stop()
if os.environ.get('DFLY_MMPROJ'):
    import base64, struct, zlib   # a 640 x 512 picture of soft colour bands, as in hy4-flash.py
    w, h = 640, 512
    rows = b''.join(b'\0' + bytes(v for x in range(w) for v in ((x*255)//w, (y*255)//h, ((x + y) % 256))) for y in range(h))
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')
    msg = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}},
                                        {'type': 'text', 'text': 'What do you see?'}]}]
    got = []
    for tag, flags in (('guided', ['-md', DFLY, '--spec-type', 'draft-dfly', '--spec-draft-n-max', NMAX]), ('plain', [])):
        s = Server(f'{tag}-picture', 1, ['--mmproj', os.environ['DFLY_MMPROJ'], *flags], {'LLAMA_DFLY_DUMP': os.path.join(WORK, 'dfly-picture.dump')} if flags else {})
        j = s.post('/v1/chat/completions', dict(messages=msg, max_tokens=NW, temperature=0, top_k=1, ignore_eos=True, logprobs=True, top_logprobs=5)); s.stop()
        got.append(([t['id'] for t in j['choices'][0]['logprobs']['content']], j))
    (y, gj), (x, pj) = got; t = gj['timings']
    at  = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)
    top = {q['id']: q['logprob'] for q in pj['choices'][0]['logprobs']['content'][at]['top_logprobs']} if at is not None else {}
    gap = abs(top[x[at]] - top[y[at]]) if at is not None and y[at] in top and x[at] in top else 9
    check('a picture: the guesser changes no word', t.get('draft_n', 0) > 0 and len(x) == len(y) == NW and (at is None or gap < 0.002),
          f"{t.get('draft_n_accepted', 0)} of {t.get('draft_n', 0)} guesses kept" + (f', word {at + 1} differs, odds {gap:.5f} apart' if at is not None else ''))
json.dump(replies, open(os.path.join(WORK, 'replies.json'), 'w'))
print(f'{fails} failed; logs and dumps in {WORK}')
sys.exit(fails > 0)
