# Grow-load: answering while the brain still downloads (patch 0299)

Status: first version, off unless `LLAMA_LOAD_GROW=1` (or GUPPI on). Passes the stand-in card test. Speed on a real
card and a real link is unproven in our lab, as we have yet to test.

## The idea

Today a brain is downloaded whole, then loaded whole, then it answers. Loading often takes longer than the download.
A mixture-of-experts brain doesn't need most of itself for its first answer: every word uses the shared core
(attention, norms, router, shared experts, word tables, output) and only a few experts per layer.

So:

1. The downloader fetches the core first, then the experts (busiest first when it has a ranking).
2. The engine opens the file while it is still arriving. Each core weight goes to the card as soon as its bytes are in,
   so the load runs alongside the download instead of after it.
3. Once the core is on the card the server is ready. The experts stay in the file's mapping; the MoE cache copies each
   one to the card the first time a word needs it. If it hasn't arrived yet, the engine asks the downloader for it,
   which fetches it ahead of everything else on connections kept free for such asks.

## Why the words can't change

Every read of the file waits until its bytes are there. Nothing is ever computed from a hole. The same bytes reach the
same places as a load of the finished file. Where something other than the cache could read an expert weight (the
processor working out missed experts, long reads copying whole weights, look-ahead threads, the drive tier), the engine
waits for every expert before it answers and says why in the log, so the early answer is only offered where it is safe.

The cache path itself (experts in RAM, MoE cache at share 0 holding every expert) gives the same numbers as all experts
on the card: checked on the stand-in card (test 0 of `grow-load.py`). On a real card: unproven in our lab, as we have
yet to test.

## The two side files

Next to `<brain>.gguf` (see `src/llama-grow.h`):

- `<brain>.gguf.lamplight-have`, written by the downloader:
  `lamplight-have 1 <file size>`, then `header <bytes>`, then one `<offset> <length>` line per finished range,
  then `done` (or `error <text>`).
- `<brain>.gguf.lamplight-want`, written by the engine: one `<offset> <length>` line per range it is waiting for.

Any downloader that keeps these two files works. Ours is `llama-grow-get`.

## Using it (e.g. a serverless pod)

```
llama-grow-get https://huggingface.co/<org>/<repo>/resolve/main/<file>.gguf /models/brain.gguf --ranking hot.txt &
LLAMA_LOAD_GROW=1 llama-server -m /models/brain.gguf -ngl 99 -ot exps=CPU \
    --moe-cache-mib <room for all experts> --moe-cache-cpu-share 0 ...
```

- `--ranking` (optional) is a `bob-moe-ranking` file, such as the saved hot set (`LLAMA_MOE_CACHE_SAVE`, patch 0050).
- `HF_TOKEN` is sent only to huggingface.co, never to the server it redirects to.
- A second start of `llama-grow-get` on the same file fetches only what is missing. On a kept volume the file is whole
  after the first run and loads the normal way (the have file says `done`).
- With GUPPI on (`LLAMA_GUPPI=1`, PR #55) the engine turns grow-load on by itself. GUPPI choosing the cache's share
  (0) and size while a brain grows is the next step once PR #55 is merged.

## What isn't done yet

- **Filling the card in the background.** Today an expert goes to the card at its first use. Copying downloaded
  experts into free cache slots between words would make the first answers faster; it needs care with the cache's
  bookkeeping, which runs on the compute thread.
- **Inside llama-server's own `-hf` download.** Today the downloader is its own program, run next to the server.
- **GUPPI's dials** (above).
- **Measured on a real card and link, and on Windows.** The Windows paths (sparse file, shared writes while mapped)
  build but have not run.
- Dense brains (no experts) gain only the overlap of download and load; they answer once the whole file is in.

## Expected gain

For a brain of size S with core C, link speed D and load speed R, the plain way answers after about S/D + S/R. With
grow-load the server is ready after about C/D (the core loads as it arrives), and the first answer also needs its own
experts. On Qwen 4 35B-A3B or Flash-Next the core is a small part of the file, so the first answer should come in a
small fraction of the plain time. That is an estimate, unproven in our lab, as we have yet to test.

## Code map

ENGINE-MAP.md, section 0299-grow-load. Files: `src/llama-grow.{h,cpp}`, `src/llama-model-loader.cpp`
(`llama_model_loader` constructor, `init_mappings`, `load_all_data`), `src/llama-moe-cache.cpp` (`grow_served`, every
`llama_grow_wait_ptr`), `src/llama-context.cpp` (end of the constructor), `tools/grow-get/grow-get.cpp`, test
`lamplight/tests/grow-load.py`.
