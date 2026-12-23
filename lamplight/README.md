# The lamplight/ folder

Everything here is Lamplight's own. llama.cpp's files, with our patches in them, sit next door in `../llama.cpp/` (0452),
laid out as upstream lays them out, so a move to a newer llama.cpp stays a clean replay of our commits. The project's front page is the [top-level README](../README.md).

| Path | What it holds |
|---|---|
| `AGENTS.md` | Start here: where everything is and the rules (routing only). Each working folder has a `CONTEXT.md` contract. |
| `BASE` | The llama.cpp tag and commit Lamplight sits on (b12359). Read by the tools and CI. |
| `VERSION` | Lamplight's release number N (release names are `lamplight-<N>b<llama.cpp build>`). |
| `CAPABILITIES.md` | Every patch's capability in one list: keys, default, GUPPI, tested, release (0320, generated). |
| `PATCHES.md` | What each patch is for, its keys, and where its ideas come from. |
| `ENGINE-MAP.md` | Where each patch hooks into llama.cpp, and the rebase checklist. |
| `llama-cpp-map.md` | Map of llama.cpp itself, and which parts our patches touch. |
| `TESTED.md` | Tested hardware, brains and speeds. |
| `TRAINABLE-ARCH-MAP.md`, `trainable-arch/` | GGUF to Hugging Face map per architecture (0294). |
| `brand/` | The pictures the front README shows: our logo with its name, and the four projects' tiles (0451). |
| `tests/` | Engine checks: one script or C++ test per patch, named after it. |
| `bench/` | Rented-card bench kits. `standin/` is the default test path (0291). |
| `brand/` | The logo and other pictures (0451, 0452). The web UI keeps its build copies in `llama.cpp/tools/ui/src/lib/assets/brand/`. |
| `handoffs/` | Handoff notes for work still in progress. |
| `_archive/` | Finished or dead files, read by nothing; one line each in its README. |
| `tools/` | Hand-run tools: `try-newer.sh` (replay onto a newer llama.cpp), `export-patches.sh` (commits as `.patch` files), `vk-tune.py` (Vulkan tuning tables), `capabilities.py` (writes `CAPABILITIES.md`). |
| `ci/` | Scripts and settings the workflows in `.github/workflows/` use: build, publish, the weekly newer-llama.cpp and engine-watch checks (`watch.json`), and `lamplight-vulkan.json`, which ships next to our Vulkan backend. |
