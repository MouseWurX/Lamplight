# Stock race (Lamplight 0391)

Lamplight against stock llama.cpp on the owner's main brain (Qwen 4 35B-A3B GSQ-RCO IQ3_XXS with its MTP head), on one
rented card held to 16 GB, both engines built on the pod from source, CUDA and Vulkan. The same steps as the desktop's
Vulkan speed runs: a 512-token code write, a ~48K-token read, then three 256-token writes in the same chat, greedy.

```
Standin: go
Standin-Where: cloud
Standin-Runs: kit:stockrace
Standin-Card: 5080|5090@4
```

Rows: `Lc`/`Lv` Lamplight with GUPPI's defaults; `Sc`/`Sv` stock with what a user types (`-c 65536 -np 1`, MTP n-max 3,
stock's own fit); `Tc`/`Tv` stock with `-ub 2048 -b 2048`; `Hc`/`Hv` Lamplight with stock's flags and GUPPI off (where a
gap comes from: the engine or the plan). Asked by name only: `N4c`/`N5c`/`N5v`, Lamplight with GUPPI's defaults but
MTP drafts of up to 4 or 5 words (`LLAMA_GUPPI_MTP_RAM_NMAX`; Strata drafts 5 by default on Qwen 4), e.g.
`Standin-Runs: kit:stockrace Lc N4c N5c Lv N5v`. Also by name only: `M1c`/`M2c`/`M3c`/`M1v`/`M3v`, 8 slots at once (`slots.py`:
~6K-token reads, then 128 words each, speeds summed): M1 a KV stream per slot, M2 `-kvu`, M3 `-kvu` with 0411's
`LLAMA_IDX_MULTI_SEQ_MAX=256`; `M4c`/`M4v` 0420's `LLAMA_IDX_SLOT_POOLS=1` (each slot's tokens score only that slot's
pools), `M5c` the same with `-kvu`. Also by name only (0476): `W1v`/`W2v` and `W0v`/`W3v`, Vulkan on the WHOLE card (the hold stops from the first W row), GUPPI's defaults, a read of 90% of the chat GUPPI picks (`READ_FRAC=0.9` in `load.py`), then 3 x 256 writes; W0v/W3v with `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB=0`. Stock is fetched and built only when an S/T row is asked. Results: branch `standin-results`, `runs/<date>-<branch>-<sha>-<run>/summary.txt`.
