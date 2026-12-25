# bench/hy4/: Tencent's Hy4.1 flash on one rented card (0491)

- **In:** a commit with `Standin: go`, `Standin-Runs: kit:hy4`, `Standin-Disk: 180` and a card whose pod has 72 GiB of memory
  or more (an L40S). Row names after `kit:hy4` pick rows (else `H4_ROWS`, else all).
- **Process:** checks the pod's memory and disk, downloads the ready-made GGUF (`HY4_QUANT`, default IQ2_M, 91.9 GB in two
  files, pinned) and its picture reader, builds Lamplight for CUDA and Vulkan and newer llama.cpp for CUDA, holds the card
  to 16 GB, then runs `../../tests/hy4-flash.py` (odds, a picture) and the stand-in's client (speeds) on each.
- **Guesser rows** (`d7`, `d3`, `dq`, `dv`, 0492): the brain's own DFly 2.1 helper, made on the pod from the original weights'
  one file that holds it. To beat with guessing at 16 GB: Strata's published 38.7 (prose) and 47.6 (code).
- **Profile rows** (`pg`, `pa`, `pu`, 0538): one short reply under NVIDIA's nsys; `kernels.py` writes the card's time per word by
  kernel to `<row>.log` and the last words' kernels in order to `<row>.last.csv.gz`. Not speeds to quote.
- **Look-ahead rows** (`l3`, `l5`, `l8`, `ld`, `lv`, `pl`, 0539): `g1` and `v1` sending the next layer's likely experts up early.
- **Out:** the stand-in results folder (branch `standin-results`): `summary.txt` (first line PASS/CHECK/RUNNING),
  `summary.json`, per row `<row>.json`, `<row>.notes.txt`, `<row>.log`.
- **Rules:** bench only. The number to beat at 16 GB is Strata's published 36.8 tok/s (prose) and 37.5 (code) without guessing
  ahead, on the Q4_K_M file (`HY4_QUANT=Q4_K_M`, `Standin-Disk: 220`, `H4_NEED_GIB=110`).
- **Stops:** the dispatcher deletes the pod at the cost cap; the kit starts no new row after `H4_MAX_MIN` (180) minutes.
