# bench/kv-tiers-qsa/: Progressive Memory on Qwen 4 (0543)

- **In:** one NVIDIA pod (`start.sh`, by its raw URL, or with `STANDIN=1` from a stand-in task), a Lamplight commit
  (`LAMPLIGHT_REF`, else branch `lamplight`).
- **Process:** builds CUDA, runs `tests/kv-tiers-qsa.py` on the card, then Qwen 4 35B-A3B UD-Q4_K_XL at 256K and 1M:
  flat q4_0 against rings (8-bit ring, the Turbo shape, small rings, flat q3_0).
- **Out:** `/workspace/out` (`summary.txt` first line PASS/CHECK; card memory, same words as flat q4_0, read and
  write tok/s).
- **Rules:** a rented run needs the owner's go above the standing cap. Rings below 8 bits are Turbo only.
