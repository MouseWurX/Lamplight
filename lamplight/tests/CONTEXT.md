# tests/: one check per patch

- **Name:** after the patch it checks (`<patch-name>.py`, `.cpp`, `.sh` or `.mjs`). PATCHES.md and ENGINE-MAP.md name
  these files by path, and pods run some by path (`live-cvec.py`), so the folder stays flat and files keep their names.
- **In:** a built Lamplight (`LT_BIN`) and, for some, a model; most use a tiny made-up brain.
- **Out:** pass/fail on stdout; nothing is written into the repo.
- **GUPPI:** on by default since 0324, and it overrides hand-set dials. A test of one key or one hand-set flag runs
  with `LLAMA_GUPPI=0` (set it in the shell: every test passes the environment on); `guppi.py` and `guppi-mtp.py` run as they are.
- **Rules:** a test that needs a card runs through the stand-in (`../bench/standin/`), not by hand.
  Speed fixes must give the same words as plain decoding; a test compares them.
