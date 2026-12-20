# trainable-arch/: GGUF to Hugging Face map (0294)

- Rule (Models project, Dec 7): every architecture Lamplight runs must be trainable in the lab, experts included.
- `../TRAINABLE-ARCH-MAP.md` is the guide: verdicts, flags and how to re-run. `ARCHES.md`, `NAME-MAPS.md`, `RESULTS.tsv` and
  `MXFP4-REPACK.json` are its generated tables.
- **Rules:** re-run after a llama.cpp update or a new architecture; flag any architecture that can't round-trip.
