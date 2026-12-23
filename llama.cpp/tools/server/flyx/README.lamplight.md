# FLYX document readers (vendored)

`core/document/` is FLYX's document reader (PDF, Word, PowerPoint, Excel, plain text), copied unchanged from
FLYX (https://github.com/enwove/flyx, commit f9098de, v0.2.3), Apache License 2.0, Copyright 2026 The flyx Authors.
See `LICENSE` and `NOTICE` (FLYX's own, unchanged).

Lamplight 0273 uses it to read documents sent in chat requests (`LLAMA_DOCUMENTS=1`).

The other headers under `core/` are Lamplight's small stand-ins (not FLYX code) for the FLYX parts the reader
includes: chat content parts, the clock, a SHA-256, a CPU-core lease (none here), and image decoding (none here:
Lamplight reads documents as text only, so a scanned page is named, not shown).

To update: copy `core/document/*` from a newer FLYX and rebuild; the stand-ins only need changing if the reader
starts to use more of FLYX.
