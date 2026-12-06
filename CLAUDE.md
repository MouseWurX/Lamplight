# Notes for AI assistants working on Lamplight

Lamplight is llama.cpp plus our commits. Read [README.md](README.md) and [lamplight/ENGINE-MAP.md](lamplight/ENGINE-MAP.md)
first. llama.cpp's own [AGENTS.md](AGENTS.md) is for contributions to ggml-org/llama.cpp; never open pull requests there from here.
Lamplight's own agent notes, the project handoff and its handshake are in [lamplight/AGENTS.md](lamplight/AGENTS.md).

- One change = one commit, subject `Lamplight NNNN <name>` (the next free number), described in lamplight/PATCHES.md.
- Everything new is off by default (an environment key or flag turns it on) until a test shows a gain.
  Lossy tricks only behind Bob's Turbo and its quality gate.
- Say "Lamplight", never any older engine name. Keep people's names, folder paths, device names and addresses out.
- Keep llama.cpp's LICENSE unchanged. Credit ideas ported from other projects in the commit and in PATCHES.md.
- Untested claims read "unproven in our lab, as we have yet to test".
- Builds: .github/workflows/lamplight.yml. Releases only by hand, and only with the owner's go.
