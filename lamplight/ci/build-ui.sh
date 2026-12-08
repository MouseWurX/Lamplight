#!/usr/bin/env bash
# Lamplight 0298 (no data out): builds llama-server's web UI from our own tools/ui source into tools/ui/dist,
# which the UI step of the CMake build embeds first (scripts/ui-assets.cmake, priority 1). Without it a release
# embedded upstream's prebuilt UI from its Hugging Face bucket, which loads a HEIC decoder from a public CDN and
# shows web pictures in replies by itself. The CMake builds also pass -DLLAMA_USE_PREBUILT_UI=OFF, so a failed
# build here never falls back to upstream's copy. Fails if the built UI still names a CDN it would load code from.
# Run from the folder that holds llama.cpp/ (the workflow's layout), with Node.js and npm on the PATH.
set -euo pipefail
cd llama.cpp/tools/ui
node --version
npm ci --no-audit --no-fund
npm run build
test -f dist/index.html || { echo "build-ui: no dist/index.html"; exit 1; }
for cdn in cdn.jsdelivr.net unpkg.com cdnjs.cloudflare.com fonts.googleapis.com fonts.gstatic.com; do
  if grep -rlq "$cdn" dist; then
    echo "build-ui: the built UI names $cdn (it must load nothing from the internet by itself):"
    grep -rl "$cdn" dist
    exit 1
  fi
done
echo "build-ui: our own UI built ($(find dist -type f | wc -l) files), no CDN loads"
