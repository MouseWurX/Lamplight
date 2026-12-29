#!/usr/bin/env bash
# Lamplight 0642: put the licence texts of the code in a download beside it. Run from the repository's top folder:
#   bash lamplight/ci/copy-licenses.sh <the download's folder>
# llama.cpp's own is LICENSE-llama.cpp; llama.cpp/licenses/ holds the ones that have no folder of their own.
set -eu
out="$1"
cp llama.cpp/LICENSE "$out/LICENSE-llama.cpp"
cp llama.cpp/licenses/LICENSE-* "$out/"
cp llama.cpp/ggml/src/ggml-cuda/libtrellis/LICENSE "$out/LICENSE-libtrellis"
cp llama.cpp/ggml/src/ggml-cuda/flyx/LICENSE "$out/LICENSE-flyx"
# two NOTICE files: the kernels' and the server's
{ cat llama.cpp/ggml/src/ggml-cuda/flyx/NOTICE; printf '\n----\n\n'; cat llama.cpp/tools/server/flyx/NOTICE; } > "$out/NOTICE-flyx"
