#!/usr/bin/env bash
# Lamplight 0562: Lamplight for an iPhone (arm64), used by .github/workflows/lamplight-phones.yml. Runs on a Mac with Xcode.
#   app:  what an app that compiles its engine from this source gets: static libllama, common and ggml with Metal for the
#         iPhone's own system. Result: build-ios-app
#   mac:  the same code as programs for the Mac itself, to run Dory 2.0 on Apple cores and Apple graphics without a phone.
#         Result: build-ios-mac/bin
# Run from the top folder.
set -euo pipefail
mode="${1:?app or mac}"
xcodebuild -version | sed -n 1p
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF)
cd llama.cpp
case "$mode" in
  app)
    cmake -S . -B build-ios-app "${common[@]}" -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DCMAKE_OSX_DEPLOYMENT_TARGET="${IOS_MIN:-16.4}" -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build build-ios-app -j "$(sysctl -n hw.logicalcpu)"
    find build-ios-app -name '*.a' -exec ls -la {} +
    ;;
  mac)
    cmake -S . -B build-ios-mac "${common[@]}" -DLLAMA_BUILD_TESTS=ON
    cmake --build build-ios-mac -j "$(sysctl -n hw.logicalcpu)" --target llama-perplexity llama-bench llama-quantize test-llama-archs test-backend-ops
    ;;
  *) echo "unknown mode: $mode"; exit 1 ;;
esac
