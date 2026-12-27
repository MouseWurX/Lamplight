#!/usr/bin/env bash
# Lamplight 0561: Lamplight for an Android phone's processor (arm64), used by .github/workflows/lamplight-android.yml.
#   app:    what an app that compiles its engine from this source gets: libllama and ggml as shared libraries, one
#           ggml-cpu for each kind of phone chip, picked when the app starts. Result: build-android-app/bin/*.so
#   static: the same code as programs that need no library, for a test on any arm64 Linux machine or over adb.
#           Result: build-android-static/bin
# Needs ANDROID_NDK (or ANDROID_NDK_LATEST_HOME, as GitHub's runners have it), CMake and Ninja. Run from the top folder.
set -euo pipefail
mode="${1:?app or static}"
ndk="${ANDROID_NDK:-${ANDROID_NDK_LATEST_HOME:-${ANDROID_NDK_HOME:-}}}"
[ -f "$ndk/build/cmake/android.toolchain.cmake" ] || { echo "No Android NDK: set ANDROID_NDK"; exit 1; }
sed -n 's/^Pkg.Revision *= */NDK /p' "$ndk/source.properties"
# The settings an app needs. No OpenMP (the NDK's is not on the phone), no OpenSSL, no server or web page.
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI=arm64-v8a "-DANDROID_PLATFORM=${ANDROID_API:-android-28}"
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF)
cd llama.cpp
case "$mode" in
  app)
    # 16 KB pages: Google Play asks for them, and newer phones use them
    cmake -S . -B build-android-app "${common[@]}" -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
      -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build build-android-app -j "$(nproc)"
    strip=("$ndk"/toolchains/llvm/prebuilt/*/bin/llvm-strip)
    "${strip[0]}" build-android-app/bin/*.so
    ls -la build-android-app/bin/
    ;;
  static)
    # i8mm and dot products: every flagship phone chip since 2022
    cmake -S . -B build-android-static "${common[@]}" -DBUILD_SHARED_LIBS=OFF -DCMAKE_EXE_LINKER_FLAGS=-static \
      -DGGML_CPU_ARM_ARCH="${ARM_ARCH:-armv8.6-a+dotprod+i8mm+fp16}" -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON
    cmake --build build-android-static -j "$(nproc)" --target llama-perplexity llama-bench llama-simple llama-quantize test-llama-archs test-backend-ops
    ls -la build-android-static/bin/
    ;;
  *) echo "unknown mode: $mode"; exit 1 ;;
esac
