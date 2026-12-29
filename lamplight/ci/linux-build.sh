#!/usr/bin/env bash
# Lamplight's Linux build, used by .github/workflows/lamplight.yml (Nov 26).
#   fetch: get the checked-out tree ready (lamplight/ci/prepare.sh; leaves out the patch numbers in $WITHOUT)
#   cpu:   inside ubuntu:22.04 (glibc 2.35, as upstream's Ubuntu downloads): the processor build and the static tools
#   cuda:  inside ubuntu:22.04: our own libggml-cuda.so with CUDA $CUDAVER (NVIDIA's redistributable parts only)
#   vulkan: inside ubuntu:22.04: our own libggml-vulkan.so with LunarG's Vulkan SDK
# Run from the repository's top folder.
set -euo pipefail
mode="${1:?fetch, cpu, cuda or vulkan}"

deps() {
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq build-essential git curl ca-certificates python3 python3-pip libssl-dev xz-utils > /dev/null
  # the folder belongs to the runner, not the container's root; without this, git refuses it, the build number reads 0,
  # and the server's web page comes from llama.cpp's "latest" instead of the tag's own
  git config --global --add safe.directory '*'
  # CUDA 13 needs a newer CMake than Ubuntu 22.04's 3.22
  python3 -m pip install -q 'cmake>=3.28,<4' ninja
  cmake --version | sed -n 1p
  ldd --version | sed -n 1p
}

case "$mode" in
  fetch)
    bash lamplight/ci/prepare.sh
    ;;
  cpu)
    deps
    cd llama.cpp
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_RPC=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_PREBUILT_UI=OFF
    # Lamplight 0298: tools/ui/dist is built on the host first (lamplight/ci/build-ui.sh); the build fails if it is missing
    test -f tools/ui/dist/index.html || { echo 'tools/ui/dist missing: run lamplight/ci/build-ui.sh first'; exit 1; }
    cmake --build build -j4 --target llama-server llama-bench llama-gguf-split ggml-rpc-server llama-diffusion-cli test-llama-archs llama-imatrix llama-act-dump llama-input-sums # 0566, 0626: the lab tools
    # upstream skips cvector-generator and export-lora when the backends load at run time, so it gets its own CPU-only, static build
    cmake -B build-cv -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build build-cv -j4 --target llama-cvector-generator llama-export-lora
    ;;
  cuda)
    deps
    want="${CUDAVER:?no CUDA version}"
    base=https://developer.download.nvidia.com/compute/cuda/redist/
    ver=$(curl -fsSL "$base" | grep -o "redistrib_${want//./\\.}\(\.[0-9]\+\)*\.json" | sed 's/redistrib_//; s/\.json$//' | sort -V | tail -1)
    [ -n "$ver" ] || { echo "No NVIDIA redistributable list for CUDA $want"; exit 1; }
    echo "CUDA $want -> $ver"
    cuda=/opt/cuda; mkdir -p "$cuda" parts
    curl -fsSL "$base/redistrib_$ver.json" -o redist.json
    # the compiler, the runtime and cuBLAS (and CCCL, whatever its part is called in this version)
    python3 - "$base" > parts.txt <<'PY'
import json, sys
j = json.load(open('redist.json'))
want = ['cuda_nvcc', 'cuda_crt', 'libnvvm', 'cuda_cudart', 'cuda_nvrtc', 'cuda_nvtx', 'cuda_profiler_api', 'libcublas', 'cuda_nvml_dev'] + [k for k in j if 'cccl' in k]
for n in want:
    rel = (j.get(n) or {}).get('linux-x86_64', {}).get('relative_path') if isinstance(j.get(n), dict) else None
    if rel: print(n, rel)
    else: print('skip', n, file=sys.stderr)
PY
    while read -r n rel; do
      echo "get $n"
      curl -fsSL "$base/$rel" -o part.tar.xz
      tar -xJf part.tar.xz -C parts
      rm part.tar.xz
    done < parts.txt
    for d in parts/*/; do cp -a "$d"* "$cuda/"; done
    [ -x "$cuda/bin/nvcc" ] || { echo "nvcc did not install"; exit 1; }
    # the redistributable parts put their libraries in lib/, where nvcc and CMake look in lib64/
    [ -e "$cuda/lib64" ] || ln -s lib "$cuda/lib64"
    ls "$cuda/lib64/" | grep -E 'cudart|cudadevrt|cublas' | sed -n '1,12p' || true
    export PATH="$cuda/bin:$PATH" CUDAToolkit_ROOT="$cuda" CUDA_PATH="$cuda"
    # the runtime's stub for linking (libcuda.so comes with the driver, not the toolkit)
    export LIBRARY_PATH="$cuda/lib/stubs:$cuda/lib64/stubs:${LIBRARY_PATH:-}"
    nvcc --version | tail -2
    cd llama.cpp
    cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU=OFF -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc"
    cmake --build build-cuda -j4 --target ggml-cuda
    ls -la build-cuda/bin/
    # Lamplight 0653 (Bob, handoffs #198): keep NVIDIA's own runtime files that libggml-cuda.so needs (cudart, cuBLAS,
    # cuBLASLt; NVIDIA's EULA, Attachment A, lets them go out with an application), unchanged, with NVIDIA's licence.
    # The release carries them as a download of their own (the workflow's linux job packs it).
    maj="${want%%.*}"
    rt=build-cuda/cuda-runtime; rm -rf "$rt"; mkdir -p "$rt"
    cp -P "$cuda"/lib/libcudart.so."$maj"* "$cuda"/lib/libcublas.so."$maj"* "$cuda"/lib/libcublasLt.so."$maj"* "$rt/"
    lic=$(ls ../parts/cuda_cudart*/LICENSE 2>/dev/null | head -1)
    [ -n "$lic" ] || { echo "NVIDIA's licence not found in the cuda_cudart part"; exit 1; }
    cp "$lic" "$rt/LICENSE-nvidia-cuda.txt"
    for f in "$rt"/*.so.*; do [ -L "$f" ] || echo "$(basename "$f"): $(objdump -p "$f" | awk '/RUNPATH|RPATH/ {print $2}')"; done
    ls -la "$rt"
    ;;
  vulkan)
    deps
    # LunarG's packages, as upstream's Ubuntu Vulkan download: Ubuntu 22.04's own glslc is too old for half the shaders
    apt-get install -y -qq gnupg wget > /dev/null
    wget -qO /etc/apt/trusted.gpg.d/lunarg.asc https://packages.lunarg.com/lunarg-signing-key-pub.asc
    wget -qO /etc/apt/sources.list.d/lunarg-vulkan-jammy.list https://packages.lunarg.com/vulkan/lunarg-vulkan-jammy.list
    apt-get update -qq
    apt-get install -y -qq vulkan-sdk > /dev/null
    glslc --version | sed -n 1p
    cd llama.cpp
    cmake -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_RPC=ON -DGGML_VULKAN=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build build-vulkan -j4 --target ggml-vulkan
    ls -la build-vulkan/bin/
    ;;
  *) echo "unknown mode: $mode"; exit 1 ;;
esac
