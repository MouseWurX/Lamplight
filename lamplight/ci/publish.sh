#!/usr/bin/env bash
# Puts one Lamplight file on the test pre-release lamplight-<version> (from 5: N1bN2, Lamplight's number then the llama.cpp build it's built on, like 5b12282) (made if it isn't there yet), with a
# .sha256 beside it. A pre-release is never GitHub's "latest", so Bob's own update check (releases/latest) never
# sees it. Run by .github/workflows/lamplight.yml only when started by hand with "publish" ticked.
set -euo pipefail
ver="$1"; tag="$2"; file="$3"
rel="lamplight-$ver"
repo="$GITHUB_REPOSITORY"
sha256sum "$file" | awk '{print $1}' > "$file.sha256"
notes=$(cat <<NOTES
**Test build.** Lamplight is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), created to give better flexibility when using AI models. It is not an official llama.cpp build.

This is llama.cpp $tag with the Lamplight commits at [$GITHUB_SHA](https://github.com/$repo/commit/$GITHUB_SHA). How to run it: [README](https://github.com/$repo/blob/$GITHUB_SHA/README.md). Unpack it into a folder of its own and start \`llama-server -m your-model.gguf\`. No other app is needed. An NVIDIA card also needs NVIDIA's CUDA runtime for CUDA (see below).

llama.cpp is MIT licensed: Copyright (c) 2023-2026 The ggml authors. The licence text is in every download as LICENSE-llama.cpp.
NOTES
)
# Nov 18: a build whose patches change ggml carries our own ggml files too (and ggml-cuda on Windows), which replace the official ones.
if [ "${BE_GGML:-}" = "true" ]; then notes="$notes

**The whole engine is in the download**, built from one tree: our own ggml, every processor variant, the CUDA backend and the Vulkan backend. Don't mix its files with another llama.cpp build's."
else notes="$notes

The patches in this build change only llama and the server; the ggml and card files are the official ones."; fi
# Lamplight 0508 (Lightsmith #134, Dec 25): say which CUDA each download needs, so installers pair the right runtime.
# Both publish steps pass both versions, so whichever runs last writes the same note.
# 0653 (Bob, handoffs #198): each CUDA runtime is a download of its own on the release, named here.
if [ -n "${BE_CUDA_LINUX:-}${BE_CUDA_WIN:-}" ]; then notes="$notes

**CUDA versions.**"
  if [ -n "${BE_CUDA_LINUX:-}" ]; then notes="$notes
- Linux (\`linux-x64.tar.gz\`): built with CUDA ${BE_CUDA_LINUX}. Its \`libggml-cuda.so\` needs the CUDA ${BE_CUDA_LINUX%%.*} runtime (\`libcudart.so.${BE_CUDA_LINUX%%.*}\`, \`libcublas.so.${BE_CUDA_LINUX%%.*}\`), in \`lamplight-$ver-cudart-linux-cuda-${BE_CUDA_LINUX}-x64.tar.gz\` on this release (NVIDIA's own files, unchanged, with NVIDIA's licence): unpack it where you unpacked Lamplight, and its files land in the same folder. NVIDIA's CUDA ${BE_CUDA_LINUX%%.*} packages work too. Another CUDA major version won't do."; fi
  if [ -n "${BE_CUDA_WIN:-}" ]; then notes="$notes
- Windows (\`win-x64.zip\`): built with CUDA ${BE_CUDA_WIN}. Its \`ggml-cuda.dll\` needs the CUDA ${BE_CUDA_WIN%%.*} runtime (\`cudart64_${BE_CUDA_WIN%%.*}.dll\`, \`cublas64_${BE_CUDA_WIN%%.*}.dll\`): they are in \`lamplight-$ver-cudart-win-cuda-${BE_CUDA_WIN}-x64.zip\` on this release (NVIDIA's own files, unchanged, with NVIDIA's licence): unpack it into the Lamplight folder."; fi
fi
for i in 1 2 3; do
  # Nov 20: a rebuild under the same number refreshes the note and the commit it points at, so they never name older patches.
  if gh release view "$rel" -R "$repo" > /dev/null 2>&1; then gh release edit "$rel" --target "$GITHUB_SHA" --notes "$notes" -R "$repo" || true; break; fi
  gh release create "$rel" --target "$GITHUB_SHA" --title "Lamplight ${ver#v} (Lamplight ${ver%%b*} on llama.cpp $tag, test build)" --notes "$notes" --prerelease --latest=false -R "$repo" && break || sleep 10
done
gh release upload "$rel" "$file" "$file.sha256" --clobber -R "$repo"
