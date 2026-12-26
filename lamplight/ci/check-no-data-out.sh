#!/usr/bin/env bash
# Lamplight 0321 no-data-out-guard: fails when patch 0298 (no data out) is missing from the tree.
# The owner's rule: nothing Lamplight ships or starts sends usage data. 0298 was once left off lamplight-next
# (its pull request went to the release branch only), so every build and every push checks for it.
# Run from the repository root. Plain greps, no build, about a second.
set -uo pipefail
fail=0
# Lamplight 0452: llama.cpp's files live in llama.cpp/ (the top folder on branches from before the move)
C=.; [ -f llama.cpp/CMakeLists.txt ] && C=llama.cpp
need() { # need <file> <fixed string> <what it means>
  if [ ! -f "$1" ]; then echo "no-data-out: MISSING file $1 ($3)"; fail=1
  elif ! grep -qF -- "$2" "$1"; then echo "no-data-out: $1 lacks '$2' ($3)"; fail=1; fi
}
nothave() { # nothave <file> <regex> <what it means>
  if [ -f "$1" ] && grep -qE -- "$2" "$1"; then echo "no-data-out: $1 has '$2' ($3)"; fail=1; fi
}
need lamplight/PATCHES.md '`0298-no-data-out.patch`' 'PATCHES.md entry'
need lamplight/ENGINE-MAP.md '### 0298-no-data-out' 'ENGINE-MAP section'
need lamplight/llama-cpp-map.md '## Where the engine can reach the network' 'outbound-path map'
need "$C"/common/download.cpp 'return "Lamplight";' 'User-Agent carries no build or commit'
need "$C"/common/download.cpp 'LAMPLIGHT_NET_REFRESH' 'cached -hf start asks the Hub nothing'
need "$C"/common/hf-cache.cpp 'common_download_user_agent' 'Hub calls use the plain User-Agent'
need "$C"/tools/server/server-common.cpp 'LAMPLIGHT_REMOTE_MEDIA' 'server fetches no web-address media'
need "$C"/tools/grow-get/grow-get.cpp 'common_download_user_agent()' 'grow-get uses the plain User-Agent'
need lamplight/llama-cpp-map.md 'tools/grow-get/grow-get.cpp' 'grow-get is on the outbound-path map'
need "$C"/tools/ui/src/lib/components/app/content/MarkdownContent/markdown-processor.ts 'rehypeBlockRemoteMedia' 'web pictures become links'
need "$C"/tools/ui/src/lib/components/app/content/MarkdownContent/plugins/rehype/block-remote-media.ts 'export' 'web pictures become links'
need "$C"/tools/ui/src/lib/components/app/content/MarkdownContent/safe-html-config.ts 'addHook' 'raw HTML loses remote src and CSS url()'
nothave "$C"/tools/ui/src/lib/utils/heic-to-jpeg.ts "import\\(['\"]https?:" 'HEIC decoder from a CDN'
need lamplight/ci/build-ui.sh 'dist/index.html' 'release builds our own UI'
need lamplight/ci/linux-build.sh 'LLAMA_USE_PREBUILT_UI=OFF' 'Linux build embeds our UI, not the HF bucket copy'
need .github/workflows/lamplight.yml 'LLAMA_USE_PREBUILT_UI=OFF' 'Windows build embeds our UI, not the HF bucket copy'
need .github/workflows/lamplight.yml 'build-ui.sh' 'release builds our own UI'
need lamplight/tests/no-data-out.py 'LAMPLIGHT_REMOTE_MEDIA' 'test'
need "$C"/tools/ui/tests/unit/no-data-out.test.ts 'describe' 'UI test'
# Every cmake configure in lamplight.yml and linux-build.sh that builds the server must say PREBUILT_UI=OFF.
for f in .github/workflows/lamplight.yml lamplight/ci/linux-build.sh; do
  [ -f "$f" ] || continue
  while IFS=: read -r n _; do
    # a configure that only feeds a single-library build (ggml-vulkan) is fine
    sed -n "$((n+1))p" "$f" | grep -q -- '--target ggml-vulkan' && continue
    echo "no-data-out: $f:$n configures a server build without -DLLAMA_USE_PREBUILT_UI=OFF"; fail=1
  done < <(grep -nE 'cmake (-S|-B)' "$f" | grep -v 'LLAMA_BUILD_SERVER=OFF' | grep -v 'LLAMA_USE_PREBUILT_UI=OFF')
done
if [ "$fail" = 0 ]; then echo "no-data-out: 0298 is in this tree"; else
  echo "no-data-out: FAILED. Patch 0298 (no data out) is missing or broken; carry it over (git cherry-pick 445a2ae37) before any build ships."; fi
exit $fail
