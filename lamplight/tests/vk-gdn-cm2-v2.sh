#!/usr/bin/env bash
# Lamplight 0467 vk-gdn-cm2-v2 check: the delta-net kernels against the processor, with the older and the newer RTX shader.
# Needs an RTX card (the shader isn't used elsewhere) and a build with the tests (LLAMA_BUILD_TESTS=ON).
#   bash lamplight/tests/vk-gdn-cm2-v2.sh <build>/bin [device, default Vulkan0]
set -u
bin=${1:?usage: vk-gdn-cm2-v2.sh <build>/bin [device]}; dev=${2:-Vulkan0}; bad=0
for v2 in 0 1; do
  for op in GATED_DELTA_NET GATED_DELTA_NET_CACHE_FUSION; do
    out=$(GGML_VK_GDN_CM2_V2=$v2 "$bin/test-backend-ops" test -b "$dev" -o "$op" 2>&1)
    out=$(printf '%s\n' "$out" | sed 's/\x1b\[[0-9;]*m//g')
    ok=$(printf '%s\n' "$out" | grep -c ': OK$'); fail=$(printf '%s\n' "$out" | grep -c ': FAIL$')
    if [ "$ok" -gt 0 ] && [ "$fail" -eq 0 ]; then r=PASS; else r=FAIL; bad=1; fi
    echo "$r GGML_VK_GDN_CM2_V2=$v2 $op: $ok ok, $fail failed"
  done
done
exit $bad
