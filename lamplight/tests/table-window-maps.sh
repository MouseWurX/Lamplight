#!/usr/bin/env bash
# Lamplight 0479 test: 0030's word-table window (LLAMA_TABLE_DIRECT=1) stays one mapping on Linux. Before 0479 every
# page read in or given back was an mprotect, scattered pages split the window into two kernel maps each, and past
# vm.max_map_count (65530) the window could not take a page: "could not take 4 KiB of memory for the window" and an
# abort at the first long prompt (Bob #89, A40, Qwen 4 GSQ). Here, with a tiny window that keeps giving pages back:
#   - the words match the memory map (window off);
#   - the run makes no more mprotect calls than the run with the window off (counted with strace).
#   bash lamplight/tests/table-window-maps.sh <Lamplight or llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder]
# Needs strace. The tiny brain is the one lamplight/tests/table-window.py makes (it is made here if missing).
# Lowering vm.max_map_count to show the abort is NOT done: the whole machine shares that limit.
set -u
SRC=$(cd "${1:?usage: table-window-maps.sh <checkout, built> [work folder]}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${2:-$(mktemp -d /tmp/twm-XXXX)}
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
[ -f "$SRC/llama.cpp/CMakeLists.txt" ] && CODE="$SRC/llama.cpp" || CODE="$SRC"   # Lamplight 0452
BIN="$CODE/build/bin"
command -v strace >/dev/null || { echo "FAIL strace is needed"; exit 1; }
if [ ! -f "$WORK/qwen4exp-moe.gguf" ]; then
    python3 -I "$HERE/table-window.py" "$SRC" "$WORK" >/dev/null 2>&1 || true
fi
[ -f "$WORK/qwen4exp-moe.gguf" ] || { echo "FAIL no tiny brain in $WORK"; exit 1; }

fails=0
check() { if [ "$1" = 1 ]; then echo "PASS $2"; else echo "FAIL $2"; fails=$((fails+1)); fi; }
run() { # $1 = LLAMA_TABLE_DIRECT; prints "<words md5> <mprotect calls>"
    local st="$WORK/mprotect-$1.txt" md
    md=$(env LLAMA_TABLE_DIRECT="$1" LLAMA_TABLE_DIRECT_MIB=0.04 timeout 300 strace -f -qq -e trace=mprotect -o "$st" \
        "$BIN/llama-completion" -m "$WORK/qwen4exp-moe.gguf" -f "$WORK/prompt.txt" -n 32 -c 2048 -fa on -no-cnv \
        --temp 0 -t 2 --lazy-mode on 2>"$WORK/err-$1.txt" | md5sum | cut -c1-32)
    echo "$md $(grep -c . "$st")"
}
read -r w_off m_off < <(run 0)
read -r w_on m_on < <(run 1)
echo "window off: words $w_off, mprotect $m_off; window on (tiny): words $w_on, mprotect $m_on"
check "$([ "$w_on" = "$w_off" ] && echo 1)" "the tiny window gives the same words as the memory map"
check "$(grep -q 'could not take' "$WORK/err-1.txt" || echo 1)" "the window never failed to take a page"
check "$([ "$m_on" -le "$m_off" ] && echo 1)" "the window makes no mprotect calls of its own ($m_on vs $m_off; before 0479 one per page read or given back)"
[ $fails = 0 ] && echo "ALL PASS" || { echo "$fails FAILED"; exit 1; }
