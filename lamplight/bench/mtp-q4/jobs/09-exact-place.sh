# 08: with one placement the first words match; later words move in the guess checks. PR 57's exact rounds
# (GGML_CUDA_EXACT_ROUNDS=1, build x57-1ad4b394 from job 06) at that placement: plain vs draft-mtp n-max 1/2/3,
# with and without LLAMA_RS_REPLAY=1; mtp2 twice.
. "$KIT/lib.inc"
model || exit 1
BIN="$W/b-x57-1ad4b394/bin"; [ -x "$BIN/llama-server" ] || { echo "no x57 build"; exit 1; }
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit off -ngl 99 --n-cpu-moe 28"
export GGML_CUDA_EXACT_ROUNDS=1
serve "$BIN" x-plain $C && ask x-plain
export LLAMA_RS_REPLAY=1
for n in 1 2 3; do serve "$BIN" x-rmtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask x-rmtp$n && same x-plain x-rmtp$n; done
serve "$BIN" x-rmtp2b $C --spec-type draft-mtp --spec-draft-n-max 2 && ask x-rmtp2b && same x-rmtp2 x-rmtp2b
unset LLAMA_RS_REPLAY
for n in 1 2; do serve "$BIN" x-mtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask x-mtp$n && same x-plain x-mtp$n; done
