# Job 09 was exact at one placement. Lightsmith's command (--fit on + 32 GB RAM flags) with exact rounds: speed, and
# whether the words still move (the fit places MTP runs differently once the head counts).
. "$KIT/lib.inc"
model || exit 1
BIN="$W/b-x57-1ad4b394/bin"
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit on --fit-target 600 --moe-cache-mib 8000 --moe-cache-cpu-share 0"
export GGML_CUDA_EXACT_ROUNDS=1 LLAMA_RS_REPLAY=1
serve "$BIN" f-plain $C && ask f-plain
for n in 1 2 3; do serve "$BIN" f-mtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask f-mtp$n && same f-plain f-mtp$n && same x-plain f-mtp$n; done
for t in f-plain f-mtp2; do echo "$t:"; grep -E "fit kept|CUDA0 model buffer|CPU_Mapped model buffer|offloaded" "$OUT/srv-$t.log" | head -6; done
