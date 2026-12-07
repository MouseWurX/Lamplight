# Lamplight 0300 (CUDA ARANGE support check; numbered 0296 while tested) on this branch: plain vs draft-mtp n-max 1/2/3, Lightsmith's command
# (fit on) plus its 32 GB RAM re-test flags; then the reported fit-off command. Words compared with plain.
. "$KIT/lib.inc"
ref=$(git -C "$SRC" rev-parse HEAD); name=fix-${ref:0:8}
build "$ref" "$name" || exit 1
BIN="$W/b-$name/bin"; model || exit 1
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit on --fit-target 600 --moe-cache-mib 8000 --moe-cache-cpu-share 0"
serve "$BIN" fix-plain $C && ask fix-plain
grep -E "fit|projected" "$OUT/srv-fix-plain.log" | grep -iv "^0.*D " | tail -4
for n in 1 2 3; do
  serve "$BIN" fix-mtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask fix-mtp$n && same fix-plain fix-mtp$n
  grep -E "fit|projected" "$OUT/srv-fix-mtp$n.log" | tail -4
done
serve "$BIN" fix-nofit-mtp2 -fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit off -ngl 99 --n-cpu-moe 28 --spec-type draft-mtp --spec-draft-n-max 2 && ask fix-nofit-mtp2 && same fix-plain fix-nofit-mtp2
nvidia-smi --query-gpu=memory.used --format=csv,noheader
