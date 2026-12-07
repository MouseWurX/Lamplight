# Why 04's draft-mtp words differ from plain from the first word: plain run twice (is plain itself repeatable?),
# then n-max 1/2/3 with LLAMA_RS_REPLAY=1 (0130: one delta-net state + replay, no per-guess snapshots).
. "$KIT/lib.inc"
ref=$(git -C "$SRC" rev-parse HEAD); name=fix-${ref:0:8}
build "$ref" "$name" || exit 1
BIN="$W/b-$name/bin"; model || exit 1
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit on --fit-target 600 --moe-cache-mib 8000 --moe-cache-cpu-share 0"
serve "$BIN" w-plain2 $C && ask w-plain2 && same fix-plain w-plain2
for n in 1 2 3; do
  LLAMA_RS_REPLAY=1 serve "$BIN" w-replay$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask w-replay$n && same fix-plain w-replay$n && same fix-mtp$n w-replay$n
done
