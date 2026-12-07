# (02 = 01 again: the UI asset step broke both builds in 01) Reproduce the reported crashes on the reported build (next56 = 56779cc) and on lamplight-next as of this kit (da20ff5).
. "$KIT/lib.inc"
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536"
for b in next56:56779cc next:da20ff5; do
  name=${b%%:*}; ref=${b#*:}
  build "$ref" "$name" || continue
  BIN="$W/b-$name/bin"
  [ -n "${MODEL:-}" ] || model || { echo "NO MODEL"; exit 1; }
  serve "$BIN" "$name-plain" $C --fit on --fit-target 600 && ask "$name-plain"
  serve "$BIN" "$name-fit-mtp2" $C --fit on --fit-target 600 --spec-type draft-mtp --spec-draft-n-max 2 && ask "$name-fit-mtp2"
  serve "$BIN" "$name-nofit-mtp2" $C --fit off -ngl 99 --n-cpu-moe 28 --spec-type draft-mtp --spec-draft-n-max 2 && ask "$name-nofit-mtp2"
done
