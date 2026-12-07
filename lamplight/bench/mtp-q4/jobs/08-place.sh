# With --fit on, the MTP runs got a different placement (the head's memory counts), so some experts ran on the other
# device than in plain. Same placement for all here (--fit off -ngl 99 --n-cpu-moe 28): plain vs draft-mtp n-max 1/2/3,
# without and with LLAMA_RS_REPLAY=1 (07: n_rs_seq 2 alone moved plain's words, replay did not).
. "$KIT/lib.inc"
ref=$(git -C "$SRC" rev-parse HEAD); a=r-${ref:0:8}
build "$ref" "$a" || exit 1
model || exit 1
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit off -ngl 99 --n-cpu-moe 28"
BIN="$W/b-$a/bin"
serve "$BIN" n-plain $C && ask n-plain
for n in 1 2 3; do serve "$BIN" n-mtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask n-mtp$n && same n-plain n-mtp$n; done
export LLAMA_RS_REPLAY=1
for n in 1 2 3; do serve "$BIN" n-rmtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask n-rmtp$n && same n-plain n-rmtp$n; done
grep -h "fit kept\|overrid" "$OUT"/srv-fix-plain.log "$OUT"/srv-fix-mtp1.log 2>/dev/null | head -6
