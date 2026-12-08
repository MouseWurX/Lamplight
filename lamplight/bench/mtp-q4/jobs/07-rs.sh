# Is the rollback memory (n_rs_seq > 0, which draft-mtp turns on) what moves the words? Plain decoding with
# LLAMA_TEST_N_RS_SEQ=1/2 (no drafting), and with LLAMA_RS_REPLAY=1, against plain.
. "$KIT/lib.inc"
ref=$(git -C "$SRC" rev-parse HEAD); a=r-${ref:0:8}
build "$ref" "$a" || exit 1
model || exit 1
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit on --fit-target 600 --moe-cache-mib 8000 --moe-cache-cpu-share 0"
BIN="$W/b-$a/bin"
serve "$BIN" s-plain $C && ask s-plain && same a-plain s-plain
for n in 1 2; do LLAMA_TEST_N_RS_SEQ=$n serve "$BIN" s-rs$n $C && ask s-rs$n && same s-plain s-rs$n && same a-mtp$n s-rs$n; done
LLAMA_TEST_N_RS_SEQ=2 LLAMA_RS_REPLAY=1 serve "$BIN" s-rs2r $C && ask s-rs2r && same s-plain s-rs2r
grep -h "n_rs_seq\|rs_replay" "$OUT"/srv-s-rs*.log | sort -u | head
