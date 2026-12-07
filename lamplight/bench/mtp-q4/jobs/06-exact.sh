# A test build that also had a since-dropped last-layer change (0297 while tested, no effect on words); then this branch merged with PR 57 (0288/0292/0293, GGML_CUDA_EXACT_ROUNDS=1:
# exact guess checks on CUDA). Plain vs draft-mtp n-max 1/2/3, words compared; mtp2 run twice for repeatability.
. "$KIT/lib.inc"
ref=$(git -C "$SRC" rev-parse HEAD); a=r-${ref:0:8}
build "$ref" "$a" || exit 1
git -C "$SRC" fetch -q origin claude/project-thread-o0shwe && git -C "$SRC" branch -f pr57 FETCH_HEAD
d="$W/t-x57-${ref:0:8}"
if [ ! -d "$d" ]; then
  git -C "$SRC" worktree add -f -q -b "x57-${ref:0:8}" "$d" "$ref" &&
  git -C "$d" -c user.name=pod -c user.email=pod@local merge -q --no-edit pr57 || { echo "merge with PR 57 failed"; exit 1; }
fi
build "x57-${ref:0:8}" "x57-${ref:0:8}" || exit 1
model || exit 1
C="-fa on --jinja --load-mode mmap --lazy-mode on -ctk q8_0 -ctv q8_0 -np 1 -c 65536 --fit on --fit-target 600 --moe-cache-mib 8000 --moe-cache-cpu-share 0"
BIN="$W/b-$a/bin"
serve "$BIN" a-plain $C && ask a-plain
for n in 1 2 3; do serve "$BIN" a-mtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask a-mtp$n && same a-plain a-mtp$n; done
BIN="$W/b-x57-${ref:0:8}/bin"; export GGML_CUDA_EXACT_ROUNDS=1
serve "$BIN" e-plain $C && ask e-plain && same a-plain e-plain
for n in 1 2 3; do serve "$BIN" e-mtp$n $C --spec-type draft-mtp --spec-draft-n-max $n && ask e-mtp$n && same e-plain e-mtp$n; done
serve "$BIN" e-mtp2b $C --spec-type draft-mtp --spec-draft-n-max 2 && ask e-mtp2b && same e-mtp2 e-mtp2b && same e-plain e-mtp2b
