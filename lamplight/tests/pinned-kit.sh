#!/usr/bin/env bash
# Lamplight 0358 test: lamplight/bench/pinned/pod-bench.sh runs a package fetched by pinned URL only when its sha256
# matches, passes OUT and the other rows, and refuses bad hashes, non-https URLs and requests with no pin row.
#   bash lamplight/tests/pinned-kit.sh <checkout>
set -u
SRC="$(cd "${1:?usage: pinned-kit.sh <checkout>}" && pwd)"; T="$(mktemp -d)"; fails=0
check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails+1)); fi; }
mkdir -p "$T/src/bob-cards"
printf '#!/usr/bin/env bash\necho "PASS bob cards ran, rows=$PIN_ROWS ref=$LAMPLIGHT_REF" > "$OUT/summary.txt"\necho "row 1 $(date -u +%%T)" >> "$OUT/STATUS"\n' > "$T/src/bob-cards/run.sh"
tar -czf "$T/bob-cards.tar.gz" -C "$T/src" bob-cards
SHA=$(sha256sum "$T/bob-cards.tar.gz" | cut -d' ' -f1)
run() { local d="$T/$1"; mkdir -p "$d/kit" "$d/out"; cp "$SRC/lamplight/bench/pinned/pod-bench.sh" "$d/kit/"
  OUT="$d/out" EXTRA_ROWS="$2" LAMPLIGHT_REF=abc123 PIN_ALLOW_FILE="${3:-1}" bash "$d/kit/pod-bench.sh" > "$d/log" 2>&1; echo $? > "$d/rc"; }
run ok "x|cu|A=1|;pin|file://$T/bob-cards.tar.gz|$SHA;y|vk||"
check "a matching hash runs the package (one top folder, run.sh)" 'grep -q "^PASS bob cards ran" "$T/ok/out/summary.txt"'
check "the other rows and the commit reach the package" 'grep -q "rows=x|cu|A=1|;y|vk|| ref=abc123" "$T/ok/out/summary.txt"'
check "STATUS gets the kit's phases and its own lines" 'grep -q "^pin-run" "$T/ok/out/STATUS" && grep -q "^row 1" "$T/ok/out/STATUS" && [ "$(cat "$T/ok/rc")" = 0 ]'
run bad "pin|file://$T/bob-cards.tar.gz|$(echo "$SHA" | tr 0-9a-f 1-9a-f0)"
check "a wrong hash is refused and nothing runs" 'grep -q "^CHECK - pinned kit not run: sha256 mismatch" "$T/bad/out/summary.txt" && ! grep -q "row 1" "$T/bad/out/STATUS"'
run nopin "x|cu||"
check "no pin row: refused" 'grep -q "no .pin|<url>|<sha256>. row" "$T/nopin/out/summary.txt"'
run http "pin|http://example.org/k.tar.gz|$SHA" 0
check "plain http: refused" 'grep -q "only https URLs" "$T/http/out/summary.txt"'
run file "pin|file://$T/bob-cards.tar.gz|$SHA" 0
check "file:// outside tests: refused" 'grep -q "only https URLs" "$T/file/out/summary.txt"'
cp "$T/src/bob-cards/run.sh" "$T/one.sh"; S1=$(sha256sum "$T/one.sh" | cut -d' ' -f1)
run sh "pin|file://$T/one.sh|$S1"
check "a single .sh package runs" 'grep -q "^PASS bob cards ran" "$T/sh/out/summary.txt"'
rm -rf "$T"
[ $fails = 0 ] && echo "ALL PASS" || echo "$fails FAILED"; exit $((fails > 0))
