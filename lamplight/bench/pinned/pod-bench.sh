#!/usr/bin/env bash
# Lamplight 0358 pinned kit: runs another project's bench kit on a stand-in pod, fetched by a pinned URL and checked
# by sha256, so the kit never rides inside the request (Bob's card-size tests, handoffs #89: a ~200 KB kit in the
# request got HTTP 413). Started by the stand-in's pod-bench.sh for "Standin-Runs: kit:pinned"; the request names the
# package with one row: "Standin-Rows: pin|<https URL of a .tar.gz, .tgz, .zip or .sh>|<sha256>[|<entry script>]".
# Other rows go to the package as PIN_ROWS. The package runs from its own folder with OUT (write summary.txt there;
# each line added to $OUT/STATUS is pushed live), LAMPLIGHT_REF and REPO (the tested Lamplight commit), CAP_MIN and
# STANDIN_FREE_MIB set. No keys or tokens: the URL must be readable without one.
set -uo pipefail
OUT="${OUT:-/workspace/out}"; KD="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$OUT"
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
refuse() { echo "CHECK - pinned kit not run: $1" > "$OUT/summary.txt"; echo "{\"kit\": \"pinned\", \"refused\": \"$1\"}" > "$OUT/summary.json"; echo "pinned kit: $1"; exit 1; }
phase pin-fetch
PIN=""; REST=""
IFS=';' read -ra ROWS <<< "${EXTRA_ROWS:-}"
for r in "${ROWS[@]:-}"; do
  r="$(echo "$r" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
  case "$r" in pin\|*) [ -z "$PIN" ] && PIN="$r";; "") ;; *) REST="${REST:+$REST;}$r";; esac
done
[ -n "$PIN" ] || refuse "no 'pin|<url>|<sha256>' row in Standin-Rows"
URL="$(echo "$PIN" | cut -d'|' -f2)"; SHA="$(echo "$PIN" | cut -d'|' -f3 | tr 'A-F' 'a-f')"; ENTRY="$(echo "$PIN" | cut -d'|' -f4)"
case "$URL" in https://*) ;; file://*) [ "${PIN_ALLOW_FILE:-0}" = 1 ] || refuse "only https URLs";; *) refuse "only https URLs";; esac
echo "$SHA" | grep -Eq '^[0-9a-f]{64}$' || refuse "the sha256 must be 64 hex digits"
case "$ENTRY" in ""|*[!A-Za-z0-9._/-]*|/*|*..*) [ -z "$ENTRY" ] || refuse "bad entry script name"; ENTRY=run.sh;; esac
PKG="$KD/pkg"; rm -rf "$PKG"; mkdir -p "$PKG"
NAME="$(basename "${URL%%\?*}")"; F="$KD/$NAME"
curl -fsSL --retry 4 --max-filesize $((64 << 20)) "$URL" -o "$F" || refuse "download failed: $URL"
GOT="$(sha256sum "$F" | cut -d' ' -f1)"
[ "$GOT" = "$SHA" ] || refuse "sha256 mismatch: got $GOT, pinned $SHA"
echo "pinned kit: $NAME, sha256 ok ($GOT)"
case "$NAME" in
  *.tar.gz|*.tgz) tar -xzf "$F" -C "$PKG" || refuse "could not unpack $NAME";;
  *.zip) (command -v unzip > /dev/null || apt-get install -y -qq unzip > /dev/null 2>&1); unzip -q "$F" -d "$PKG" || refuse "could not unpack $NAME";;
  *.sh) cp "$F" "$PKG/$NAME"; [ "$ENTRY" = run.sh ] && ENTRY="$NAME";;
  *) refuse "unknown package type: $NAME (.tar.gz, .tgz, .zip or .sh)";;
esac
# a package unpacked into one top folder runs from that folder
[ -f "$PKG/$ENTRY" ] || { d="$(find "$PKG" -mindepth 1 -maxdepth 1 -type d | head -1)"; [ -n "$d" ] && [ -f "$d/$ENTRY" ] && PKG="$d"; }
[ -f "$PKG/$ENTRY" ] || refuse "no $ENTRY in the package"
phase pin-run
( cd "$PKG" && OUT="$OUT" PIN_ROWS="$REST" PIN_SHA256="$SHA" LAMPLIGHT_REF="${LAMPLIGHT_REF:-}" REPO="${REPO:-MouseWurX/Lamplight}" \
  CAP_MIN="${CAP_MIN:-}" STANDIN_FREE_MIB="${STANDIN_FREE_MIB:-15360}" bash "./$ENTRY" ); rc=$?
[ -s "$OUT/summary.txt" ] || echo "CHECK - the pinned kit ($NAME) wrote no summary.txt (exit $rc)" > "$OUT/summary.txt"
[ -s "$OUT/summary.json" ] || echo "{\"kit\": \"pinned\", \"package\": \"$NAME\", \"sha256\": \"$SHA\", \"exit\": $rc}" > "$OUT/summary.json"
phase pin-done
exit $rc
