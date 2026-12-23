#!/usr/bin/env bash
# Lamplight stand-in: make the old and the new Qwen 4 35B-A3B MTP heads into MTP-only GGUF files, quantized to the same
# tensor types as the head inside the shipped GGUF (Q4M), so a row can draft with either through -md.
# Usage: q4-heads.sh <work dir> <out dir> <kit dir> <shipped GGUF folder (its first.txt names the first part)>. Needs LAMPLIGHT_REF (and REPO).
# Writes <work>/q4heads/{old,new}.gguf, logs <out>/q4heads.log, the checks <out>/q4heads-check.txt.
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
W=$1; OUT=$2; KIT=$3; Q4D=$4; H="$W/q4heads"; mkdir -p "$H"
exec >> "$OUT/q4heads.log" 2>&1
echo "q4heads start $(date -u +%T)"
CHK="$OUT/q4heads-check.txt"
# the converter and llama-quantize come from this same commit (a source tree of its own: the pod may use GitHub's builds)
S="$H/src"
if [ ! -d "$S/.git" ]; then
  mkdir -p "$S" && git -C "$S" init -q && git -C "$S" fetch -q --depth 1 "https://github.com/${REPO:-MouseWurX/Lamplight}" "${LAMPLIGHT_REF:?}" &&
    git -C "$S" checkout -q FETCH_HEAD || { echo "q4heads: checkout failed" | tee -a "$CHK"; exit 1; }
fi
( cmake -S "$(code_dir "$S")" -B "$H/bq" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF > "$OUT/q4h-cmake-q.log" 2>&1 &&
  cmake --build "$H/bq" -j4 --target llama-quantize > "$OUT/q4h-build-q.log" 2>&1 ) & bq=$!
python3 -m venv "$H/venv" && "$H/venv/bin/pip" install -q -r "$(code_dir "$S")/requirements/requirements-convert_hf_to_gguf.txt" > "$OUT/q4h-pip.log" 2>&1 \
  || echo "pip failed (see q4heads pip.log)"
PY="$H/venv/bin/python"
# fetch both uploads (streams only the shards that hold the head or changed) and check the main model is unchanged
python3 -I "$KIT/q4-heads.py" "$H/hf" "$CHK" || { echo "q4heads: fetch failed" | tee -a "$CHK"; exit 1; }
conv() { # tag
  ( cd "$(code_dir "$S")" && PYTHONPATH="$(code_dir "$S")/gguf-py" "$PY" convert_hf_to_gguf.py "$H/hf/$1" --mtp --outtype bf16 --outfile "$H/$1-bf16.gguf" ) > "$OUT/q4h-convert-$1.log" 2>&1
}
for tag in new old; do
  if ! conv $tag; then
    echo "convert $tag failed with the pinned transformers, retrying with the newest" >> "$CHK"
    "$H/venv/bin/pip" install -q -U transformers >> "$OUT/q4h-pip.log" 2>&1; conv $tag || { echo "q4heads: convert $tag FAILED:"; tail -15 "$OUT/q4h-convert-$tag.log"; } | tee -a "$CHK"
  fi
done
# the shipped head's tensor types as a llama-quantize type file (the shipped GGUF downloads beside this; wait for it)
for i in $(seq 1 240); do [ -s "$Q4D/first.txt" ] && break; sleep 10; done
Q4M=$(cat "$Q4D/first.txt" 2>/dev/null); [ -s "$Q4M" ] || echo "no shipped GGUF: the heads keep the converter's types" >> "$CHK"
PYTHONPATH="$(code_dir "$S")/gguf-py" "$PY" - "$Q4M" "$H/new-bf16.gguf" "$H/types.txt" >> "$CHK" 2>&1 <<'PY'
import glob, os, re, sys
from gguf import GGUFReader
first, mine, out = sys.argv[1:4]
parts = sorted(glob.glob(re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-*-of-\1.gguf", first))) or [first]
shipped = {}
for p in parts:
    for t in GGUFReader(p).tensors: shipped[t.name] = t.tensor_type.name
names = [t.name for t in GGUFReader(mine).tensors]
miss = [n for n in names if n not in shipped]
with open(out, "w") as f:
    for n in names:
        if n in shipped and shipped[n] not in ("F32", "F16", "BF16"):
            f.write(f"^{re.escape(n)}$={shipped[n].lower()}\n")
print("shipped head types:", ", ".join(f"{n}={shipped.get(n, '?')}" for n in names if n.startswith("blk.")))
print("token_embd/output:", shipped.get("token_embd.weight"), shipped.get("output.weight", "(tied)"))
if miss: print("in our MTP file but not in the shipped file:", ", ".join(miss))
PY
wait $bq || { echo "llama-quantize build failed"; tail -10 "$OUT/q4h-build-q.log"; } | tee -a "$CHK"
Q="$H/bq/bin/llama-quantize"
for tag in new old; do
  [ -s "$H/$tag-bf16.gguf" ] || continue
  if [ -x "$Q" ] && "$Q" --tensor-type-file "$H/types.txt" "$H/$tag-bf16.gguf" "$H/$tag.gguf" Q8_0 > "$OUT/q4h-quantize-$tag.log" 2>&1; then
    echo "$tag head: quantized to the shipped types ($(du -h "$H/$tag.gguf" | cut -f1))" >> "$CHK"
  else
    echo "$tag head: llama-quantize to the shipped types failed (tail below), using Q8_0 from the converter" >> "$CHK"; tail -5 "$OUT/q4h-quantize-$tag.log" >> "$CHK"
    ( cd "$(code_dir "$S")" && PYTHONPATH="$(code_dir "$S")/gguf-py" "$PY" convert_hf_to_gguf.py "$H/hf/$tag" --mtp --outtype q8_0 --outfile "$H/$tag.gguf" ) >> "$OUT/q4h-convert-$tag.log" 2>&1 || true
  fi
  rm -f "$H/hf/$tag/model-mtp.safetensors"; [ "$tag" = old ] && rm -f "$H/old-bf16.gguf"
done
# what each file holds, types side by side (shipped / old / new)
PYTHONPATH="$(code_dir "$S")/gguf-py" "$PY" - "$H/old.gguf" "$H/new.gguf" >> "$CHK" 2>&1 <<'PY'
import sys
from gguf import GGUFReader
r = [{t.name: t.tensor_type.name for t in GGUFReader(p).tensors} for p in sys.argv[1:3]]
odd = [n for n in r[1] if r[0].get(n) != r[1][n]]
print(f"old/new MTP files: {len(r[0])}/{len(r[1])} tensors; type differences: {odd or 'none'}")
PY
ls -l "$H"/*.gguf >> "$CHK" 2>&1
rm -f "$H"/*-bf16.gguf
echo "q4heads done $(date -u +%T)"; touch "$H/READY"
