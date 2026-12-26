#!/bin/bash
# Lamplight 0543 cloud check (was 0293 on its work branch) (one NVIDIA pod): build CUDA, run tests/kv-tiers-qsa.py on the card, then a short real
# Qwen 4 35B-A3B UD-Q4_K_XL run at 256K and 1M: flat q4_0 against Progressive Memory, card memory, same words, speed.
# Results: /workspace/out (summary.txt first line PASS/CHECK), served on port 8000. Writes /workspace/out/DONE at the end.
#   pod start: curl -fsSL <raw url of this file> -o /start.sh && bash /start.sh   (never curl | bash)
#   or from a stand-in task with STANDIN=1 (no own web server; the commit
#   LAMPLIGHT_REF, STATUS lines and the summary so far after every step, which the laptop dispatcher pushes live).
set -u
OUT=${OUT:-/workspace/out}; mkdir -p $OUT; cd /workspace
[ -n "${STANDIN:-}" ] || (cd $OUT && nohup python3 -m http.server 8000 >/dev/null 2>&1 &)
exec > >(tee -a $OUT/log.txt) 2>&1
BRANCH=${LAMPLIGHT_BRANCH:-lamplight}
ARCH=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")}
case "$ARCH" in ""|*[!0-9]*) ARCH=120;; esac
mark_done() { [ -n "${STANDIN:-}" ] || touch $OUT/DONE; }   # the stand-in writes DONE itself, after packing the logs
phase() { echo "$1 $(date -u +%T)" >> $OUT/STATUS; }
live() { { echo "RUNNING (so far: $1)"; cat $OUT/gpu.txt 2>/dev/null; [ -f $OUT/tiny-test.txt ] && echo "tiny test: $(tail -1 $OUT/tiny-test.txt)"; cat $OUT/rows.txt 2>/dev/null; } > $OUT/summary.part && mv $OUT/summary.part $OUT/summary.txt; }
fail() { echo "CHECK - $1" > $OUT/summary.txt; cat $OUT/gpu.txt >> $OUT/summary.txt 2>/dev/null; phase "failed: $1"; mark_done; exit 1; }
phase "kv-tiers-qsa setup"
echo "start $(date -u) branch $BRANCH arch $ARCH"; nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq git python3-pip cmake ninja-build >/dev/null 2>&1
# Ubuntu 24.04 (the stand-in image) refuses a plain pip install into the system Python
pip install -q numpy pyyaml tqdm requests huggingface_hub hf_transfer >/dev/null 2>&1 || pip install -q --break-system-packages numpy pyyaml tqdm requests huggingface_hub hf_transfer > $OUT/pip.txt 2>&1
if [ -n "${LAMPLIGHT_REF:-}" ]; then
  mkdir -p src && git -C src init -q && git -C src fetch -q --depth 1 https://github.com/${REPO:-MouseWurX/Lamplight} $LAMPLIGHT_REF && git -C src checkout -q FETCH_HEAD || fail "checkout of $LAMPLIGHT_REF"
else git clone -q --depth 1 -b $BRANCH https://github.com/MouseWurX/Lamplight.git src || fail "clone"; fi
cd src; echo "commit $(git rev-parse --short HEAD)" | tee -a $OUT/gpu.txt
# Lamplight 0452: llama.cpp's files live in llama.cpp/ (older commits have them at the top)
CODE=.; [ -f llama.cpp/CMakeLists.txt ] && CODE=llama.cpp
# the model downloads while the build runs (the longest waits)
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - > $OUT/model.txt 2>&1 <<'PY' &
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
cands = [m.id for m in api.list_models(author='unsloth', search='Qwen4-35B', limit=50) if 'GGUF' in m.id]
print('repos', cands)
for rid in cands:
    files = sorted(f for f in api.list_repo_files(rid) if f.endswith('.gguf') and 'UD-Q4_K_XL' in f and 'mmproj' not in f.lower())
    if files:  # a split brain comes in several files: fetch them all, load the first
        paths = [hf_hub_download(rid, f, local_dir='/workspace/model') for f in files]
        print('MODEL', paths[0]); break
PY
DLP=$!
phase "building (CUDA arch $ARCH)"
cmake -S $CODE -B $CODE/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_TYPE=Release > $OUT/cmake.txt 2>&1
cmake --build $CODE/build -j$(nproc) --target llama-perplexity llama-completion test-llama-archs > $OUT/build.txt 2>&1 || { tail -30 $OUT/build.txt; fail "build"; }
# llama-server (the test's MTP part) needs the web UI's assets, which a fresh clone may fail to fetch: try, don't stop
cmake --build $CODE/build -j$(nproc) --target llama-server > $OUT/build-server.txt 2>&1 || echo "llama-server not built (UI assets); the test skips its MTP part"
echo "built $(date -u)"
# 1) the tiny-brain test, now on the card
phase "tiny test"
python3 lamplight/tests/kv-tiers-qsa.py $PWD /workspace/tiny > $OUT/tiny-test.txt 2>&1; echo "tiny test rc=$?"; tail -3 $OUT/tiny-test.txt; live "tiny test"
phase "waiting for the Qwen 4 35B download"
# 2) the real brain
wait $DLP
MODEL=$(grep -oP '^MODEL \K.*' $OUT/model.txt); echo "model: $MODEL"
[ -f "$MODEL" ] || { cat $OUT/model.txt; fail "Qwen 4 35B UD-Q4_K_XL not found on Hugging Face"; }
cat README.md lamplight/PATCHES.md lamplight/ENGINE-MAP.md | head -c 100000 > /workspace/prompt.txt
printf '\n\nIn one paragraph, what is Progressive Memory and which patch added it?\n' >> /workspace/prompt.txt
row() { # name ctx ctk tiers idx
  local name=$1 ctx=$2 ctk=$3 tiers=$4 idx=$5
  phase "row $name"
  ( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $OUT/smi-$name.txt ) & local smi=$!
  env LLAMA_KV_TIERS="$tiers" LLAMA_KV_IDX_TYPE="$idx" $CODE/build/bin/llama-completion -m "$MODEL" -f /workspace/prompt.txt -n 192 \
    -c $ctx -fa on -ctk $ctk -ctv $ctk -no-cnv --temp 0 -s 1 -lv 4 > $OUT/out-$name.txt 2> $OUT/err-$name.txt
  local rc=$?; kill $smi 2>/dev/null
  local peak=$(sort -n $OUT/smi-$name.txt | tail -1)
  local kv=$(grep -oE 'CUDA0 KV buffer size = +[0-9.]+ MiB' $OUT/err-$name.txt | grep -oE '[0-9.]+ MiB' | awk '{s+=$1} END {printf "%.0f", s}')
  local cb=$(grep -oE 'CUDA0 compute buffer size = +[0-9.]+ MiB' $OUT/err-$name.txt | tail -1 | grep -oE '[0-9.]+ MiB' | grep -oE '^[0-9.]+')
  local rd=$(grep -oE 'prompt eval time .*\( *[0-9.]+ ms per token, +[0-9.]+ tokens per second' $OUT/err-$name.txt | grep -oE '[0-9.]+ tokens per second' | grep -oE '^[0-9.]+')
  local wr=$(grep -oE ' eval time .*runs .*\( *[0-9.]+ ms per token, +[0-9.]+ tokens per second' $OUT/err-$name.txt | grep -v prompt | grep -oE '[0-9.]+ tokens per second' | grep -oE '^[0-9.]+')
  echo "$name rc=$rc kv_mib=$kv compute_mib=$cb card_peak_mib=$peak read_tps=$rd write_tps=$wr" | tee -a $OUT/rows.txt; live "row $name"
}
same() { { [ -s $OUT/out-$1.txt ] && [ -s $OUT/out-$2.txt ]; } || { echo "no result"; return; }
  cmp -s $OUT/out-$1.txt $OUT/out-$2.txt && echo yes || echo no; }
for ctx in 262144 1048576; do
  k=$((ctx/1024))K
  row flat-$k $ctx q4_0 "" ""
  row t8-$k $ctx q4_0 "q8_0:8192" ""                                   # 8-bit ring over q4_0 (no Turbo needed)
  # run 2: an 8-bit indexer (2720 MiB at 1M) ate the rings' saving, so the Turbo rows keep the indexer at q4_0 like flat
  row turbo-$k $ctx q3_0 "q8_0:8192,q4_0:65536" "q4_0"                 # Turbo shape: q3_0 main + rings, indexer q4_0
  row turbo-i8-$k $ctx q3_0 "q8_0:8192,q4_0:65536" "q8_0"              # the same with an 8-bit indexer (sharper picks, more memory)
  row turbo-small-$k $ctx q3_0 "q8_0:2048,q4_0:8192" "q4_0"            # small rings: the prompt's oldest words from q3_0
  row q3flat-$k $ctx q3_0 "" "q4_0"                                    # q3_0 with no rings, for scale
  for n in t8 turbo turbo-i8 turbo-small q3flat; do echo "$n-$k same words as flat q4_0: $(same $n-$k flat-$k)" | tee -a $OUT/rows.txt; done
done
grep -h "Progressive\|QSA\|NOT USED" $OUT/err-*.txt | sed 's/^[0-9.]* [A-Z] //' | sort | uniq -c > $OUT/tier-logs.txt
{ if grep -q "all passed" $OUT/tiny-test.txt && ! grep -q "rc=[1-9]" $OUT/rows.txt; then echo PASS; else echo CHECK; fi
  cat $OUT/gpu.txt; echo "model $MODEL"; echo "tiny test: $(tail -1 $OUT/tiny-test.txt)"; cat $OUT/rows.txt; } > $OUT/summary.txt
echo "done $(date -u)"; phase "kv-tiers-qsa done"; mark_done
