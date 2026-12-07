#!/bin/bash
# Lamplight 0293 cloud check (one NVIDIA pod): build CUDA, run tests/kv-tiers-qsa.py on the card, then a short real
# Qwen 4 35B-A3B UD-Q4_K_XL run at 256K and 1M: flat q4_0 against Progressive Memory, card memory, same words, speed.
# Results: /workspace/out (summary.txt first line PASS/CHECK), served on port 8000. Writes /workspace/out/DONE at the end.
#   pod start: curl -fsSL <raw url of this file> -o /start.sh && bash /start.sh   (never curl | bash)
set -u
OUT=/workspace/out; mkdir -p $OUT; cd /workspace
(cd $OUT && nohup python3 -m http.server 8000 >/dev/null 2>&1 &)
exec > >(tee -a $OUT/log.txt) 2>&1
BRANCH=${LAMPLIGHT_BRANCH:-claude/project-thread-7z6oef}
ARCH=${CUDA_ARCH:-120}
echo "start $(date -u) branch $BRANCH arch $ARCH"; nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq git python3-pip >/dev/null 2>&1
pip install -q cmake numpy requests huggingface_hub hf_transfer >/dev/null 2>&1
git clone -q --depth 1 -b $BRANCH https://github.com/MouseWurX/Lamplight.git src || { echo CLONE FAILED; touch $OUT/DONE; exit 1; }
cd src
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_TYPE=Release > $OUT/cmake.txt 2>&1
cmake --build build -j$(nproc) --target llama-perplexity llama-completion test-llama-archs > $OUT/build.txt 2>&1 || { echo BUILD FAILED; tail -30 $OUT/build.txt; touch $OUT/DONE; exit 1; }
# llama-server (the test's MTP part) needs the web UI's assets, which a fresh clone may fail to fetch: try, don't stop
cmake --build build -j$(nproc) --target llama-server > $OUT/build-server.txt 2>&1 || echo "llama-server not built (UI assets); the test skips its MTP part"
echo "built $(date -u)"
# 1) the tiny-brain test, now on the card
python3 lamplight/tests/kv-tiers-qsa.py $PWD /workspace/tiny > $OUT/tiny-test.txt 2>&1; echo "tiny test rc=$?"; tail -3 $OUT/tiny-test.txt
# 2) the real brain
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - <<'PY' > $OUT/model.txt 2>&1
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
cands = [m.id for m in api.list_models(author='unsloth', search='Qwen4-35B', limit=50) if 'GGUF' in m.id]
print('repos', cands)
for rid in cands:
    files = [f for f in api.list_repo_files(rid) if f.endswith('.gguf') and 'UD-Q4_K_XL' in f and 'mmproj' not in f.lower()]
    if files:
        p = hf_hub_download(rid, sorted(files)[0], local_dir='/workspace/model')
        print('MODEL', p); break
PY
MODEL=$(grep -oP '^MODEL \K.*' $OUT/model.txt); echo "model: $MODEL"
[ -f "$MODEL" ] || { echo "MODEL NOT FOUND"; cat $OUT/model.txt; echo CHECK > $OUT/summary.txt; touch $OUT/DONE; exit 1; }
cat README.md lamplight/PATCHES.md lamplight/ENGINE-MAP.md | head -c 100000 > /workspace/prompt.txt
printf '\n\nIn one paragraph, what is Progressive Memory and which patch added it?\n' >> /workspace/prompt.txt
row() { # name ctx ctk tiers idx
  local name=$1 ctx=$2 ctk=$3 tiers=$4 idx=$5
  ( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $OUT/smi-$name.txt ) & local smi=$!
  env LLAMA_KV_TIERS="$tiers" LLAMA_KV_IDX_TYPE="$idx" ./build/bin/llama-completion -m "$MODEL" -f /workspace/prompt.txt -n 192 \
    -c $ctx -fa on -ctk $ctk -ctv $ctk -no-cnv --temp 0 -s 1 -lv 4 > $OUT/out-$name.txt 2> $OUT/err-$name.txt
  local rc=$?; kill $smi 2>/dev/null
  local peak=$(sort -n $OUT/smi-$name.txt | tail -1)
  local kv=$(grep -oE 'CUDA0 KV buffer size = +[0-9.]+ MiB' $OUT/err-$name.txt | grep -oE '[0-9.]+ MiB' | awk '{s+=$1} END {printf "%.0f", s}')
  local cb=$(grep -oE 'CUDA0 compute buffer size = +[0-9.]+ MiB' $OUT/err-$name.txt | tail -1 | grep -oE '[0-9.]+')
  local rd=$(grep -oE 'prompt eval time .*\( *[0-9.]+ ms per token, +[0-9.]+ tokens per second' $OUT/err-$name.txt | grep -oE '[0-9.]+ tokens per second' | grep -oE '^[0-9.]+')
  local wr=$(grep -oE ' eval time .*runs .*\( *[0-9.]+ ms per token, +[0-9.]+ tokens per second' $OUT/err-$name.txt | grep -v prompt | grep -oE '[0-9.]+ tokens per second' | grep -oE '^[0-9.]+')
  echo "$name rc=$rc kv_mib=$kv compute_mib=$cb card_peak_mib=$peak read_tps=$rd write_tps=$wr" | tee -a $OUT/rows.txt
}
same() { cmp -s $OUT/out-$1.txt $OUT/out-$2.txt && echo yes || echo no; }
for ctx in 262144 1048576; do
  k=$((ctx/1024))K
  row flat-$k $ctx q4_0 "" ""
  row t8-$k $ctx q4_0 "q8_0:8192" ""                                   # 8-bit ring over q4_0 (no Turbo needed)
  row turbo-$k $ctx q3_0 "q8_0:8192,q4_0:65536" "q8_0"                 # Turbo shape: less memory than flat q4_0
  row turbo-small-$k $ctx q3_0 "q8_0:2048,q4_0:8192" "q8_0"            # small rings: the prompt's oldest words from q3_0
  row q3flat-$k $ctx q3_0 "" "q8_0"                                    # q3_0 with no rings, for scale
  for n in t8 turbo turbo-small q3flat; do echo "$n-$k same words as flat q4_0: $(same $n-$k flat-$k)" | tee -a $OUT/rows.txt; done
done
grep -h "Progressive\|QSA\|NOT USED" $OUT/err-*.txt | sed 's/^[0-9.]* [A-Z] //' | sort | uniq -c > $OUT/tier-logs.txt
{ if grep -q "all passed" $OUT/tiny-test.txt && ! grep -q "rc=[1-9]" $OUT/rows.txt; then echo PASS; else echo CHECK; fi
  cat $OUT/gpu.txt; echo "model $MODEL"; echo "tiny test: $(tail -1 $OUT/tiny-test.txt)"; cat $OUT/rows.txt; } > $OUT/summary.txt
echo "done $(date -u)"; touch $OUT/DONE
