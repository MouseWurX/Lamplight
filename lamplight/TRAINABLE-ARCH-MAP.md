# Trainable architecture map

Rule (from the Models project, Dec 7 2026): every architecture Lamplight runs must be fully trainable in the lab,
all experts included. So for each one we need to know how a GGUF maps back to Hugging Face (HF) weights, how its
experts are laid out, which custom parts it has, and whether the trip GGUF to trainable weights and back is lossless.

This page is the answer for Lamplight's own converter (`convert_hf_to_gguf.py`, `conversion/`, `gguf-py/`) and
`src/llama-arch.cpp`. Every verdict here was **measured**, not read off the code: `lamplight/tests/trainable-roundtrip.py`
builds a tiny random model per architecture from transformers' own classes, converts it, and finds every HF value in
the GGUF by its bits. No real weights were read.

Generated files next to this page (re-made by the script, never edited by hand):

- [trainable-arch/ARCHES.md](trainable-arch/ARCHES.md): every GGUF architecture Lamplight runs (177), its verdict,
  experts and custom parts.
- [trainable-arch/NAME-MAPS.md](trainable-arch/NAME-MAPS.md): the GGUF to HF tensor-name map of every architecture
  that converted, with the layout (slice, stack slot, reorder) and transform of each tensor.
- [trainable-arch/RESULTS.tsv](trainable-arch/RESULTS.tsv): one line per HF class tried (174), verdict and note.
- [trainable-arch/MXFP4-REPACK.json](trainable-arch/MXFP4-REPACK.json): the MXFP4 repack check (below).

## How it was checked

For each converter class that transformers 5.26 can build (173, plus the Gemma 4 MoE variant):

1. A tiny model (64 wide, 2 to 12 layers so every layer type appears, 8 experts) is made from the real transformers
   config class and saved with `save_pretrained`, the way a trainer saves it. Parts transformers does not build but
   releases ship are added by hand in the release layout: the MTP heads of Qwen 3.5 / 3.6, Qwen3-Next, Qwen 4,
   GLM-4.5 and DeepSeek V3.
2. **f32 run:** every weight element gets a value no other element has. The model is converted with
   `--outtype f32` (tokenizer stubbed; vision and audio towers also with `--mmproj`). Each HF element is then found
   in the GGUF by its exact bits, or through the converter's elementwise transforms (`x+1`, `-exp(x)`, ...), which
   gives the exact place of every element and the inverse of every transform.
3. **bf16 run:** a second model with ordinary bf16 weights (magnitudes from 2^-20 to 2) is converted with
   `--outtype bf16`, the path real releases take, and every HF tensor is rebuilt from the GGUF with the map from step
   2 and compared bit for bit.
4. The MXFP4 repacks (gpt-oss, DeepSeek V4 / V4.1 experts) are checked to be pure bit permutations: each of the 136
   input bits, set alone, lands on exactly one output bit and never the same one twice. Both are (`MXFP4-REPACK.json`).

Run on Dec 7 2026 in the cloud container (4 cores, CPU only, about 10 minutes for everything).

## Verdicts

| Verdict | Meaning |
|---|---|
| LOSSLESS | Every HF weight comes back bit for bit, in f32 and in bf16. |
| LOSSLESS-BF16 | A transform rounds in f32, but every bf16 source comes back bit for bit. |
| NEAR-EXACT | Same function, same weights, except entries smaller than about 2^-16 that pass through `x+1` or `-exp(x)`: those come back off by at most 6e-8. Details below. |
| NEAR-EXACT-GATES | Ergo only (0312): every tensor bit for bit except the residual gates, which the converter merges into the post norms; they come back through `ergo_gate_inverse` (bf16 run within 2.5e-6; see "Ergo" below). |
| TEXT-LOSSLESS / TEXT-NEAR-EXACT | The language model is as above; the vision or audio tower is not carried (see "Vision and audio"). |
| CHECK | Some weights are not in the GGUF at all (named in the note). |
| UNPROVEN | No tiny model could be made or converted here (transformers has no class, or the test's tiny config was refused). Unproven in our lab, as we have yet to test. |
| NO CONVERTER | Lamplight has no HF to GGUF converter for it: its GGUFs come from someone else's tool. |

Count over the 177 GGUF architectures of Dec 7: 54 LOSSLESS, 1 LOSSLESS-BF16, 12 NEAR-EXACT, 3 TEXT-only, 96 UNPROVEN
(62 of them have no transformers class), 11 NO CONVERTER. Added since: `ergo` (Dec 8, 0312), NEAR-EXACT-GATES; `dory2` (Dec 24, 0489), NEAR-EXACT; `hy_v4_flash` (Dec 24, 0490), NEAR-EXACT. No trunk expert is lost in any architecture that
converted (DeepSeek V3's MTP layer, experts included, is the one dropped block; see flags).

## The lab's architectures

| GGUF arch | What | Verdict | Experts in the GGUF | Custom parts |
|---|---|---|---|---|
| `qwen4exp` | Qwen 4 dense and MoE, Qwen4-Exp (Qwen3.8-Flash-Next), text and vision | NEAR-EXACT, MTP included | One HF tensor per expert, stacked into `ffn_{gate,up,down}_exps` (expert e = slot e); shared expert `*_shexp` + `ffn_gate_inp_shexp` | Gated delta-net (linear attention), QSA indexer, hyper-connections, PLE n-gram table, MTP head |
| `qwen35` | Qwen 3.5 / 3.6 dense, text and vision | NEAR-EXACT, MTP included | dense | Gated delta-net, MTP head |
| `qwen35moe` | Qwen 3.5 / 3.6 MoE, text and vision | NEAR-EXACT, MTP included | as `qwen4exp` | Gated delta-net, MTP head |
| `qwen3next` | Qwen3-Next | NEAR-EXACT, MTP included | as `qwen4exp` | Gated delta-net (`in_proj_qkvz` split into `attn_qkv` + `attn_gate`), MTP head |
| `gpt-oss` | gpt-oss | LOSSLESS (bf16 experts); MXFP4 repack is a bit permutation | HF fused `gate_up_proj [E, H, 2I]`: even columns are `ffn_gate_exps`, odd ones `ffn_up_exps`; `down_proj` transposed into `ffn_down_exps` | Attention sinks, sliding window |
| `gemma4` | Gemma 4, dense and MoE | LOSSLESS (text); its vision tower not tested (the default config has none) | MoE: fused `gate_up_proj` kept fused as `ffn_gate_up_exps`; router scales `ffn_gate_inp.scale`, `ffn_down_exps.scale` | Per-layer embeddings |
| `glm4moe` | GLM-4.5 / 4.6 | LOSSLESS, NextN head included | as `qwen4exp` | NextN (MTP) layer |
| `deepseek2` | DeepSeek V2 / V3, GLM-4.7 Flash | LOSSLESS trunk; **V3's MTP layer is dropped** | as `qwen4exp`; MLA `kv_b_proj` split into `attn_k_b` (per head, transposed) and `attn_v_b` | MLA |
| `deepseek4`, `deepseek41` | DeepSeek V4 / V4.1 | UNPROVEN (see flags) | MXFP4, repacked bit for bit | Hash routing (`tid2eid`), hyper-connections, sparse-attention indexer, Engram n-gram tables (V4.1), sinks |
| `inkling2`, `inkling2_loop` | Inkling 2, Inkling 2 Mini | NO CONVERTER | (transformers config: 384 or 128 routed experts, 8 used) | Short convolutions, relative-position bias, looped layers (Mini) |
| `ergo` | Amazon Ergo and cut Ergo (0312, Dec 8) | NEAR-EXACT-GATES | HF stacks experts `feed_forward.{up,down}_proj [E, in, out]`, stored transposed in `ffn_{up,down}_exps`; per-expert output norms `ffn_post_exp_norm [n_embd, E]`; router `gate_kernel` transposed into `ffn_gate_inp`, `router_bias` into `exp_probs_b`; shared expert `*_shexp` + `ffn_post_shexp_norm`. A cut Ergo stores only its kept experts, E per layer (`ergo.expert_count` array) | Residual gates (merged), per-expert output norm, global no-RoPE layers |
| `dory2` | NVIDIA Dory 2.0, looped (0487, Dec 24) | NEAR-EXACT | dense; one set of weights for all loops | `ssm_a` = `-exp(A_log)`; gated delta product with 3 steps a word; loop conditioning (`loop_*`, `state_update`). No transformers class: checked on the real release against NVIDIA's GGUF, no training run (unproven in our lab, as we have yet to test) |
| `hy_v4_flash` | Tencent Hy4 flash and Hy4.1 flash (0490, Dec 24) | NEAR-EXACT | 512 stacked experts in a latent width + a shared one, none lost | experts' gate and up are one HF tensor (split); keys and values split by head; Engram: every layer's table joined into `per_layer_token_embd`, the key and query norms kept only as their product (same results, not the same two rows back); DFly layers in a file of their own (`--dfly`, 0492). No transformers class, no training run (unproven in our lab, as we have yet to test) |
| `nemochonk` | Mistral 5 Nano / Flash (0349, Dec 20) | UNPROVEN (Mistral's native files only, no transformers class) | `layers.N.experts` MXFP4 stacked into `ffn_{up,down}_exps` (no gate); latent `routed_expert_{down,up}_proj`; shared `shared_experts.w1/w2`; router `router_biases` | Gated DeltaProduct (3 Householder steps), sparse-attention indexer, 3-stream wide residual (`hc_*`), shortcut MoE, MTP sidecar, Pixtral vision |
| `raon1`, `raon1nano` | KRAFTON Raon-1 mini, nano | UNPROVEN (no transformers class) | | Linear attention, hyper-connections, MTP (nano) |

### Qwen 4 / Qwen4-Exp in detail (`qwen4exp`)

The converter changes more here than anywhere else; each change is a fixed slice, concatenation or permutation, so
each one inverts (all measured, rows in NAME-MAPS.md under `Qwen4MoeForConditionalGeneration`):

- **Merged weights** (one matmul at run time): `attn_hyper_connection.input_mix_weight_down` + `block_inject_weight`
  become `hc_attn_down_inject` (`input_mix_weight_down` first, `block_inject_weight` after it), the same for
  `mlp_hyper_connection` (`hc_ffn_down_inject`); on delta-net
  layers `in_proj_qkv` + `in_proj_z` become `attn_qkv_gate` and `in_proj_b` + `in_proj_a` become `ssm_beta_alpha`.
- **Delta-net value-head order:** `in_proj_qkv`, `in_proj_z`, `conv1d`, `dt_bias`, `A_log`, `out_proj` are reordered
  from HF's grouped head order to ggml's tiled order (`_LinearAttentionVReorderBase`). `A_log` is stored as
  `ssm_a = -exp(A_log)`.
- **QSA indexer:** `indexer.index_qk_proj` is split into `indexer.q_proj` / `indexer.k_proj` (rows
  `[0:indexer_n_heads*indexer_head_dim]`, then the rest);
  its two norms get `+1`.
- **Zero-centred norms** (`q_norm`, `k_norm`, `hc_norm`, PLE norms, MTP norms) are stored as `1 + gamma`.
- **PLE n-gram table:** the `ngram_embedding.shard_{S}` tensors are concatenated by row in shard order into one
  `per_layer_token_embd.weight`; split it back by the shard row counts. Its int64 hash constants
  (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) are GGUF metadata, read exactly
  (`ple_layer_multipliers`, `ple_head_offsets`, `ple_head_vocab_sizes`): they are not trained.
- **MTP head** (`mtp.*`, one QSA block after the trunk): its layer becomes `blk.{n_layer}`; `fc_embedding` and
  `fc_hidden` are joined into `nextn.eh_proj` (`[fc_embedding | fc_hidden]`); `pre_fc_norm_hidden` (width
  hc*H) is `nextn.hnorm`; `mtp.hyper_connection_mixer.*` is `nextn.hc_head_*`.

## Near-exact: the two transforms

Two converter steps store a function of the weight instead of the weight. Both give the model the same numbers it
had (the runtime and HF both compute `1 + gamma` and `-exp(A_log)`), but the trained parameter itself does not always
come back bit for bit:

- **`1 + gamma` norms** (Qwen 3.5 / 3.6 / Next / 4, Gemma 1 to 3, Qwen 4's indexer and hyper-connection norms):
  stored in F32. A bf16 gamma comes back exact when `|gamma| >= 2^-16`; smaller ones are off by at most 6e-8.
- **`A = -exp(A_log)`** (every gated delta-net and Mamba layer): `log(-A)` comes back within one f32 step; bf16 exact
  except entries below about 2^-16, again off by at most 6e-8.

For bit-exact training state, Forge keeps the source checkpoint's own values of those few tensors (norm gammas and
`A_log`, under 0.1% of the weights) next to the GGUF, or rebuilds them from the GGUF and accepts the 6e-8. A converter
option that stores them raw is possible but would need an engine change in every graph that reads them; not done.

## Ergo (0312)

Measured Dec 8 with transformers 5.27's ErgoForCausalLM (`trainable-roundtrip.py ErgoForCausalLM`, and
`lamplight/tests/ergo-hf-match.py` for cut brains).

- **Residual gates.** HF keeps, per layer and branch, a post norm `n` and a gate `w`; the converter stores
  `n * sigmoid(w)` (`post_attention_norm`, `post_ffw_norm`) and `sqrt(1 + sigmoid(w)) * exp(-softplus(w)/2)`
  (`attn_resid_scale`, `ffn_resid_scale`), all F32. With `x = exp(w)` and `r` the stored scale,
  `x = (u + sqrt(u)) / r^2`, `u = 1 - r^2`, then `n = stored_norm * (1 + x) / x` (`ergo_gate_inverse` in both test
  scripts). Not bit for bit: the bf16 run comes back within 2.5e-6; gates far below 0 lose more, because `r` flattens
  toward 1 (about 1e-4 at `w = -4.5`). For bit-exact gates, Forge keeps the checkpoint's own gate and post norm
  tensors (4 vectors of `hidden_size` a layer, about 8 MB for the 1.1T) next to the GGUF.
- **Everything else** is bit for bit, f32 and bf16, experts included.
- **Cut Ergo.** Forge writes a cut checkpoint by storing only the kept experts of each layer (expert tensors,
  `expert_output_norm.scale`, `gate_kernel` columns, `router_bias`), in kept order, and either sets
  `num_experts_per_layer` in config.json (one per layer, dense layers 0) or leaves it out (the converter then reads the
  counts from the tensors). The GGUF holds the same tensors, so it maps back the same way; stock transformers can't
  load a cut checkpoint (one `num_experts` for every layer), so training a cut brain needs either Forge's own loader
  or padding each layer back to the largest count with never-picked experts (router bias -1e4 reproduces the cut
  brain's odds exactly, checked in `ergo-hf-match.py`).
- **Cut Nemotron-H MoE (WickTrim on Nemotron-Labs Cascade 3 / Nemotron 3 Nano, 0396).** The same idea: store only the
  kept experts of each layer as `backbone.layers.N.mixer.experts.K.{up,down}_proj.weight`, K = 0..n-1 in kept order,
  with `mixer.gate.weight` rows and `mixer.gate.e_score_correction_bias` cut to match, and either set
  `num_experts_per_layer` in config.json (one per layer, 0 for Mamba and attention layers) or leave it out (the
  converter reads the router rows). Stock transformers loads one `n_routed_experts` for every layer, so to train a
  cut brain pad each layer back with never-picked experts (correction bias -1e4 gives the cut brain's odds exactly:
  the bias only chooses, the weights come from the unbiased sigmoid; checked in `nemotron-cut-hf-match.py`).

## Rules for Forge: load, train, convert back

1. **Save the way transformers saves** (`save_pretrained`). It writes the release layout (one tensor per expert for
   Qwen, GLM, DeepSeek; fused 3-D for gpt-oss and Gemma 4). A raw in-memory state dict of transformers 5 has fused
   experts that the converter refuses for GLM-4.5, Nemotron-H and MiniMax-M2 ("Unprocessed experts").
2. **Keep the release `config.json`.** The converter reads release keys that a config re-saved by transformers 5.26
   lacks or renames: `rotary_pct` (GPT-NeoX, Cohere 2), `n_ctx` (GPT-2), `swa_head_dim` (MiMo-V2), `rotary_dim`
   (MiniMax-M2), `num_hash_layers` (DeepSeek V4), `num_attention_groups` (Step 3.x), `no_rope_layer_indices` (Flint),
   `attn_layer_indices` (Bamba). Copy the original file over the trainer's.
3. **bf16 in, `--outtype bf16` out** is exact. Never `f16` (it rounds). The converter keeps norms and other 1-D
   tensors in F32.
4. **MTP:** Qwen 3.5 / 3.6 / Next / 4 and GLM-4.5 carry it in the main GGUF (proven). A Qwen 3.5 / 3.6 / 4 checkpoint
   that has no `mtp.*` tensors fails to convert unless `--no-mtp` is passed. DeepSeek V3 (`deepseek2`) drops it.
   DeepSeek V3.2 keeps it. DeepSeek V4 writes it only with `--mtp`, to a separate file. DeepSeek V4.1's DSpark is not
   converted at all.
5. **Going back:** every layout in NAME-MAPS.md is a slice, a stack slot, a concatenation, a transpose or a fixed
   permutation (q/k rope order for Llama-style attention; delta-net head order). `trainable-roundtrip.py` derives the
   exact index map per architecture; a Forge GGUF-to-HF writer can use the same method on a tiny twin, or implement
   the inverses named in this page and NAME-MAPS.md.
6. **Not weights, nothing to train:** the 1-bit draft head (patch 0225) is made from `output.weight` at load;
   n-gram drafting (`ngram-mod`) learns from the chat; Engram and PLE hash constants are metadata; `rope_freqs` is
   computed by the converter.

## Vision and audio

Proven with the mmproj file too: Qwen 3.5 / 3.6, Qwen 4, Qwen3-VL (dense and MoE), GLM-4V (dense and MoE), GLM-OCR,
MiniCPM-OCR. The text model is proven but the tower is not carried for Qwen2-VL, Qwen2.5-VL, Gemma 3, Llama 4,
Mistral 3, Llava, Voxtral, Qwen2-Audio, AudioFlamingo 3, Exaone 4.5, LFM3-VL, Qwen3-ASR, PaddleOCR-VL, Janus: the
mmproj converter does not know the tower names transformers 5.26 saves (for example
`vision_tower.embeddings.patch_embedding.bias`). Keep the release's tower files, or map the names, before converting.

Muse Glimmer 1.0 and 1.5 (0352, Dec 20): the tower is now carried too. The converter used to sum the two temporal
slabs of the patch kernel into one (lossy, so ARCHES.md still says TEXT-NEAR-EXACT for `muse-glimmer`); it now writes
both, `v.patch_embd.weight` (frame 0) and `v.patch_embd.weight.1` (frame 1), so HF `patch_embedding.weight` is
`stack([w0, w1], dim=1)` back in its (n_embd, pt, 3, ps, ps) layout. Measured with the variant
`MuseGlimmerForConditionalGeneration@1.5` (transformers 5.27, its vision config given 1.5's `use_ij_pos_encoding` and
`video_compression_ratio` = 4): NEAR-EXACT, text and tower, 16 bf16 tensors off by rounding as before. The 1.0 and 1.5
text models are the same arch and map. Q/K of the tower keep their rope un-permute (`_unpermute_for_rope`, its own
inverse is the HF permute). The generated tables pick this up at the next `--all` re-run.

## Flags: what cannot round-trip today, and what it needs

| Architecture | Problem | What's needed |
|---|---|---|
| Inkling 2, Inkling 2 Mini | No HF to GGUF converter in Lamplight; the GGUFs we run are Unsloth's Mainline layout. Round trip unproven. | A converter (port upstream llama.cpp's when it has one, or write one from transformers' `Inkling2*` classes, which exist in 5.26), then run this test. |
| DeepSeek V4, V4.1 | Quantized-only releases: FP8 linears (dequantized to BF16 exactly, but the block scales are dropped) and MXFP4 experts (repacked bit for bit). No higher-precision master exists anywhere. The converter takes only the release's own names and dtypes, so the test could not build one. MTP / DSpark not in the main file. | Train from the exact upcast (BF16 linears, MXFP4 experts dequantized to BF16); writing back to MXFP4 re-quantizes, which is lossy by nature. A fixture in the release layout to prove the rest. |
| gpt-oss (release files) | Experts ship MXFP4 only. The bf16 path is proven lossless and the MXFP4 repack is a bit permutation. | Same as above for the experts. |
| DeepSeek V3 | The converter drops the MTP layer (`model.layers.{n_layer}.*`). | Keep the HF MTP layer beside the GGUF, or convert with the V3.2 path, which keeps it. |
| Qwen 4 FP8 releases | The PLE table stays FP8 with its scale when the converter keeps FP8 (lossless against the release); with any other `--outtype` the scale is folded in, which can round. Unproven in our lab, as we have yet to test. | Convert FP8 releases with `--outtype auto`. |
| BERT / RoBERTa / DistilBERT heads | Pooler and masked-LM heads are not in the GGUF; RoBERTa drops position rows 0 and 1 (padding). | Only matters for training those heads. |
| 96 UNPROVEN | Listed in ARCHES.md with the reason. 62 have no transformers class (for example Raon-1, DeepSeek V4.1, Bailing, Kimi K3); the rest refused the test's tiny config or need release-only config keys. | A per-architecture tiny fixture when the lab needs that architecture. |
| `clip`, `gptj`, `nomic-bert`, `nomic-bert-moe`, `jina-bert-v3`, `deepseek2-ocr`, `eagle3`, `mistral4`, `maion-coder` | NO CONVERTER (made by other tools or by another class's arch). | As Inkling. |

## Re-run

```
pip install torch transformers safetensors numpy            # CPU is enough
python3 lamplight/tests/trainable-roundtrip.py --out /tmp/rt                # the lab's set, about 1 minute
python3 lamplight/tests/trainable-roundtrip.py --out /tmp/rt --all -j 4     # every class, about 10 minutes
python3 lamplight/tests/trainable-roundtrip.py --out /tmp/rt --maps lamplight/trainable-arch/NAME-MAPS.md
```

`--maps` also rewrites ARCHES.md and RESULTS.tsv. `--keep` keeps the tiny checkpoints and GGUFs.

## Code map

- `lamplight/tests/trainable-roundtrip.py`: `PAIRS` / `ergo_pairs()` / `ergo_gate_inverse()` (0312, two-tensor
  inverses), `shrink()` (tiny configs), `ARCH_CFG` / `ARCH_CFG_POST` (per-arch config
  fixes; `_muse_glimmer_15` / `_muse_glimmer_15_post` make the Glimmer 1.5 variant, 0352), `ARCH_EXTRA` (MTP layers transformers does not build), `build_fixture()`, `convert()` (Lamplight's
  converter in a child process, tokenizer stubbed), `analyse()` (bit matching, two passes), `rebuild_check()` (bf16
  rebuild), `check_mxfp4()`, `write_maps()`, `write_arch_table()`.
- Converter parts the verdicts depend on: `conversion/qwen4exp.py` (`modify_tensors`, `_SHARED_INPUT_MERGES`,
  `_place_ple_shard`, `_read_hash_constants`), `conversion/qwen.py` (`_QwenMtpMixin`, `_LinearAttentionVReorderBase`),
  `conversion/gpt_oss.py` (`transform_nibble_layout`), `conversion/base.py` (`repack_mxfp4_blocks`, `prepare_tensors`),
  `conversion/deepseek.py` (V3 `skip_mtp`, V4 `filter_tensors`), `conversion/deepseek41.py` (Engram, FP8),
  `conversion/muse_glimmer.py` (`MuseGlimmerVisionModel.modify_tensors`: the two patch slabs, 0352),
  `gguf-py/gguf/constants.py` (`MODEL_TENSORS`), `gguf-py/gguf/tensor_mapping.py`, `src/llama-arch.cpp`
  (`LLM_ARCH_NAMES`, tensor names), `src/models/qwen4exp.cpp` (MTP tensor shapes).
