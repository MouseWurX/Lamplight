#!/usr/bin/env python3
"""Lamplight 0294 trainable-roundtrip: does a GGUF carry back to trainable HF weights, bit for bit?

For each converter architecture that transformers can build, this script:
  1. builds a tiny random-init HF model from the real transformers config class (dims shrunk,
     every layer type kept, extra checkpoint-only parts such as MTP heads added by hand),
  2. gives every weight element a value no other element has (f32 run),
  3. converts it with Lamplight's own convert_hf_to_gguf.py (--outtype f32, tokenizer stubbed),
  4. finds every HF value in the GGUF by its bits, so each HF element gets an exact GGUF place
     (tensor, offset) or a known elementwise transform (x+1, -exp(x), ...), and checks the inverse,
  5. bf16 run: a second model with plain bf16 random weights is converted with --outtype bf16
     (the path real releases take) and rebuilt from the GGUF with the map learned in step 4;
     every HF tensor must come back bit for bit.

Nothing here reads real weights. Output: one JSON per arch plus a summary TSV in --out.

  python3 lamplight/tests/trainable-roundtrip.py --out /tmp/rt                 # priority set
  python3 lamplight/tests/trainable-roundtrip.py --out /tmp/rt --all -j 4      # every arch transformers knows
  python3 lamplight/tests/trainable-roundtrip.py --out /tmp/rt Qwen3_5MoeForCausalLM GptOssForCausalLM

Needs torch, transformers, safetensors, numpy (CPU only).
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import pkgutil
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

PRIORITY = [
    # Qwen 4 / Qwen3.8-Flash-Next (qwen4exp: QSA indexer, hyper-connections, PLE n-gram table, MTP)
    "Qwen4MoeForCausalLM", "Qwen4ForCausalLM", "Qwen4ExpForCausalLM",
    # Qwen 3.5 / 3.6 dense and MoE, with MTP
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen3NextForCausalLM",
    "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "Qwen2ForCausalLM", "Qwen2MoeForCausalLM",
    "GptOssForCausalLM", "Gemma4ForCausalLM@moe", "LlamaForCausalLM", "MistralForCausalLM", "Gemma3ForCausalLM",
    "Gemma4ForCausalLM", "DeepseekV3ForCausalLM", "DeepseekV4ForCausalLM", "Glm4MoeForCausalLM",
    "GraniteMoeHybridForCausalLM", "NemotronHForCausalLM", "Phi3ForCausalLM", "MiniMaxM2ForCausalLM",
]

# config variants a default config does not build ("Class@variant", see ARCH_CFG)
VARIANTS = ["Gemma4ForCausalLM@moe", "MuseGlimmerForConditionalGeneration@1.5"]

# ---------------------------------------------------------------- tiny configs

SIZES = {
    "vocab_size": 512, "hidden_size": 64, "d_model": 64, "n_embd": 64, "dim": 64,
    "intermediate_size": 96, "ffn_hidden_size": 96, "n_inner": 96, "d_ff": 96,
    "moe_intermediate_size": 32, "shared_expert_intermediate_size": 48, "expert_intermediate_size": 32,
    "head_dim": 16, "num_attention_heads": 4, "n_head": 4, "num_heads": 4,
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "num_experts": 8, "num_local_experts": 8, "n_routed_experts": 8, "moe_num_experts": 8,
    "num_experts_per_tok": 2, "moe_k": 2, "n_group": 2, "topk_group": 1,
    "hc_lowrank": 8, "indexer_head_dim": 16, "indexer_n_heads": 2, "indexer_budget": 8,
    "index_n_heads": 2, "index_head_dim": 16, "index_topk": 8,
    "q_lora_rank": 32, "kv_lora_rank": 16, "qk_rope_head_dim": 8, "qk_nope_head_dim": 16,
    "v_head_dim": 16, "o_lora_rank": 16, "o_groups": 2,
    "split_ngram_parts": 2, "ple_embed_dim": 16, "ngram_vocab_size_base": 300,
    "make_ngram_vocab_size_divisible_by": 4, "heads_per_ngram": 2,
    "sliding_window": 16, "sliding_window_size": 16, "rel_extent": 16, "d_rel": 4,
    "swa_head_dim": 16, "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2,
    "mamba_d_state": 16, "mamba_n_heads": 4, "mamba_head_dim": 16, "ssm_state_size": 16,
    "mamba_d_head": 16, "mamba_n_groups": 1, "state_size": 16, "time_step_rank": 8,
    "hidden_size_per_layer_input": 8, "vocab_size_per_layer_input": 512,
    "max_position_embeddings": 2048, "n_positions": 2048, "global_head_dim": 16,
    "n_heads": 4, "encoder_attention_heads": 4, "decoder_attention_heads": 4, "num_attention_groups": 2,
    # vision / audio towers
    "embed_dim": 64, "out_hidden_size": 64, "depth": 2, "projection_dim": 64, "audio_hidden_size": 64,
    "vision_hidden_size": 64, "text_hidden_size": 64, "condition_dim": 64, "image_size": 64,
    "encoder_layers": 2, "decoder_layers": 2, "num_mel_bins": 16,
}
MIN_KEEP = {"num_key_value_heads": 2, "n_shared_experts": 1, "num_shared_experts": 1,
            "first_k_dense_replace": 1, "num_nextn_predict_layers": 1}
LAYER_LISTS = ("layer_types", "mlp_layer_types", "hybrid_override_pattern", "block_types",
               "layers_block_type", "attn_type_list")


def shrink(d: dict, vocab: int = 512) -> dict:
    """Shrink a config dict in place-ish: dims to tiny sizes, layers to the fewest that keep every type."""
    d = copy.deepcopy(d)
    n_keep = 2
    for key in LAYER_LISTS:
        v = d.get(key)
        if isinstance(v, (list, str)) and len(v) > 0:
            seen, last = set(), 0
            for i, t in enumerate(v):
                if t not in seen:
                    seen.add(t)
                    last = i
            n_keep = max(n_keep, last + 1)
    for key in ("full_attention_interval", "interleave_moe_layer_step", "decoder_sparse_step",
                "first_k_dense_replace", "sliding_window_pattern"):
        if isinstance(d.get(key), int) and d[key] > 0:
            n_keep = max(n_keep, d[key] + 1)
    n_keep = min(n_keep, 12)
    for key in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        if isinstance(d.get(key), int):
            d[key] = min(d[key], n_keep)
    for key in LAYER_LISTS:
        v = d.get(key)
        if isinstance(v, (list, str)) and len(v) > 0:
            d[key] = v[:n_keep]
    for k, v in list(d.items()):
        if isinstance(v, dict):
            d[k] = shrink(v, vocab)
        elif isinstance(v, bool) or not isinstance(v, int):
            continue
        elif k in SIZES and v > SIZES[k]:
            d[k] = SIZES[k]
        elif k in MIN_KEEP:
            d[k] = min(v, MIN_KEEP[k])
        elif k.endswith("token_id") and v >= vocab:
            d[k] = vocab - 1 - (hash(k) % 16)
    if "num_key_value_heads" in d and "num_attention_heads" in d:
        d["num_key_value_heads"] = min(d["num_key_value_heads"], d["num_attention_heads"])
    if isinstance(d.get("eos_token_id"), list):
        d["eos_token_id"] = [x if x < vocab else vocab - 2 for x in d["eos_token_id"]]
    if d.get("unpadded_vocab_size"):
        d["unpadded_vocab_size"] = min(d["unpadded_vocab_size"], vocab - 8)
    # rope sections must fit the tiny rotary width
    hd = d.get("head_dim", 16)
    for rp in (d.get("rope_parameters"), d.get("rope_scaling")):
        if isinstance(rp, dict) and isinstance(rp.get("mrope_section"), list):
            pf = rp.get("partial_rotary_factor", d.get("partial_rotary_factor", 1.0)) or 1.0
            half = max(3, int(hd * pf) // 2)
            sec = rp["mrope_section"]
            tot = sum(sec)
            new = [max(1, s * half // tot) for s in sec]
            new[0] += half - sum(new)
            rp["mrope_section"] = new
    # MLA: one kv head per q head
    if "kv_lora_rank" in d and "num_attention_heads" in d:
        d["num_key_value_heads"] = d["num_attention_heads"]
    # mamba: inner width = expand * hidden
    if "expand" in d and "hidden_size" in d and "intermediate_size" in d:
        d["intermediate_size"] = int(d["expand"] * d["hidden_size"])
    if "expand" in d and "num_heads" in d and "head_dim" in d and "hidden_size" in d:
        d["head_dim"] = max(1, int(d["expand"] * d["hidden_size"]) // d["num_heads"])
    # index lists into a tower's blocks must stay inside it
    depth = d.get("depth") or d.get("num_hidden_layers")
    if isinstance(depth, int):
        for k, v in list(d.items()):
            if (k.endswith(("_indexes", "_indices", "_layer_ids")) and isinstance(v, list) and v
                    and all(isinstance(x, int) for x in v) and k != "ple_layer_ids"):
                d[k] = sorted({min(x, depth - 1) for x in v})
    # mamba heads must tile the inner width
    if "mamba_n_heads" in d and "mamba_d_head" in d and "hidden_size" in d:
        d["mamba_d_head"] = max(1, int(d.get("mamba_expand", 2) * d["hidden_size"]) // d["mamba_n_heads"])
    # per-layer dicts keyed by layer index
    nl = d.get("num_hidden_layers")
    for k, v in list(d.items()):
        if isinstance(v, dict) and nl and v and all(str(x).isdigit() for x in v):
            d[k] = {x: y for x, y in v.items() if int(x) < nl}
    if any(k in d for k in ("ple_layer_ids", "hc_count")) and (d.get("eos_token_id") is None):
        d["eos_token_id"] = vocab - 2
    if isinstance(d.get("ple_layer_ids"), list) and d.get("ple_layer_ids"):
        d["ple_layer_ids"] = [min(i, d.get("num_hidden_layers", 2)) for i in d["ple_layer_ids"]][:1]
    return d


def _set_all(d, key, fn):
    """Set key in d and every nested dict that has it."""
    if key in d:
        d[key] = fn(d[key], d)
    for v in d.values():
        if isinstance(v, dict):
            _set_all(v, key, fn)


# per-arch fixes after the generic shrink (config dict) -------------------------------

def _qwen4_ple(d):
    d["ple_layer_ids"] = [1]
    for k, v in (("indexer_n_heads", 2), ("indexer_kv_heads", 1), ("indexer_head_dim", 16),
                 ("indexer_budget", 8), ("indexer_compress_ratio", 4), ("hc_count", 4), ("hc_lowrank", 8)):
        if d.get(k) is None:
            d[k] = v
    return d


def _mla(d):
    # MLA checkpoints have one kv head per q head
    d["num_key_value_heads"] = d["num_attention_heads"]
    return d


def _dsv4(d):
    d = _mla(d)
    d["num_key_value_heads"] = 1
    return d


def _gemma4(d):
    full = [i for i, t in enumerate(d.get("layer_types", [])) if t == "full_attention"]
    d["per_layer_config"] = {f"{i:02d}": {"head_dim": 32} for i in full}
    return d


def _gemma4_moe(d):
    d = _gemma4(d)
    d.update(enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=32)
    return d


def _muse_glimmer_15(d):
    # fc1 reads the pixel-shuffled rows (vision width x merge^2); keep the tiny tower runnable end to end
    v = d["vision_config"]
    return {**d, "out_hidden_size": v["hidden_size"] * v["merge_size"] ** 2, "projector_hidden_size": 128}


ARCH_CFG = {
    "Gemma4ForCausalLM": _gemma4,
    "Gemma4ForCausalLM@moe": _gemma4_moe,
    "Gemma4ForConditionalGeneration": lambda d: {**d, "text_config": _gemma4(d["text_config"])},
    "Qwen4MoeForCausalLM": _qwen4_ple,
    "Qwen4ExpForCausalLM": _qwen4_ple,
    "Qwen4ForCausalLM": lambda d: d,
    "Qwen4MoeForConditionalGeneration": lambda d: {**d, "text_config": _qwen4_ple(d["text_config"])},
    "Qwen4ExpForConditionalGeneration": lambda d: {**d, "text_config": _qwen4_ple(d["text_config"])},
    "DeepseekV3ForCausalLM": _mla,
    "DeepseekV2ForCausalLM": _mla,
    "DeepseekV4ForCausalLM": _dsv4,
    "MuseGlimmerForConditionalGeneration@1.5": _muse_glimmer_15,
}


def _dsv4_post(c):
    # release config.json names the hash-routed layers by count
    c["num_hash_layers"] = sum(1 for t in c.get("mlp_layer_types", []) if t == "hash_moe")


def _gemma4_post(c):
    plc = c.get("per_layer_config") or (c.get("text_config") or {}).get("per_layer_config") or {}
    for v in plc.values():
        if isinstance(v, dict) and "head_dim" in v:
            c.setdefault("global_head_dim", v["head_dim"])
            break
    c.setdefault("global_head_dim", 32)


def _minimax_post(c):
    c.setdefault("rotary_dim", c.get("head_dim", 16))


def _muse_glimmer_15_post(c):
    # Muse Glimmer 1.5's vision_config keys (transformers 5.27 does not write them yet): row-major ij
    # position encoding and 4x video compression pick the muse-glimmer-1.5 projector (0352)
    c["vision_config"].update(use_ij_pos_encoding=True, video_compression_ratio=4)


ARCH_CFG_POST = {
    "DeepseekV4ForCausalLM": _dsv4_post,
    "Gemma4ForCausalLM": _gemma4_post,
    "Gemma4ForCausalLM@moe": _gemma4_post,
    "Gemma4ForConditionalGeneration": lambda c: _gemma4_post(c["text_config"]),
    "MiniMaxM2ForCausalLM": _minimax_post,
    "MuseGlimmerForConditionalGeneration@1.5": _muse_glimmer_15_post,
}

# extra checkpoint-only tensors that transformers' model does not build (MTP heads) ---

def _mtp_from_layer(sd: dict, layer: int, h: int, extra: dict | None = None) -> dict:
    """An MTP block in the Qwen checkpoint layout: one decoder layer + fc + three norms."""
    import torch
    out = {}
    pre = None
    for k in sd:
        m = re.match(r"^(model\.(?:language_model\.)?)layers\.(\d+)\.(.*)$", k)
        if m and int(m.group(2)) == layer:
            pre = m.group(1)
            out[f"mtp.layers.0.{m.group(3)}"] = sd[k].clone()
    assert pre is not None, f"no layer {layer} to copy for MTP"
    out["mtp.fc.weight"] = torch.randn(h, 2 * h)
    out["mtp.pre_fc_norm_embedding.weight"] = torch.randn(h)
    out["mtp.pre_fc_norm_hidden.weight"] = torch.randn(h)
    out["mtp.norm.weight"] = torch.randn(h)
    if extra:
        out.update(extra)
    return out


def _last_full_layer(cfg: dict) -> int:
    lt = cfg.get("layer_types") or []
    full = [i for i, t in enumerate(lt) if t in ("full_attention", "indexed_attention")]
    return full[-1] if full else cfg["num_hidden_layers"] - 1


def _extra_qwen35(cfg, sd):
    tc = cfg.get("text_config") or cfg
    tc["mtp_num_hidden_layers"] = 1
    return _mtp_from_layer(sd, _last_full_layer(tc), tc["hidden_size"])


def _extra_qwen3next(cfg, sd):
    return _mtp_from_layer(sd, _last_full_layer(cfg), cfg["hidden_size"])


def _extra_qwen4(cfg, sd):
    import torch
    tc = cfg.get("text_config") or cfg
    h, hc = tc["hidden_size"], tc["hc_count"]
    tc["mtp_num_hidden_layers"] = 1
    out = _mtp_from_layer(sd, _last_full_layer(tc), h)
    # Qwen 4's MTP: fc split in two, the hidden norm over all hc streams, a hyper-connection head mixer
    # in place of the final norm (shapes as src/models/qwen4exp.cpp loads them)
    out.pop("mtp.fc.weight")
    out.pop("mtp.norm.weight")
    out["mtp.pre_fc_norm_hidden.weight"] = torch.randn(hc * h)
    out["mtp.fc_embedding.weight"] = torch.randn(h, h)
    out["mtp.fc_hidden.weight"] = torch.randn(h, h)
    for k in [k for k in sd if re.match(r"model\.(?:language_model\.)?hyper_connection_mixer\.", k)]:
        out["mtp.hyper_connection_mixer." + k.split("hyper_connection_mixer.", 1)[1]] = sd[k].clone()
    return out


def _extra_nextn(cfg, sd):
    """DeepSeek V3 / GLM-4.5 style MTP: one more decoder layer at model.layers.{n} with its own eh_proj, norms,
    embedding and head copy (release layout)."""
    import torch
    n, h, v = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["vocab_size"]
    cfg["num_nextn_predict_layers"] = 1
    out = {}
    for k in sd:
        m = re.match(r"^model\.layers\.(\d+)\.(.*)$", k)
        if m and int(m.group(1)) == n - 1:
            out[f"model.layers.{n}.{m.group(2)}"] = sd[k].clone()
    out[f"model.layers.{n}.eh_proj.weight"] = torch.randn(h, 2 * h)
    for nm in ("enorm", "hnorm", "shared_head.norm"):
        out[f"model.layers.{n}.{nm}.weight"] = torch.randn(h)
    out[f"model.layers.{n}.embed_tokens.weight"] = torch.randn(v, h)
    out[f"model.layers.{n}.shared_head.head.weight"] = torch.randn(v, h)
    return out


ARCH_EXTRA = {
    "DeepseekV3ForCausalLM": _extra_nextn,
    "Glm4MoeForCausalLM": _extra_nextn,
    "Qwen3_5ForCausalLM": _extra_qwen35,
    "Qwen3_5MoeForCausalLM": _extra_qwen35,
    "Qwen3NextForCausalLM": _extra_qwen3next,
    "Qwen4MoeForCausalLM": _extra_qwen4,
    "Qwen4ForCausalLM": _extra_qwen4,
    "Qwen4ExpForCausalLM": _extra_qwen4,
    "Qwen3_5ForConditionalGeneration": _extra_qwen35,
    "Qwen3_5MoeForConditionalGeneration": _extra_qwen35,
    "Qwen4ForConditionalGeneration": _extra_qwen4,
    "Qwen4MoeForConditionalGeneration": _extra_qwen4,
    "Qwen4ExpForConditionalGeneration": _extra_qwen4,
}


def build_fixture(arch: str, out: Path, mode: str, seed: int = 1234) -> dict:
    """Write a tiny random HF checkpoint for `arch` into `out`. mode f32: every value unique; bf16: plain bf16."""
    import torch
    import transformers
    from safetensors.torch import save_file

    torch.manual_seed(seed)
    cls = getattr(transformers, arch.split("@")[0])  # "Class@variant" picks a config variant (ARCH_CFG)
    cfg_cls = cls.config_class
    base = cfg_cls().to_dict()
    small = shrink(base)
    if arch in ARCH_CFG:
        small = ARCH_CFG[arch](small)
    small.pop("transformers_version", None)
    small["architectures"] = [arch.split("@")[0]]
    model = None
    for _ in range(4):
        cfg = cfg_cls.from_dict(small)
        try:
            with torch.device("cpu"):
                model = cls(cfg)
            break
        except (ValueError, AssertionError) as e:
            msg = str(e)
            if "num_key_value_heads" in msg and ("match" in msg or "same" in msg):
                _set_all(small, "num_key_value_heads", lambda v, d: d.get("num_attention_heads", v))
            elif "divisible by num_heads" in msg or "must divide" in msg:
                _set_all(small, "num_heads", lambda v, d: 4)
                _set_all(small, "encoder_attention_heads", lambda v, d: 4)
            else:
                raise
    if model is None:
        raise ValueError("config could not be made tiny")
    # save the way a trainer would (transformers writes the release layout, e.g. one tensor per expert)
    import glob
    from safetensors.torch import load_file
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    sd = {}
    for f in sorted(glob.glob(str(out / "*.safetensors"))):
        sd.update(load_file(f))
        os.remove(f)
    for f in glob.glob(str(out / "*.index.json")):
        os.remove(f)
    cfg_dict = json.loads((out / "config.json").read_text())
    cfg_dict["architectures"] = [arch.split("@")[0]]
    cfg_dict["torch_dtype"] = "float32" if mode == "f32" else "bfloat16"
    if arch in ARCH_EXTRA:
        sd.update(ARCH_EXTRA[arch](cfg_dict, sd))
    if arch in ARCH_CFG_POST:
        ARCH_CFG_POST[arch](cfg_dict)
    sd = {k: v.clone().contiguous() for k, v in sd.items()}
    floats = [k for k, v in sd.items() if v.is_floating_point()]
    if mode == "f32":
        rng = np.random.default_rng(seed)
        # every value unique. 1-D tensors (norm gammas, A_log, biases) get |x| in [2^-4, 2^-1) with the low k
        # mantissa bits 0 in band [2^-k, 2^-k+1), so x+1 is exact and unique too; matrices get |x| in
        # [2^-20, 2^-5) with every bit used. x+1 and exp(x) land far from both pools.
        small = []
        for k in (2, 3, 4):
            m = np.arange(0, 1 << 23, 1 << k, dtype=np.uint32)
            small.append((np.uint32(127 - k) << 23) | m)
        small = np.concatenate(small)
        # A_log goes out as -exp(x): from band [2^-2, 2^-1) alone, neighbours are 1.28+ ulps apart after exp,
        # so every -exp(x) is a distinct float as well
        is_log = lambda k: k.endswith("A_log")  # noqa: E731
        is_small = lambda k: sd[k].dim() <= 1 or k.endswith(("A", "D", "dt_bias"))  # noqa: E731
        logs = [k for k in floats if is_log(k)]
        one_d = [k for k in floats if is_small(k) and not is_log(k)]
        multi = [k for k in floats if not is_small(k) and not is_log(k)]
        band2 = small[small >> 23 == 127 - 2]
        small = small[small >> 23 != 127 - 2]
        n0 = sum(sd[k].numel() for k in logs)
        n1 = sum(sd[k].numel() for k in one_d)
        n2 = sum(sd[k].numel() for k in multi)
        if n0 > band2.size or n1 > small.size or n2 > (15 << 23):
            raise ValueError(f"tiny model too big for unique values: {n0} A_log, {n1} 1-D, {n2} matrix values")
        def spread(pop: int, n: int) -> np.ndarray:
            # n distinct indices out of pop, cheap: one random pick inside each of n equal strides
            stride = max(1, pop // max(n, 1))
            idx = np.arange(n, dtype=np.int64) * stride + rng.integers(0, stride, n)
            rng.shuffle(idx)
            return idx
        b0 = band2[spread(band2.size, n0)].astype(np.uint32)
        b1 = small[spread(small.size, n1)].astype(np.uint32)
        b2 = ((np.uint32(127 - 20) << 23) + spread(15 << 23, n2)).astype(np.uint32)
        for keys, bits in ((logs, b0), (one_d, b1), (multi, b2)):
            bits |= (rng.integers(0, 2, bits.size, dtype=np.uint32) << 31)
            vals = bits.view(np.float32)
            off = 0
            for k in keys:
                t = sd[k]
                sd[k] = torch.from_numpy(vals[off:off + t.numel()].copy()).reshape(t.shape)
                off += t.numel()
    else:
        for k in floats:
            # magnitudes spread over 2^-20 .. 2^1, so small zero-centred gammas are covered too
            mag = torch.exp2(torch.empty(sd[k].shape).uniform_(-20, 1))
            sd[k] = (torch.randn(sd[k].shape).sign() * mag).to(torch.bfloat16)
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=1))
    # a stand-in image processor config for the mmproj converter
    vc = cfg_dict.get("vision_config") or {}
    (out / "preprocessor_config.json").write_text(json.dumps({
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "patch_size": vc.get("patch_size", 14), "merge_size": vc.get("spatial_merge_size", 2),
        "temporal_patch_size": vc.get("temporal_patch_size", 2),
        "size": {"shortest_edge": 64, "longest_edge": 4096}, "image_size": vc.get("image_size", 64)}))
    # a stand-in tokenizer.json: some converters count the real vocab from it
    n_vocab = int(cfg_dict.get("vocab_size") or (cfg_dict.get("text_config") or {}).get("vocab_size") or 512)
    (out / "tokenizer.json").write_text(json.dumps(
        {"model": {"type": "BPE", "vocab": {f"<t{i}>": i for i in range(n_vocab)}, "merges": []}, "added_tokens": []}))
    return cfg_dict


# ---------------------------------------------------------------- conversion

def convert(model_dir: Path, outfile: Path, outtype: str, log: Path, extra: tuple = ()) -> int:
    """Run Lamplight's converter in a child process with the tokenizer stubbed out."""
    code = r"""
import sys, importlib, pkgutil
sys.path.insert(0, sys.argv[1] + '/gguf-py'); sys.path.insert(0, sys.argv[1])
import gguf, conversion
from conversion.base import ModelBase
for m in pkgutil.iter_modules(conversion.__path__):
    importlib.import_module('conversion.' + m.name)
def stub_vocab(self):
    n = int(self.hparams.get('vocab_size') or (self.hparams.get('text_config') or {}).get('vocab_size') or 512)
    self.gguf_writer.add_tokenizer_model('gpt2')
    self.gguf_writer.add_tokenizer_pre('default')
    self.gguf_writer.add_token_list([f'<t{i}>' for i in range(n)])
    self.gguf_writer.add_token_types([1] * n)
    self.gguf_writer.add_token_merges([])
seen = set()
for d in ModelBase._model_classes.values():
    for c in d.values():
        for k in c.__mro__:
            if k in seen: continue
            seen.add(k)
            if 'set_vocab' in k.__dict__: k.set_vocab = stub_vocab
import convert_hf_to_gguf as cv
sys.argv = ['convert_hf_to_gguf.py', sys.argv[2], '--outfile', sys.argv[3], '--outtype', sys.argv[4]] + sys.argv[5:]
cv.main()
"""
    with open(log, "w") as lf:
        p = subprocess.run([sys.executable, "-c", code, str(ROOT), str(model_dir), str(outfile), outtype, *extra],
                           stdout=lf, stderr=subprocess.STDOUT, timeout=900)
    return p.returncode


# ---------------------------------------------------------------- matching

def load_gguf(paths):
    """Float tensors of one or more GGUFs (the second is the mmproj file), plus float KV values as kv:<key>."""
    from gguf import GGUFReader, GGMLQuantizationType as Q, GGUFValueType as V
    if isinstance(paths, (str, Path)):
        paths = [paths]
    tensors = {}
    for n_file, path in enumerate(paths):
        pre = "" if n_file == 0 else "mmproj:"
        r = GGUFReader(str(path))
        for t in r.tensors:
            if t.tensor_type == Q.F32:
                a = np.asarray(t.data, dtype=np.float32).reshape(-1)
            elif t.tensor_type == Q.F16:
                a = np.asarray(t.data, dtype=np.float16).reshape(-1).astype(np.float32)
            elif t.tensor_type == Q.BF16:
                raw = np.asarray(t.data).reshape(-1).view(np.uint16).astype(np.uint32) << 16
                a = raw.view(np.float32)
            else:
                a = None
            tensors[pre + t.name] = dict(type=t.tensor_type.name, shape=[int(x) for x in t.shape], data=a)
        for f in r.fields.values():
            if f.types and f.types[-1] == V.FLOAT32:
                c = f.contents()
                a = np.asarray(c if isinstance(c, list) else [c], dtype=np.float32).reshape(-1)
                if a.size:
                    tensors[pre + "kv:" + f.name] = dict(type="KV", shape=[a.size], data=a)
    return tensors, None


def _t(f):
    import torch
    return lambda x: f(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()


TRANSFORMS = {
    # name: (forward as the converter writes it, in torch f32 like the converter; inverse back to HF)
    "x+1": (_t(lambda x: x + 1), _t(lambda y: y - 1)),
    "x-1": (_t(lambda x: x - 1), _t(lambda y: y + 1)),
    "-exp(x)": (_t(lambda x: -x.exp()), _t(lambda y: (-y).log())),
    "exp(x)": (_t(lambda x: x.exp()), _t(lambda y: y.log())),
    "-x": (_t(lambda x: -x), _t(lambda y: -y)),
}


def gen_name(n: str, n_layer: int | None = None) -> str:
    """Fold layer, expert and shard numbers; with n_layer, layers past the trunk (MTP / NextN) become {MTP}."""
    def lay(m):
        return "{MTP}" if n_layer is not None and int(m.group(0)) >= n_layer else "{L}"
    n = re.sub(r"(?<=layers\.)\d+", lay, n)
    n = re.sub(r"(?<=blk\.)\d+", lay, n)
    n = re.sub(r"(?<=experts\.)\d+", "{E}", n)
    n = re.sub(r"(?<=shard_)\d+", "{S}", n)
    return n


def describe(hf_shape, hf_idx, g_pos, g_shape):
    """How an HF tensor's elements sit in one GGUF tensor: slice along an axis, order kept or not."""
    hf_multi = np.unravel_index(hf_idx, hf_shape) if len(hf_shape) else ()
    sl = []
    for ax, dim in enumerate(hf_shape):
        u = np.unique(hf_multi[ax])
        if len(u) == dim:
            continue
        step = int(u[1] - u[0]) if len(u) > 1 else 1
        if len(u) > 1 and np.all(np.diff(u) == step):
            sl.append(f"hf axis {ax} [{int(u[0])}:{int(u[-1]) + 1}:{step}]" if step != 1 else f"hf axis {ax} [{int(u[0])}:{int(u[-1]) + 1}]")
        else:
            sl.append(f"hf axis {ax} {len(u)} scattered rows")
    order = np.argsort(hf_idx, kind="stable")
    p = g_pos[order]
    contiguous = len(p) < 2 or bool(np.all(np.diff(p) == 1))
    whole = len(p) == int(np.prod(g_shape))
    how = "same order" if contiguous else "reordered"
    if contiguous and not whole:
        how += f", gguf flat [{int(p[0])}:{int(p[-1]) + 1}] of {int(np.prod(g_shape))}"
    if not contiguous and len(hf_shape) >= 2 and whole and len(hf_idx) == int(np.prod(hf_shape)):
        # a plain transpose of the last two axes: hf element (.., r, c) sits at gguf (.., c, r)
        m = np.unravel_index(np.sort(hf_idx), hf_shape)
        sw = list(hf_shape[:-2]) + [hf_shape[-1], hf_shape[-2]]
        want = np.ravel_multi_index(tuple(m[:-2]) + (m[-1], m[-2]), sw)
        if np.array_equal(p, want):
            how = "transposed (last two axes)"
    return ("; ".join(sl) + (" -> " if sl else "")) + how


def analyse(hf_path: Path, gguf_path) -> dict:
    """Pass 1: every HF value found by its exact bits. Pass 2: the rest through TRANSFORMS, matched to
    the nearest GGUF value not claimed in pass 1 (within 1 ulp), so converter math may round."""
    from safetensors.numpy import load_file
    hf = load_file(str(hf_path))
    gt, kv = load_gguf(gguf_path)
    names = [n for n, t in gt.items() if t["data"] is not None]
    if not names:
        return {"error": "no float tensors in gguf"}
    sizes = [gt[n]["data"].size for n in names]
    allv = np.concatenate([gt[n]["data"].view(np.uint32) for n in names])
    tid = np.repeat(np.arange(len(names), dtype=np.int32), sizes)
    pos = np.concatenate([np.arange(s, dtype=np.int64) for s in sizes])
    order = np.argsort(allv, kind="stable")
    sv, st, sp = allv[order], tid[order], pos[order]
    claimed = np.zeros(allv.size, dtype=bool)   # by global (sorted-independent) index
    gstart = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    res = {"tensors": {}, "gguf_unclaimed": {}, "gguf_types": {n: gt[n]["type"] for n in gt},
           "gguf_shapes": {n: gt[n]["shape"] for n in gt}, "recipe": {}}
    fl = {n: a for n, a in hf.items() if np.issubdtype(a.dtype, np.floating)}
    found = {}  # name -> (ok mask, tid, pos, transform)
    # pass 1: exact bits
    for name, arr in fl.items():
        bits = arr.astype(np.float32).reshape(-1).view(np.uint32)
        i = np.clip(np.searchsorted(sv, bits), 0, len(sv) - 1)
        j = np.searchsorted(sv, bits, side="right")
        ok = sv[i] == bits
        t_, p_ = st[i].copy(), sp[i].copy()
        # a value written more than once (tied output, a duplicate): take the copy in this tensor's main target
        dup = np.nonzero(ok & (j - i > 1))[0]
        if dup.size:
            u, c = np.unique(t_[ok], return_counts=True)
            main = set(u[c >= max(2, 0.05 * ok.sum())].tolist())
            for e in dup:
                for k in range(i[e], j[e]):
                    if st[k] in main and not claimed[gstart[st[k]] + sp[k]]:
                        t_[e], p_[e] = st[k], sp[k]
                        break
        claimed[gstart[t_[ok]] + p_[ok]] = True
        found[name] = [ok, t_, p_, np.full(bits.size, "", dtype=object),
                       {int(k): int(v) for k, v in zip(*np.unique(j[ok] - i[ok], return_counts=True))}]
    # pass 2: transforms against the unclaimed rest
    free = np.nonzero(~claimed)[0]
    fv = allv[free].view(np.float32)
    fo = np.argsort(fv, kind="stable")
    fsv, fidx = fv[fo], free[fo]
    taken = np.zeros(fsv.size, dtype=bool)
    for name, (ok, t_, p_, tf, _) in found.items():
        if ok.all() or fsv.size == 0:
            continue
        x = fl[name].astype(np.float32).reshape(-1)
        # try every transform on the misses, commit the one that explains the most, repeat
        tried = set()
        while not ok.all() and len(tried) < len(TRANSFORMS):
            miss = np.nonzero(~ok)[0]
            best = None
            for tname, (fwd, _inv) in TRANSFORMS.items():
                if tname in tried:
                    continue
                with np.errstate(all="ignore"):
                    # on the whole tensor, as the converter does: torch's vector and scalar exp may round apart
                    y = fwd(x).astype(np.float32)[miss]
                k = np.clip(np.searchsorted(fsv, y), 1, fsv.size - 1)
                k = np.where(np.abs(fsv[k - 1] - y) <= np.abs(fsv[k] - y), k - 1, k)
                tol = np.spacing(np.abs(y).astype(np.float32))  # one ulp: the converter's torch math may round apart
                good = np.isfinite(y) & (np.abs(fsv[k] - y) <= tol) & ~taken[k]
                if best is None or good.sum() > best[1].sum():
                    best = (tname, good, k)
            tname, good, k = best
            tried.add(tname)
            if not good.any():
                break
            for e, kk in zip(miss[good], k[good]):
                if taken[kk]:
                    continue
                taken[kk] = True
                g = fidx[kk]
                ok[e] = True
                t_[e] = tid[g]
                p_[e] = pos[g]
                tf[e] = tname
                claimed[g] = True
    for name, arr in hf.items():
        entry = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        if name not in fl:
            entry["status"] = "non-float (kept as GGUF metadata or dropped; check KV)"
            res["tensors"][name] = entry
            continue
        ok, t_, p_, tf, dups = found[name]
        x = fl[name].astype(np.float32).reshape(-1)
        entry["found"], entry["n"], entry["copies"] = int(ok.sum()), int(x.size), dups
        parts = {}
        for t in np.unique(t_[ok]):
            sel = np.nonzero(ok & (t_ == t))[0]
            g = names[t]
            gp = p_[sel]
            tfs = sorted(set(tf[sel]))
            exact_inv, max_err = True, 0.0
            for tn in tfs:
                if not tn:
                    continue
                s2 = sel[tf[sel] == tn]
                with np.errstate(all="ignore"):
                    back = TRANSFORMS[tn][1](gt[g]["data"][p_[s2]]).astype(np.float32)
                exact_inv &= bool(np.array_equal(back.view(np.uint32), x[s2].view(np.uint32)))
                max_err = max(max_err, float(np.max(np.abs(back - x[s2]))))
            parts[g] = {
                "elements": int(sel.size),
                "transform": [t for t in tfs if t] or None,
                "inverse_exact_f32": exact_inv,
                "inverse_max_abs_err": max_err,
                "layout": describe(arr.shape, sel, gp, gt[g]["shape"]),
            }
            for tn in tfs:
                s2 = sel[tf[sel] == tn]
                res["recipe"].setdefault(name, []).append(
                    {"gguf": g, "hf_idx": s2.tolist(), "gguf_pos": p_[s2].tolist(), "transform": tn})
        entry["parts"] = parts
        if ok.all():
            entry["status"] = "exact" if all(p["inverse_exact_f32"] for p in parts.values()) else "transform-inexact"
        elif ok.any():
            entry["status"] = f"partial ({int((~ok).sum())} of {x.size} values not in the GGUF)"
        else:
            entry["status"] = "LOST (not in the GGUF)"
        res["tensors"][name] = entry
    for t, n in enumerate(names):
        u = int((~claimed[gstart[t]:gstart[t] + sizes[t]]).sum())
        if u:
            res["gguf_unclaimed"][n] = u
    for n, t in gt.items():
        if t["data"] is None:
            res["gguf_unclaimed"][n] = f"type {t['type']} (not compared)"
    return res


def rebuild_check(recipe: dict, hf_path: Path, gguf_path) -> dict:
    """bf16 run: rebuild every HF tensor from the GGUF with the f32 run's map, compare bits."""
    import torch
    from safetensors.torch import load_file
    hf = load_file(str(hf_path))
    gt, _ = load_gguf(gguf_path)
    out = {"exact": 0, "mismatch": [], "missing": []}
    for name, t in hf.items():
        if not t.is_floating_point():
            continue
        parts = recipe.get(name)
        if not parts:
            out["missing"].append(name)
            continue
        flat = torch.full((t.numel(),), float("nan"), dtype=torch.float32)
        for p in parts:
            g = gt.get(p["gguf"])
            if g is None or g["data"] is None:
                continue
            v = g["data"][np.asarray(p["gguf_pos"], dtype=np.int64)].astype(np.float32)
            if p["transform"]:
                with np.errstate(all="ignore"):
                    v = TRANSFORMS[p["transform"]][1](v).astype(np.float32)
            flat[np.asarray(p["hf_idx"], dtype=np.int64)] = torch.from_numpy(v)
        back = flat.reshape(t.shape).to(t.dtype)
        if torch.equal(back.view(torch.int16) if t.dtype == torch.bfloat16 else back, t.view(torch.int16) if t.dtype == torch.bfloat16 else t):
            out["exact"] += 1
        else:
            d = (back.float() - t.float()).abs()
            bad = back.float() != t.float()
            out["mismatch"].append({"name": name, "bad": int(bad.sum()), "n": t.numel(),
                                    "max_abs_err": float(torch.nan_to_num(d, nan=float("inf")).max()),
                                    "max_abs_x_bad": float(t.float()[bad].abs().max()),
                                    "transformed": any(p["transform"] for p in parts)})
    return out


# ---------------------------------------------------------------- pair transforms (two HF tensors -> two GGUF tensors)

def ergo_gate_inverse(norm_merged, resid_scale):
    """Lamplight 0312, Ergo's residual gate: the converter writes post_norm * sigmoid(w) and
    sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2). With x = exp(w), r^2 (1 + x)^2 = 1 + 2x has one root above 0."""
    r = np.asarray(resid_scale, np.float64)
    u = np.clip(1.0 - r * r, 0.0, None)
    with np.errstate(all="ignore"):
        x = (u + np.sqrt(u)) / (r * r)
        w = np.log(x)
        return np.asarray(norm_merged, np.float64) * (1.0 + x) / x, w


def ergo_pairs(rep: dict, work: Path) -> None:
    """The four gate tensors of each Ergo layer are LOST to the bit search; rebuild them through the inverse."""
    from safetensors.numpy import load_file
    worst = {"f32": 0.0, "bf16": 0.0}
    for tag, hfdir in (("f32", "hf32"), ("bf16", "hf16")):
        if not (work / f"{tag}.gguf").exists():
            continue
        import torch
        from safetensors.torch import load_file as load_t
        hf = {k: v.float().numpy() for k, v in load_t(str(work / hfdir / "model.safetensors")).items()}
        gt, _ = load_gguf([work / f"{tag}.gguf"])
        for name in list(hf):
            m = re.match(r"layers\.(\d+)\.post_(attention|ffn)_(norm\.weight|residual\.scale)$", name)
            if not m:
                continue
            il, br = m.group(1), m.group(2)
            gn = f"blk.{il}.{'post_attention_norm' if br == 'attention' else 'post_ffw_norm'}.weight"
            gs = f"blk.{il}.{'attn' if br == 'attention' else 'ffn'}_resid_scale.weight"
            if gn not in gt or gs not in gt:
                continue
            n, w = ergo_gate_inverse(gt[gn]["data"], gt[gs]["data"])
            back = n if m.group(3).startswith("norm") else w
            err = float(np.max(np.abs(back - hf[name]) / np.maximum(1.0, np.abs(hf[name]))))
            worst[tag] = max(worst[tag], err)
            if tag == "f32":
                rep["tensors"][name]["status"] = "pair-transform"
                tf = ["ergo-gate: post norm x sigmoid(w)" if m.group(3).startswith("norm") else
                      "ergo-gate: sqrt(1+sigmoid(w)) exp(-softplus(w)/2)", "inverse: ergo_gate_inverse(both)"]
                rep["tensors"][name]["parts"] = {g: {"elements": int(back.size), "layout": "same order", "transform": tf,
                                                     "inverse_exact_f32": False, "inverse_max_abs_err": err}
                                                 for g in (gn, gs)}
                for g in (gn, gs):
                    rep.get("gguf_unclaimed", {}).pop(g, None)
            else:
                bf = rep.get("bf16", {})
                if name in bf.get("missing", []):
                    bf["missing"].remove(name)
                    bf.setdefault("mismatch", []).append({"name": name, "bad": -1, "n": int(back.size), "max_abs_err": err,
                                                          "max_abs_x_bad": float(np.abs(hf[name]).max()), "transformed": True,
                                                          "pair": True})
    rep["pair_inverse_max_err"] = worst


PAIRS = {"ergo": ergo_pairs}


# ---------------------------------------------------------------- driver

def run_one(arch: str, out: Path) -> dict:
    work = out / "work" / arch
    work.mkdir(parents=True, exist_ok=True)
    rep = {"arch": arch, "t0": time.time()}
    try:
        cfg = build_fixture(arch, work / "hf32", "f32")
    except Exception as e:  # noqa: BLE001
        rep["stage"] = "fixture"
        rep["error"] = f"{type(e).__name__}: {e}"[:600]
        return rep
    cfg = {**cfg, **(cfg.get("text_config") or {})}
    rep["config"] = {k: cfg.get(k) for k in (
        "num_hidden_layers", "hidden_size", "num_experts", "num_local_experts", "n_routed_experts",
        "num_experts_per_tok", "n_shared_experts", "shared_expert_intermediate_size", "layer_types",
        "mlp_layer_types", "mtp_num_hidden_layers", "tie_word_embeddings") if cfg.get(k) is not None}
    import conversion
    from conversion.base import ModelBase, ModelType
    for m in pkgutil.iter_modules(conversion.__path__):
        importlib.import_module("conversion." + m.name)
    has_mm = arch.split("@")[0] in ModelBase._model_classes[ModelType.MMPROJ]
    rep["mmproj"] = has_mm

    def make(tag, src, outtype):
        files = [work / f"{tag}.gguf"]
        if convert(work / src, files[0], outtype, work / f"convert-{tag}.log") != 0:
            return None, (work / f"convert-{tag}.log").read_text()[-1500:]
        if has_mm and not rep.get("mmproj_error"):
            mm = work / f"mm-{tag}.gguf"
            if convert(work / src, mm, outtype, work / f"convert-mm-{tag}.log", ("--mmproj",)) == 0:
                files.append(mm)
            else:
                # the text file still counts; towers that don't convert are reported, not hidden
                rep["mmproj_error"] = [ln for ln in (work / f"convert-mm-{tag}.log").read_text().strip().splitlines()
                                       if ln.strip()][-1][:300]
        return files, None

    files, err = make("f32", "hf32", "f32")
    if files is None:
        rep["stage"] = "convert"
        rep["error"] = err
        return rep
    res = analyse(work / "hf32" / "model.safetensors", files)
    from gguf import GGUFReader
    rep["gguf_arch"] = GGUFReader(str(files[0])).get_field("general.architecture").contents()
    recipe = res.pop("recipe", {})
    rep.update(res)
    # the real-release path: bf16 checkpoint -> bf16 GGUF -> bf16 HF
    try:
        build_fixture(arch, work / "hf16", "bf16")
        files16, err = make("bf16", "hf16", "bf16")
        rep["bf16"] = {"error": err} if files16 is None else rebuild_check(recipe, work / "hf16" / "model.safetensors", files16)
    except Exception as e:  # noqa: BLE001
        rep["bf16"] = {"error": f"{type(e).__name__}: {e}"[:600]}
    if rep.get("gguf_arch") in PAIRS:
        PAIRS[rep["gguf_arch"]](rep, work)
    st = [t.get("status", "") for t in rep["tensors"].values()]
    bf = rep.get("bf16", {})
    if any(s == "pair-transform" for s in st):
        # Lamplight 0312: Ergo's residual gates are merged by the converter and come back through ergo_gate_inverse
        rest = [s for s in st if s != "pair-transform"]
        pair_ok = all(m.get("pair") and m["max_abs_err"] < 1e-3 for m in bf.get("mismatch", []))
        if (all(s == "exact" or s.startswith("non-float") for s in rest) and pair_ok
                and not bf.get("missing") and not bf.get("error")):
            rep["verdict"] = "NEAR-EXACT-GATES"
        else:
            rep["verdict"] = "CHECK"
        return rep
    bf_ok = not bf.get("mismatch") and not bf.get("missing") and not bf.get("error")
    if all(s == "exact" or s.startswith("non-float") for s in st) and bf_ok:
        rep["verdict"] = "LOSSLESS"
    elif all(s in ("exact", "transform-inexact") or s.startswith("non-float") for s in st) and bf_ok:
        rep["verdict"] = "LOSSLESS-BF16"  # a transform rounds in f32, but every bf16 source comes back exact
    elif (all(s in ("exact", "transform-inexact") or s.startswith("non-float") for s in st)
          and not bf.get("missing") and not bf.get("error")
          and all(m["transformed"] and m["max_abs_err"] < 1e-6 for m in bf.get("mismatch", []))):
        rep["verdict"] = "NEAR-EXACT"  # only tiny values through a transform (x+1, -exp) lose low bits
    else:
        rep["verdict"] = "CHECK"
    return rep


def check_mxfp4() -> dict:
    """MXFP4 experts (gpt-oss, DeepSeek V4/V4.1) are repacked, not re-quantized: prove each repack is a pure bit
    permutation (one input bit set gives exactly one output bit set, never the same one twice), so it inverts."""
    import torch
    import conversion
    from conversion.base import ModelBase
    from conversion.gpt_oss import GptOssModel
    out = {}

    def perm_check(fn, n_in_bytes, make):
        seen = set()
        for bit in range(n_in_bytes * 8):
            x = np.zeros(n_in_bytes, dtype=np.uint8)
            x[bit // 8] = 1 << (bit % 8)
            y = np.asarray(fn(make(x))).reshape(-1).view(np.uint8)
            ones = np.unpackbits(y).nonzero()[0]
            if ones.size != 1 or int(ones[0]) in seen:
                return False
            seen.add(int(ones[0]))
        return True
    # gpt-oss: blocks [E, rows, groups, 16] + scales [E, rows, groups]; only the 16 code bytes move
    out["gpt-oss nibble layout"] = perm_check(
        lambda t: GptOssModel.transform_nibble_layout(None, t), 16,
        lambda x: torch.from_numpy(x.copy()).view(1, 1, 1, 16))
    # compressed-tensors MXFP4 (DeepSeek V4 / V4.1): packed [rows, cols/2] + scale [rows, cols/32]
    out["compressed-tensors MXFP4 (DeepSeek V4/V4.1)"] = perm_check(
        lambda t: ModelBase.repack_mxfp4_blocks(t[:, :32], t[:, 32:]), 34,
        lambda x: torch.from_numpy(x.copy()).view(1, 34))
    return out


def experts_of(r: dict) -> str:
    """Expert layout as seen: HF form (one tensor per expert, or fused 3-D), GGUF form, shared experts, gate/up packing."""
    hf = list(r.get("tensors", {}))
    gg = set()
    for t in r.get("tensors", {}).values():
        gg.update(t.get("parts", {}).keys())
    c = r.get("config", {})
    n = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts")
    if not any("_exps" in g for g in gg) and not any("expert" in h for h in hf):
        return "dense"
    per = any(re.search(r"experts\.\d+\.", h) for h in hf)
    fused = [h for h in hf if re.search(r"experts\.(gate_up_proj|gate_proj|up_proj|down_proj|w1|w2|w3)(\.weight)?$", h)]
    parts = [f"{n} experts (tiny test)" if n else "experts"]
    parts.append("HF: one tensor per expert" if per else ("HF: fused 3-D tensors" if fused else "HF: ?"))
    if any("ffn_gate_up_exps" in g for g in gg):
        parts.append("GGUF: gate+up fused (ffn_gate_up_exps)")
    elif any("ffn_gate_exps" in g for g in gg):
        parts.append("GGUF: stacked ffn_gate/up/down_exps")
    gu = [t for h, t in r["tensors"].items() if "gate_up_proj" in h and t.get("parts")]
    if gu:
        lay = " / ".join(sorted({p["layout"].split(" -> ")[0] for p in gu[0]["parts"].values()}))
        parts.append("gate_up split: " + lay)
    if any("shexp" in g for g in gg):
        parts.append("shared expert(s)")
    return "; ".join(parts)


TOWER_RE = re.compile(r"^(model\.)?(visual|vision_tower|vision_model|audio_tower|multi_modal_projector|mlp_AR|"
                      r"embed_vision|embed_audio|generation_|vqmodel|model\.vqmodel|aligner)")


def _clean(t: str) -> str:
    """No scratch paths in what gets committed."""
    return re.sub(r"(/[\w.-]+)+/work/[\w@.-]+/?", "<work>/", t)


def verdict_of(r: dict) -> tuple[str, str]:
    v, note = _verdict_of(r)
    return v, _clean(note)


def _verdict_of(r: dict) -> tuple[str, str]:
    """Final verdict and a short note. Tower/projector tensors that the text file leaves to the mmproj file
    are not counted against the text model; the note says whether the mmproj file carried them."""
    if "tensors" not in r:
        e = [ln for ln in r.get("error", "").strip().splitlines() if ln.strip()]
        return "ERROR (" + r.get("stage", "?") + ")", (e[-1].strip()[:160] if e else "")
    bad, towers = [], []
    for k, t in r["tensors"].items():
        st = t.get("status", "")
        if st in ("exact", "transform-inexact", "pair-transform") or st.startswith("non-float"):
            continue
        (towers if TOWER_RE.match(k.replace("model.language_model.", "")) else bad).append(k)
    v = r.get("verdict", "CHECK")
    bf = r.get("bf16", {})
    bf_bad = [m for m in bf.get("mismatch", []) if not TOWER_RE.match(m["name"])]
    notes = []
    if v == "CHECK" and not bad and towers:
        text_ok = all(m["transformed"] and m["max_abs_err"] < 1e-6 for m in bf_bad)
        v = ("TEXT-LOSSLESS" if not bf_bad else "TEXT-NEAR-EXACT") if text_ok else "CHECK"
        notes.append("vision/audio tower not carried" + (" (mmproj: " + r["mmproj_error"][:90] + ")"
                                                         if r.get("mmproj_error") else ""))
    elif r.get("mmproj_error"):
        notes.append("mmproj not made: " + r["mmproj_error"][:90])
    if bad:
        notes.append("not carried: " + ", ".join(sorted({re.sub(r"\d+", "N", b) for b in bad}))[:220])
    if bf_bad:
        notes.append(f"bf16: {len(bf_bad)} tensors off by at most {max(m['max_abs_err'] for m in bf_bad):.1e}")
    return v, "; ".join(notes)


def write_maps(out: Path, dest: Path) -> None:
    """NAME-MAPS.md from a run's JSONs: per arch, every HF tensor (layer and expert numbers folded) to its GGUF place."""
    lines = ["# HF to GGUF tensor maps, as measured", "",
             "Written by `lamplight/tests/trainable-roundtrip.py --maps` from a run on tiny random models: each HF",
             "tensor was found in the GGUF by its values, so these are what Lamplight's converter really does.",
             "`{L}` is a layer number (the GGUF's `blk.{L}` is the same number unless the row says otherwise; MTP",
             "layers come after the trunk), `{E}` an expert number. Layout: `same order` = a straight copy;",
             "`hf axis 1 [0:32]` = that slice of the HF tensor; `reordered` = a fixed permutation (head or rope",
             "order); a transform (x+1, -exp(x)) is undone by its inverse. `mmproj:` names live in the mmproj file.",
             ""]
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        if not isinstance(r, dict) or "tensors" not in r:
            continue
        v, note = verdict_of(r)
        lines += [f"## {r['arch']} (GGUF arch `{r.get('gguf_arch', '?')}`): {v}", ""] + ([note, ""] if note else [])
        lines += ["Experts: " + experts_of(r), ""]
        c = r.get("config", {})
        if c:
            lines += ["Tiny config used: " + ", ".join(f"{k}={v}" for k, v in c.items() if k != "layer_types"
                                                       and k != "mlp_layer_types"), ""]
        rows = {}
        nl = c.get("num_hidden_layers")
        for name, t in r["tensors"].items():
            hn = gen_name(name, nl)
            if not t.get("parts"):
                key = (hn, "-", t.get("status", ""), "")
                rows[key] = rows.get(key, 0) + 1
                continue
            for g, p in t["parts"].items():
                if g.startswith(("kv:", "mmproj:kv:")) and p["elements"] < 4:
                    continue  # a chance match against a metadata number
                lay = re.sub(r"\d+ scattered rows", "scattered rows", p["layout"])
                if "{E}" in hn:
                    lay = re.sub(r"gguf flat \[\d+:\d+\] of \d+", "expert {E}'s slot in the stack", lay)
                lay = re.sub(r"\[(\d+):(\d+)\]", lambda m: m.group(0), lay)
                key = (hn, gen_name(g, nl), lay, ",".join(p["transform"] or []))
                rows[key] = rows.get(key, 0) + 1
        lines += ["| HF tensor | GGUF tensor | layout | transform |", "|---|---|---|---|"]
        for (hn, gn, lay, tf), _n in sorted(rows.items()):
            lines.append(f"| `{hn}` | `{gn}` | {lay} | {tf} |")
        un = {k: v for k, v in r.get("gguf_unclaimed", {}).items() if not k.startswith(("kv:", "mmproj:kv:"))}
        if un:
            lines += ["", "GGUF values with no HF source (made by the converter): " +
                      ", ".join(sorted({gen_name(k, nl) for k in un}))]
        lines.append("")
    dest.write_text("\n".join(lines) + "\n")
    rows = ["hf_arch\tgguf_arch\tverdict\tnote"]
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        if isinstance(r, dict) and "arch" in r:
            v, note = verdict_of(r)
            rows.append("\t".join((r["arch"], r.get("gguf_arch", "-"), v, note)))
    (dest.parent / "RESULTS.tsv").write_text("\n".join(rows) + "\n")


RANK = ["LOSSLESS", "LOSSLESS-BF16", "TEXT-LOSSLESS", "NEAR-EXACT", "TEXT-NEAR-EXACT", "NEAR-EXACT-GATES", "CHECK"]

FEATURES = [  # (GGUF tensor kind substring, plain name)
    ("SSM_", "linear attention / SSM state (conv + recurrent state)"), ("TIME_MIX", "RWKV time mix (recurrent)"),
    ("NEXTN_", "MTP / NextN head"), ("INDEXER_", "sparse-attention indexer (QSA / DSA keys)"),
    ("PER_LAYER_TOKEN_EMBD", "per-layer table (PLE n-gram hash / Engram / Gemma PLE)"),
    ("ENGRAM", "Engram n-gram memory"), ("HC_", "hyper-connections"), ("TID2EID", "hash routing table"),
    ("ATTN_SINKS", "attention sinks"), ("SHORTCONV", "short convolution"), ("ATTN_REL", "relative-position bias"),
]


def write_arch_table(out: Path, dest: Path) -> None:
    """Every GGUF arch Lamplight runs: best measured verdict, HF classes, experts and custom state."""
    import gguf
    import conversion
    from conversion.base import ModelBase, ModelType
    for m in pkgutil.iter_modules(conversion.__path__):
        importlib.import_module("conversion." + m.name)
    src = (ROOT / "src" / "llama-arch.cpp").read_text()
    body = re.search(r"LLM_ARCH_NAMES\s*=\s*\{(.*?)\};", src, re.S).group(1)
    archs = [a for a in re.findall(r'\{\s*LLM_ARCH_\w+,\s*"([^"]+)"', body) if a != "(unknown)"]
    conv = {}
    for hf, cls in ModelBase._model_classes[ModelType.TEXT].items():
        a = gguf.MODEL_ARCH_NAMES.get(getattr(cls, "model_arch", None))
        if a:
            conv.setdefault(a, []).append(hf)
    res = {}
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        if isinstance(r, dict) and "arch" in r:
            v, note = verdict_of(r)
            res.setdefault(r.get("gguf_arch") or "-", []).append((r["arch"], v, note, r))
            for a, hfs in conv.items():
                if r["arch"] in hfs and "tensors" not in r:
                    res.setdefault(a, []).append((r["arch"], v, note, r))
    name_of = {v: k for k, v in gguf.MODEL_ARCH_NAMES.items()}
    lines = ["| GGUF arch | Verdict | Proven with | Experts (GGUF) | Custom parts | Note |", "|---|---|---|---|---|---|"]
    for a in archs:
        kinds = []
        if a in name_of and name_of[a] in gguf.MODEL_TENSORS:
            kinds = [gguf.MODEL_TENSOR(t).name for t in gguf.MODEL_TENSORS[name_of[a]]]
        exp = "dense" if kinds else "? (not in gguf-py)"
        if any(k.endswith("_EXP") or "_EXP_" in k for k in kinds):
            exp = "stacked gate/up/down" + (" or fused gate_up" if "FFN_GATE_UP_EXP" in kinds else "")
            exp += " + shared" if any("SHEXP" in k for k in kinds) else ""
        feats = sorted({n for key, n in FEATURES if any(key in k for k in kinds)})
        got = [x for x in res.get(a, []) if x[1] in RANK]
        got.sort(key=lambda x: RANK.index(x[1]))
        if got:
            v, who, note = got[0][1], ", ".join(sorted({x[0] for x in got})), got[0][2]
            worse = [f"{x[0]}: {x[1]}, {x[2]}" for x in got if x[1] == "CHECK"]
            if worse:
                who = ", ".join(sorted({x[0] for x in got if x[1] != "CHECK"}))
                note = "; ".join([note] + worse if note else worse)
        elif a not in conv:
            v, who, note = "NO CONVERTER", "-", "no HF to GGUF converter in Lamplight: GGUFs come from elsewhere"
        elif any(x for x in res.get(a, [])):
            x = res[a][0]
            v, who, note = "UNPROVEN", "-", f"{x[0]}: {x[2]}"
        else:
            v, who, note = "UNPROVEN", "-", "transformers has no class for " + ", ".join(conv[a][:3])
        lines.append(f"| `{a}` | {v} | {who} | {exp} | {'; '.join(feats)} | {note.replace('|', '/')} |")
    dest.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archs", nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all", action="store_true", help="every converter arch that transformers can build")
    ap.add_argument("-j", type=int, default=1)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--keep", action="store_true", help="keep the tiny checkpoints and GGUFs")
    ap.add_argument("--maps", type=Path, help="only write the name-map markdown from an earlier --out run")
    a = ap.parse_args()
    if a.maps:
        write_maps(a.out, a.maps)
        write_arch_table(a.out, a.maps.parent / "ARCHES.md")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if a.one:
        rep = run_one(a.one, a.out)
        rep["seconds"] = round(time.time() - rep.pop("t0"), 1)
        (a.out / f"{a.one}.json").write_text(json.dumps(rep, indent=1, default=str))
        if not a.keep:
            subprocess.run(["rm", "-rf", str(a.out / "work" / a.one)])
        return
    import transformers
    import conversion
    from conversion.base import ModelBase, ModelType
    for m in pkgutil.iter_modules(conversion.__path__):
        importlib.import_module("conversion." + m.name)
    reg = ModelBase._model_classes[ModelType.TEXT]
    if a.all:
        archs = sorted(n for n in reg if hasattr(transformers, n)) + VARIANTS
    else:
        archs = a.archs or [n for n in PRIORITY if n.split("@")[0] in reg and hasattr(transformers, n.split("@")[0])]
    (a.out / "mxfp4.json").write_text(json.dumps(check_mxfp4(), indent=1))
    print("mxfp4 repack:", (a.out / "mxfp4.json").read_text(), flush=True)
    procs, todo = [], list(archs)
    while todo or procs:
        while todo and len(procs) < a.j:
            arch = todo.pop(0)
            cmd = [sys.executable, __file__, "--out", str(a.out), "--one", arch] + (["--keep"] if a.keep else [])
            procs.append((arch, subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(a.out / f"{arch}.err", "w"))))
        for arch, p in list(procs):
            if p.poll() is not None:
                procs.remove((arch, p))
                f = a.out / f"{arch}.json"
                v = json.loads(f.read_text()).get("verdict", "ERROR") if f.exists() else "CRASH"
                print(f"{arch}\t{v}", flush=True)
        time.sleep(0.2)
    rows = []
    for arch in archs:
        f = a.out / f"{arch}.json"
        if not f.exists():
            rows.append((arch, "-", "CRASH", "see .err"))
            continue
        r = json.loads(f.read_text())
        bad = [f"{k}: {t.get('status')}" for k, t in r.get("tensors", {}).items()
               if t.get("status") not in ("exact",) and not str(t.get("status", "")).startswith("non-float")]
        bf = r.get("bf16", {})
        note = r.get("error", "").splitlines()[-1][:200] if r.get("error") else "; ".join(bad[:3])
        if r.get("mmproj_error"):
            note += " | mmproj: " + r["mmproj_error"][:120]
        if bf.get("mismatch"):
            note += f" bf16 mismatch {len(bf['mismatch'])}"
        if bf.get("error"):
            note += " bf16: " + bf["error"].splitlines()[-1][:120]
        rows.append((arch, r.get("gguf_arch", "-"), r.get("verdict", "ERROR (" + r.get("stage", "?") + ")"), note))
    with open(a.out / "summary.tsv", "w") as f:
        f.write("hf_arch\tgguf_arch\tverdict\tnote\n")
        for row in rows:
            f.write("\t".join(row) + "\n")
    print(f"wrote {a.out / 'summary.tsv'}")


if __name__ == "__main__":
    main()
