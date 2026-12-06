#!/usr/bin/env python3
# Lamplight 0172 responses-tools: a tiny made-up brain that always writes a tool call, for lamplight/tests/responses-tools.py.
# Usage: python3 lamplight/tests/responses-tools-brain.py . models/ggml-vocab-qwen35.gguf <out.gguf> models/templates/Qwen-Qwen2.5-7B-Instruct.jinja
# Two zero layers on the 151,936-word Qwen vocabulary and a fixed next-word table (no learning).
import sys, numpy as np
sys.path.insert(0, sys.argv[1] + "/gguf-py")
import gguf
vocab_path, out, tmpl = sys.argv[2], sys.argv[3], open(sys.argv[4]).read()
rd = gguf.GGUFReader(vocab_path)
w = gguf.GGUFWriter(out, "qwen2")
E, H, L, F = 64, 4, 2, 128
def field(name):
    f = rd.fields[name]
    if f.types[0] == gguf.GGUFValueType.ARRAY:
        if f.types[-1] == gguf.GGUFValueType.STRING:
            return [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
        return [f.parts[i].tolist()[0] for i in f.data]
    if f.types[0] == gguf.GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode()
    return f.parts[f.data[0]].tolist()[0]
toks = field("tokenizer.ggml.tokens"); V = len(toks)
w.add_context_length(8192); w.add_embedding_length(E); w.add_block_count(L); w.add_feed_forward_length(F)
w.add_head_count(H); w.add_head_count_kv(H); w.add_layer_norm_rms_eps(1e-6); w.add_rope_dimension_count(E // H)
w.add_file_type(0)
w.add_tokenizer_model(field("tokenizer.ggml.model")); w.add_tokenizer_pre(field("tokenizer.ggml.pre"))
w.add_token_list(toks); w.add_token_types(field("tokenizer.ggml.token_type")); w.add_token_merges(field("tokenizer.ggml.merges"))
for k, fn in (("tokenizer.ggml.bos_token_id", w.add_bos_token_id), ("tokenizer.ggml.eos_token_id", w.add_eos_token_id), ("tokenizer.ggml.padding_token_id", w.add_pad_token_id)):
    if k in rd.fields: fn(field(k))
w.add_add_bos_token(False)
w.add_chat_template(tmpl)
# a fixed "next word" table, no learning: after anything write '"', after '"' write '<', then "tool", "_call", ">\n";
# end-of-turn second best. With tool_choice "required" the grammar then leaves only a short tool call.
def t(name, *shape): w.add_tensor(name, np.zeros(shape, np.float32))
emb = np.zeros((V, E), np.float32); emb[:, 0] = 1
for tok, d in ((1, 4), (27, 1), (14172, 2), (13429, 3)): emb[tok] = 0; emb[tok, d] = 1
out = np.zeros((V, E), np.float32)
out[1, 0] = 10; out[151643, 0] = 5; out[151645, 0] = 5
out[27, 4] = 10; out[14172, 1] = 10; out[13429, 2] = 10; out[397, 3] = 10
w.add_tensor("token_embd.weight", emb); w.add_tensor("output_norm.weight", np.ones(E, np.float32)); w.add_tensor("output.weight", out)
for i in range(L):
    w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(E, np.float32)); w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(E, np.float32))
    for n in ("attn_q", "attn_k", "attn_v", "attn_output"): t(f"blk.{i}.{n}.weight", E, E)
    for n in ("attn_q", "attn_k", "attn_v"): w.add_tensor(f"blk.{i}.{n}.bias", np.zeros(E, np.float32))
    t(f"blk.{i}.ffn_gate.weight", F, E); t(f"blk.{i}.ffn_up.weight", F, E); t(f"blk.{i}.ffn_down.weight", E, F)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("ok", V)
