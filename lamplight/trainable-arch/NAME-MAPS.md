# HF to GGUF tensor maps, as measured

Written by `lamplight/tests/trainable-roundtrip.py --maps` from a run on tiny random models: each HF
tensor was found in the GGUF by its values, so these are what Lamplight's converter really does.
`{L}` is a layer number (the GGUF's `blk.{L}` is the same number unless the row says otherwise; MTP
layers come after the trunk), `{E}` an expert number. Layout: `same order` = a straight copy;
`hf axis 1 [0:32]` = that slice of the HF tensor; `reordered` = a fixed permutation (head or rope
order); a transform (x+1, -exp(x)) is undone by its inverse. `mmproj:` names live in the mmproj file.

## AfmoeForCausalLM (GGUF arch `afmoe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.expert_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.router.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_mlp_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.pre_mlp_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.gate_proj.weight` | `blk.{L}.attn_gate.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## ApertusForCausalLM (GGUF arch `apertus`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.attention_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

GGUF values with no HF source (made by the converter): rope_freqs.weight

## ArceeForCausalLM (GGUF arch `arcee`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## AudioFlamingo3ForConditionalGeneration (GGUF arch `qwen2`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'audio_tower.conv2.bias')

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `audio_tower.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.embed_positions.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.final_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.final_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `language_model.lm_head.weight` | `output.weight` | same order |  |
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order |  |
| `multi_modal_projector.linear_1.bias` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_2.bias` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_2.weight` | `-` | LOST (not in the GGUF) |  |

## BeamForCausalLM (GGUF arch `beam`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=6, hidden_size=64, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.gate_bias` | `blk.{L}.attn_gate.bias` | same order |  |
| `model.layers.{L}.self_attn.gate_proj.weight` | `blk.{L}.attn_gate.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## BertForMaskedLM (GGUF arch `bert`): CHECK

not carried: cls.predictions.bias, cls.predictions.transform.LayerNorm.bias, cls.predictions.transform.LayerNorm.weight, cls.predictions.transform.dense.bias, cls.predictions.transform.dense.weight

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `bert.embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `bert.embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `bert.embeddings.position_embeddings.weight` | `position_embd.weight` | same order |  |
| `bert.embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `bert.embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `bert.encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `bert.encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `bert.encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `bert.encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `bert.encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `bert.encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `bert.encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `bert.encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `bert.encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `bert.encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `bert.encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `bert.encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `bert.encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `bert.encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `bert.encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `bert.encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `bert.encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `bert.encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `bert.encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `bert.encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `bert.encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `bert.encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `bert.encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `bert.encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `bert.encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `bert.encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `bert.encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `bert.encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `bert.encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `bert.encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `bert.encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `bert.encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `cls.predictions.bias` | `-` | LOST (not in the GGUF) |  |
| `cls.predictions.transform.LayerNorm.bias` | `-` | LOST (not in the GGUF) |  |
| `cls.predictions.transform.LayerNorm.weight` | `-` | LOST (not in the GGUF) |  |
| `cls.predictions.transform.dense.bias` | `-` | LOST (not in the GGUF) |  |
| `cls.predictions.transform.dense.weight` | `-` | LOST (not in the GGUF) |  |

## BertForSequenceClassification (GGUF arch `bert`): CHECK

not carried: bert.pooler.dense.bias, bert.pooler.dense.weight

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `bert.embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `bert.embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `bert.embeddings.position_embeddings.weight` | `position_embd.weight` | same order |  |
| `bert.embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `bert.embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `bert.encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `bert.encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `bert.encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `bert.encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `bert.encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `bert.encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `bert.encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `bert.encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `bert.encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `bert.encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `bert.encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `bert.encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `bert.encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `bert.encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `bert.encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `bert.encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `bert.encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `bert.encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `bert.encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `bert.encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `bert.encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `bert.encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `bert.encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `bert.encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `bert.encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `bert.encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `bert.encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `bert.encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `bert.encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `bert.encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `bert.encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `bert.encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `bert.pooler.dense.bias` | `-` | LOST (not in the GGUF) |  |
| `bert.pooler.dense.weight` | `-` | LOST (not in the GGUF) |  |
| `classifier.bias` | `cls.bias` | same order |  |
| `classifier.weight` | `cls.weight` | same order |  |

## BertModel (GGUF arch `bert`): CHECK

not carried: pooler.dense.bias, pooler.dense.weight

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `embeddings.position_embeddings.weight` | `position_embd.weight` | same order |  |
| `embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `pooler.dense.bias` | `-` | LOST (not in the GGUF) |  |
| `pooler.dense.weight` | `-` | LOST (not in the GGUF) |  |

## BloomForCausalLM (GGUF arch `bloom`): LOSSLESS

Experts: dense

Tiny config used: hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `transformer.h.0.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `transformer.h.0.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `transformer.h.0.mlp.dense_4h_to_h.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `transformer.h.0.mlp.dense_4h_to_h.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `transformer.h.0.mlp.dense_h_to_4h.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `transformer.h.0.mlp.dense_h_to_4h.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `transformer.h.0.post_attention_layernorm.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `transformer.h.0.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `transformer.h.0.self_attention.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `transformer.h.0.self_attention.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `transformer.h.0.self_attention.query_key_value.bias` | `blk.{L}.attn_qkv.bias` | reordered |  |
| `transformer.h.0.self_attention.query_key_value.weight` | `blk.{L}.attn_qkv.weight` | reordered |  |
| `transformer.h.1.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `transformer.h.1.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `transformer.h.1.mlp.dense_4h_to_h.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `transformer.h.1.mlp.dense_4h_to_h.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `transformer.h.1.mlp.dense_h_to_4h.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `transformer.h.1.mlp.dense_h_to_4h.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `transformer.h.1.post_attention_layernorm.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `transformer.h.1.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `transformer.h.1.self_attention.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `transformer.h.1.self_attention.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `transformer.h.1.self_attention.query_key_value.bias` | `blk.{L}.attn_qkv.bias` | reordered |  |
| `transformer.h.1.self_attention.query_key_value.weight` | `blk.{L}.attn_qkv.weight` | reordered |  |
| `transformer.ln_f.bias` | `output_norm.bias` | same order |  |
| `transformer.ln_f.weight` | `output_norm.weight` | same order |  |
| `transformer.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `transformer.word_embeddings_layernorm.bias` | `token_embd_norm.bias` | same order |  |
| `transformer.word_embeddings_layernorm.weight` | `token_embd_norm.weight` | same order |  |

## BloomModel (GGUF arch `bloom`): LOSSLESS

Experts: dense

Tiny config used: hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `h.0.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `h.0.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `h.0.mlp.dense_4h_to_h.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `h.0.mlp.dense_4h_to_h.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `h.0.mlp.dense_h_to_4h.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `h.0.mlp.dense_h_to_4h.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `h.0.post_attention_layernorm.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `h.0.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `h.0.self_attention.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `h.0.self_attention.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `h.0.self_attention.query_key_value.bias` | `blk.{L}.attn_qkv.bias` | reordered |  |
| `h.0.self_attention.query_key_value.weight` | `blk.{L}.attn_qkv.weight` | reordered |  |
| `h.1.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `h.1.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `h.1.mlp.dense_4h_to_h.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `h.1.mlp.dense_4h_to_h.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `h.1.mlp.dense_h_to_4h.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `h.1.mlp.dense_h_to_4h.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `h.1.post_attention_layernorm.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `h.1.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `h.1.self_attention.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `h.1.self_attention.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `h.1.self_attention.query_key_value.bias` | `blk.{L}.attn_qkv.bias` | reordered |  |
| `h.1.self_attention.query_key_value.weight` | `blk.{L}.attn_qkv.weight` | reordered |  |
| `ln_f.bias` | `output_norm.bias` | same order |  |
| `ln_f.weight` | `output_norm.weight` | same order |  |
| `word_embeddings.weight` | `token_embd.weight` | same order |  |
| `word_embeddings_layernorm.bias` | `token_embd_norm.bias` | same order |  |
| `word_embeddings_layernorm.weight` | `token_embd_norm.weight` | same order |  |

## CamembertModel (GGUF arch `bert`): CHECK

not carried: pooler.dense.bias, pooler.dense.weight

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `embeddings.position_embeddings.weight` | `position_embd.weight` | same order |  |
| `embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `pooler.dense.bias` | `-` | LOST (not in the GGUF) |  |
| `pooler.dense.weight` | `-` | LOST (not in the GGUF) |  |

## Cohere2MoeForCausalLM (GGUF arch `cohere2moe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=5, hidden_size=64, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## CohereForCausalLM (GGUF arch `command-r`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## DeepseekV2ForCausalLM (GGUF arch `deepseek2`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, n_routed_experts=8, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_k_b.weight` | hf axis 0 scattered rows -> reordered |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_v_b.weight` | hf axis 0 scattered rows -> same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## DeepseekV32ForCausalLM (GGUF arch `deepseek32`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.k_norm.bias` | `blk.{L}.indexer.k_norm.bias` | same order |  |
| `model.layers.{L}.self_attn.indexer.k_norm.weight` | `blk.{L}.indexer.k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.weights_proj.weight` | `blk.{L}.indexer.proj.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.wk.weight` | `blk.{L}.indexer.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.wq_b.weight` | `blk.{L}.indexer.attn_q_b.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_k_b.weight` | hf axis 0 scattered rows -> reordered |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_v_b.weight` | hf axis 0 scattered rows -> same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## DeepseekV3ForCausalLM (GGUF arch `deepseek2`): CHECK

not carried: model.layers.N.eh_proj.weight, model.layers.N.embed_tokens.weight, model.layers.N.enorm.weight, model.layers.N.hnorm.weight, model.layers.N.input_layernorm.weight, model.layers.N.mlp.experts.N.down_proj.weight, model.lay

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_k_b.weight` | hf axis 0 scattered rows -> reordered |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_v_b.weight` | hf axis 0 scattered rows -> same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.layers.{MTP}.eh_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.embed_tokens.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.enorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.hnorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.input_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.experts.{E}.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.experts.{E}.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.experts.{E}.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.gate.e_score_correction_bias` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.gate.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.shared_experts.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.shared_experts.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.mlp.shared_experts.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.post_attention_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.self_attn.kv_a_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.self_attn.kv_a_proj_with_mqa.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.self_attn.kv_b_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.self_attn.o_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.self_attn.q_a_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.self_attn.q_a_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.self_attn.q_b_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.shared_head.head.weight` | `-` | LOST (not in the GGUF) |  |
| `model.layers.{MTP}.shared_head.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## DistilBertForMaskedLM (GGUF arch `bert`): CHECK

not carried: vocab_layer_norm.bias, vocab_layer_norm.weight, vocab_projector.bias, vocab_transform.bias, vocab_transform.weight

Experts: dense

Tiny config used: tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `distilbert.embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `distilbert.embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `distilbert.embeddings.position_embeddings.weight` | `position_embd.weight` | same order |  |
| `distilbert.embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `distilbert.transformer.layer.0.attention.k_lin.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `distilbert.transformer.layer.0.attention.k_lin.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `distilbert.transformer.layer.0.attention.out_lin.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `distilbert.transformer.layer.0.attention.out_lin.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `distilbert.transformer.layer.0.attention.q_lin.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `distilbert.transformer.layer.0.attention.q_lin.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `distilbert.transformer.layer.0.attention.v_lin.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `distilbert.transformer.layer.0.attention.v_lin.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `distilbert.transformer.layer.0.ffn.lin1.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `distilbert.transformer.layer.0.ffn.lin1.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `distilbert.transformer.layer.0.ffn.lin2.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `distilbert.transformer.layer.0.ffn.lin2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `distilbert.transformer.layer.0.output_layer_norm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `distilbert.transformer.layer.0.output_layer_norm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `distilbert.transformer.layer.0.sa_layer_norm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `distilbert.transformer.layer.0.sa_layer_norm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `distilbert.transformer.layer.1.attention.k_lin.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `distilbert.transformer.layer.1.attention.k_lin.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `distilbert.transformer.layer.1.attention.out_lin.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `distilbert.transformer.layer.1.attention.out_lin.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `distilbert.transformer.layer.1.attention.q_lin.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `distilbert.transformer.layer.1.attention.q_lin.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `distilbert.transformer.layer.1.attention.v_lin.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `distilbert.transformer.layer.1.attention.v_lin.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `distilbert.transformer.layer.1.ffn.lin1.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `distilbert.transformer.layer.1.ffn.lin1.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `distilbert.transformer.layer.1.ffn.lin2.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `distilbert.transformer.layer.1.ffn.lin2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `distilbert.transformer.layer.1.output_layer_norm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `distilbert.transformer.layer.1.output_layer_norm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `distilbert.transformer.layer.1.sa_layer_norm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `distilbert.transformer.layer.1.sa_layer_norm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `vocab_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `vocab_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `vocab_projector.bias` | `-` | LOST (not in the GGUF) |  |
| `vocab_transform.bias` | `-` | LOST (not in the GGUF) |  |
| `vocab_transform.weight` | `-` | LOST (not in the GGUF) |  |

## DistilBertModel (GGUF arch `bert`): LOSSLESS

Experts: dense

Tiny config used: tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `embeddings.position_embeddings.weight` | `position_embd.weight` | same order |  |
| `embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `transformer.layer.0.attention.k_lin.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `transformer.layer.0.attention.k_lin.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `transformer.layer.0.attention.out_lin.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `transformer.layer.0.attention.out_lin.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `transformer.layer.0.attention.q_lin.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `transformer.layer.0.attention.q_lin.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `transformer.layer.0.attention.v_lin.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `transformer.layer.0.attention.v_lin.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `transformer.layer.0.ffn.lin1.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `transformer.layer.0.ffn.lin1.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `transformer.layer.0.ffn.lin2.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `transformer.layer.0.ffn.lin2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `transformer.layer.0.output_layer_norm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `transformer.layer.0.output_layer_norm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `transformer.layer.0.sa_layer_norm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `transformer.layer.0.sa_layer_norm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `transformer.layer.1.attention.k_lin.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `transformer.layer.1.attention.k_lin.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `transformer.layer.1.attention.out_lin.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `transformer.layer.1.attention.out_lin.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `transformer.layer.1.attention.q_lin.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `transformer.layer.1.attention.q_lin.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `transformer.layer.1.attention.v_lin.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `transformer.layer.1.attention.v_lin.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `transformer.layer.1.ffn.lin1.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `transformer.layer.1.ffn.lin1.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `transformer.layer.1.ffn.lin2.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `transformer.layer.1.ffn.lin2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `transformer.layer.1.output_layer_norm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `transformer.layer.1.output_layer_norm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `transformer.layer.1.sa_layer_norm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `transformer.layer.1.sa_layer_norm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |

## ErgoForCausalLM (GGUF arch `ergo`): NEAR-EXACT-GATES

bf16: 16 tensors off by at most 2.5e-06

Experts: 8 experts (tiny test); HF: ?; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `layers.{L}.attention.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `layers.{L}.attention.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `layers.{L}.attention.wo.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.attention.wqkv.weight` | `blk.{L}.attn_qkv.weight` | same order |  |
| `layers.{L}.attention_norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `layers.{L}.feed_forward.down.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.feed_forward.down_proj` | `blk.{L}.ffn_down_exps.weight` | transposed (last two axes) |  |
| `layers.{L}.feed_forward.expert_output_norm.scale` | `blk.{L}.ffn_post_exp_norm.weight` | same order |  |
| `layers.{L}.feed_forward.gate_kernel` | `blk.{L}.ffn_gate_inp.weight` | transposed (last two axes) |  |
| `layers.{L}.feed_forward.router_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `layers.{L}.feed_forward.shared_down_proj` | `blk.{L}.ffn_down_shexp.weight` | transposed (last two axes) |  |
| `layers.{L}.feed_forward.shared_expert_output_norm.scale` | `blk.{L}.ffn_post_shexp_norm.weight` | same order |  |
| `layers.{L}.feed_forward.shared_up_proj` | `blk.{L}.ffn_up_shexp.weight` | transposed (last two axes) |  |
| `layers.{L}.feed_forward.up.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.feed_forward.up_proj` | `blk.{L}.ffn_up_exps.weight` | transposed (last two axes) |  |
| `layers.{L}.ffn_norm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `layers.{L}.post_attention_norm.weight` | `blk.{L}.attn_resid_scale.weight` | same order | ergo-gate: post norm x sigmoid(w),inverse: ergo_gate_inverse(both) |
| `layers.{L}.post_attention_norm.weight` | `blk.{L}.post_attention_norm.weight` | same order | ergo-gate: post norm x sigmoid(w),inverse: ergo_gate_inverse(both) |
| `layers.{L}.post_attention_residual.scale` | `blk.{L}.attn_resid_scale.weight` | same order | ergo-gate: sqrt(1+sigmoid(w)) exp(-softplus(w)/2),inverse: ergo_gate_inverse(both) |
| `layers.{L}.post_attention_residual.scale` | `blk.{L}.post_attention_norm.weight` | same order | ergo-gate: sqrt(1+sigmoid(w)) exp(-softplus(w)/2),inverse: ergo_gate_inverse(both) |
| `layers.{L}.post_ffn_norm.weight` | `blk.{L}.ffn_resid_scale.weight` | same order | ergo-gate: post norm x sigmoid(w),inverse: ergo_gate_inverse(both) |
| `layers.{L}.post_ffn_norm.weight` | `blk.{L}.post_ffw_norm.weight` | same order | ergo-gate: post norm x sigmoid(w),inverse: ergo_gate_inverse(both) |
| `layers.{L}.post_ffn_residual.scale` | `blk.{L}.ffn_resid_scale.weight` | same order | ergo-gate: sqrt(1+sigmoid(w)) exp(-softplus(w)/2),inverse: ergo_gate_inverse(both) |
| `layers.{L}.post_ffn_residual.scale` | `blk.{L}.post_ffw_norm.weight` | same order | ergo-gate: sqrt(1+sigmoid(w)) exp(-softplus(w)/2),inverse: ergo_gate_inverse(both) |
| `norm.weight` | `output_norm.weight` | same order |  |
| `output.weight` | `output.weight` | same order |  |
| `tok_embeddings.weight` | `token_embd.weight` | same order |  |

## Ernie4_5ForCausalLM (GGUF arch `ernie4_5`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Ernie4_5_MoeForCausalLM (GGUF arch `ernie4_5-moe`): LOSSLESS

Experts: experts; HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.moe_statics.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Exaone4ForCausalLM (GGUF arch `exaone4`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=5, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Exaone4_5_ForConditionalGeneration (GGUF arch `exaone4`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'visual.merger.mlp.2.bias')

Experts: dense

Tiny config used: num_hidden_layers=5, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.attn.proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.attn.qkv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.attn.qkv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.mlp.down_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.mlp.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.mlp.gate_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.mlp.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.mlp.up_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.mlp.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.attn.proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.attn.proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.attn.qkv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.attn.qkv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.mlp.down_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.mlp.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.mlp.gate_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.mlp.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.mlp.up_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.mlp.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.blocks.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.merger.ln_q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.merger.mlp.0.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.merger.mlp.0.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.merger.mlp.2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.visual.merger.mlp.2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.visual.patch_embed.proj.weight` | `-` | LOST (not in the GGUF) |  |

## ExaoneMoeForCausalLM (GGUF arch `exaone-moe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=5, hidden_size=64, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## FalconMambaForCausalLM (GGUF arch `mamba`): NEAR-EXACT

bf16: 2 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `backbone.embeddings.weight` | `token_embd.weight` | same order |  |
| `backbone.layers.{L}.mixer.A_log` | `blk.{L}.ssm_a` | same order | -exp(x) |
| `backbone.layers.{L}.mixer.D` | `blk.{L}.ssm_d` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.bias` | `blk.{L}.ssm_conv1d.bias` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order |  |
| `backbone.layers.{L}.mixer.dt_proj.bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `backbone.layers.{L}.mixer.dt_proj.weight` | `blk.{L}.ssm_dt.weight` | same order |  |
| `backbone.layers.{L}.mixer.in_proj.weight` | `blk.{L}.ssm_in.weight` | same order |  |
| `backbone.layers.{L}.mixer.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `backbone.layers.{L}.mixer.x_proj.weight` | `blk.{L}.ssm_x.weight` | same order |  |
| `backbone.layers.{L}.norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `backbone.norm_f.weight` | `output_norm.weight` | same order |  |

## GPTBigCodeForCausalLM (GGUF arch `starcoder`): LOSSLESS

Experts: dense

Tiny config used: tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `transformer.h.0.attn.c_attn.bias` | `blk.{L}.attn_qkv.bias` | same order |  |
| `transformer.h.0.attn.c_attn.weight` | `blk.{L}.attn_qkv.weight` | same order |  |
| `transformer.h.0.attn.c_proj.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `transformer.h.0.attn.c_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `transformer.h.0.ln_1.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `transformer.h.0.ln_1.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `transformer.h.0.ln_2.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `transformer.h.0.ln_2.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `transformer.h.0.mlp.c_fc.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `transformer.h.0.mlp.c_fc.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `transformer.h.0.mlp.c_proj.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `transformer.h.0.mlp.c_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `transformer.h.1.attn.c_attn.bias` | `blk.{L}.attn_qkv.bias` | same order |  |
| `transformer.h.1.attn.c_attn.weight` | `blk.{L}.attn_qkv.weight` | same order |  |
| `transformer.h.1.attn.c_proj.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `transformer.h.1.attn.c_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `transformer.h.1.ln_1.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `transformer.h.1.ln_1.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `transformer.h.1.ln_2.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `transformer.h.1.ln_2.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `transformer.h.1.mlp.c_fc.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `transformer.h.1.mlp.c_fc.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `transformer.h.1.mlp.c_proj.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `transformer.h.1.mlp.c_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `transformer.ln_f.bias` | `output_norm.bias` | same order |  |
| `transformer.ln_f.weight` | `output_norm.weight` | same order |  |
| `transformer.wpe.weight` | `position_embd.weight` | same order |  |
| `transformer.wte.weight` | `token_embd.weight` | same order |  |

## Gemma2ForCausalLM (GGUF arch `gemma2`): NEAR-EXACT

bf16: 9 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order | x+1 |
| `model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order | x+1 |

## Gemma3ForCausalLM (GGUF arch `gemma3`): NEAR-EXACT

bf16: 34 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=6, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order | x+1 |
| `model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order | x+1 |

## Gemma3ForConditionalGeneration (GGUF arch `gemma3`): TEXT-NEAR-EXACT

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'vision_tower.embeddings.patch_embedding.bias'); bf16: 37 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=6, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `language_model.model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `language_model.model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order | x+1 |
| `language_model.model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order | x+1 |
| `language_model.model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order | x+1 |
| `multi_modal_projector.mm_input_projection_weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.mm_soft_emb_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.embeddings.patch_embedding.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.embeddings.patch_embedding.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.embeddings.position_embedding.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.k_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.attention.in_proj_bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.attention.in_proj_weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.attention.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.attention.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.layernorm.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.mlp.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.mlp.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.head.probe` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.post_layernorm.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.post_layernorm.weight` | `-` | LOST (not in the GGUF) |  |

## Gemma3TextModel (GGUF arch `gemma-embedding`): NEAR-EXACT

bf16: 35 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=6, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embed_tokens.weight` | `token_embd.weight` | same order |  |
| `layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order | x+1 |
| `layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order | x+1 |
| `layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `norm.weight` | `output_norm.weight` | same order | x+1 |

## Gemma4ForCausalLM (GGUF arch `gemma4`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=6, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.embed_tokens_per_layer.weight` | `per_layer_token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.layer_scalar` | `blk.{L}.layer_output_scale.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.per_layer_input_gate.weight` | `blk.{L}.inp_gate.weight` | same order |  |
| `model.layers.{L}.per_layer_projection.weight` | `blk.{L}.proj.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.post_per_layer_input_norm.weight` | `blk.{L}.post_norm.weight` | same order |  |
| `model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |
| `model.per_layer_model_projection.weight` | `per_layer_model_proj.weight` | same order |  |
| `model.per_layer_projection_norm.weight` | `per_layer_proj_norm.weight` | same order |  |

GGUF values with no HF source (made by the converter): rope_freqs.weight

## Gemma4ForCausalLM@moe (GGUF arch `gemma4`): LOSSLESS

Experts: 8 experts (tiny test); HF: fused 3-D tensors; GGUF: gate+up fused (ffn_gate_up_exps); gate_up split: same order

Tiny config used: num_hidden_layers=6, hidden_size=64, num_experts=8, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.embed_tokens_per_layer.weight` | `per_layer_token_embd.weight` | same order |  |
| `model.layers.{L}.experts.down_proj` | `blk.{L}.ffn_down_exps.weight` | same order |  |
| `model.layers.{L}.experts.gate_up_proj` | `blk.{L}.ffn_gate_up_exps.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.layer_scalar` | `blk.{L}.layer_output_scale.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.per_layer_input_gate.weight` | `blk.{L}.inp_gate.weight` | same order |  |
| `model.layers.{L}.per_layer_projection.weight` | `blk.{L}.proj.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm_1.weight` | `blk.{L}.post_ffw_norm_1.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm_2.weight` | `blk.{L}.post_ffw_norm_2.weight` | same order |  |
| `model.layers.{L}.post_per_layer_input_norm.weight` | `blk.{L}.post_norm.weight` | same order |  |
| `model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.pre_feedforward_layernorm_2.weight` | `blk.{L}.pre_ffw_norm_2.weight` | same order |  |
| `model.layers.{L}.router.per_expert_scale` | `blk.{L}.ffn_down_exps.scale` | same order |  |
| `model.layers.{L}.router.proj.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.router.scale` | `blk.{L}.ffn_gate_inp.scale` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |
| `model.per_layer_model_projection.weight` | `per_layer_model_proj.weight` | same order |  |
| `model.per_layer_projection_norm.weight` | `per_layer_proj_norm.weight` | same order |  |

GGUF values with no HF source (made by the converter): rope_freqs.weight

## Gemma4ForConditionalGeneration (GGUF arch `gemma4`): LOSSLESS

mmproj not made: AttributeError: 'NoneType' object has no attribute 'get'

Experts: dense

Tiny config used: num_hidden_layers=6, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.embed_tokens_per_layer.weight` | `per_layer_token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.layer_scalar` | `blk.{L}.layer_output_scale.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.per_layer_input_gate.weight` | `blk.{L}.inp_gate.weight` | same order |  |
| `model.language_model.layers.{L}.per_layer_projection.weight` | `blk.{L}.proj.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_per_layer_input_norm.weight` | `blk.{L}.post_norm.weight` | same order |  |
| `model.language_model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.language_model.per_layer_model_projection.weight` | `per_layer_model_proj.weight` | same order |  |
| `model.language_model.per_layer_projection_norm.weight` | `per_layer_proj_norm.weight` | same order |  |

GGUF values with no HF source (made by the converter): rope_freqs.weight

## GemmaForCausalLM (GGUF arch `gemma`): NEAR-EXACT

bf16: 5 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order | x+1 |

## Glm4ForCausalLM (GGUF arch `glm4`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.post_mlp_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.post_self_attn_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Glm4MoeForCausalLM (GGUF arch `glm4moe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.layers.{MTP}.eh_proj.weight` | `blk.{MTP}.nextn.eh_proj.weight` | same order |  |
| `model.layers.{MTP}.embed_tokens.weight` | `blk.{MTP}.nextn.embed_tokens.weight` | same order |  |
| `model.layers.{MTP}.enorm.weight` | `blk.{MTP}.nextn.enorm.weight` | same order |  |
| `model.layers.{MTP}.hnorm.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order |  |
| `model.layers.{MTP}.input_layernorm.weight` | `blk.{MTP}.attn_norm.weight` | same order |  |
| `model.layers.{MTP}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{MTP}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{MTP}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{MTP}.mlp.gate.e_score_correction_bias` | `blk.{MTP}.exp_probs_b.bias` | same order |  |
| `model.layers.{MTP}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{MTP}.mlp.shared_experts.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{MTP}.mlp.shared_experts.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{MTP}.mlp.shared_experts.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{MTP}.post_attention_layernorm.weight` | `blk.{MTP}.post_attention_norm.weight` | same order |  |
| `model.layers.{MTP}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `model.layers.{MTP}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `model.layers.{MTP}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `model.layers.{MTP}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `model.layers.{MTP}.shared_head.head.weight` | `blk.{MTP}.nextn.shared_head_head.weight` | same order |  |
| `model.layers.{MTP}.shared_head.norm.weight` | `blk.{MTP}.nextn.shared_head_norm.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Glm4MoeLiteForCausalLM (GGUF arch `deepseek2`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_k_b.weight` | hf axis 0 scattered rows -> reordered |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_v_b.weight` | hf axis 0 scattered rows -> same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Glm4vForConditionalGeneration (GGUF arch `glm4`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_mlp_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_self_attn_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.down_proj.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.mlp.gate_proj.weight` | `mmproj:v.blk.{L}.ffn_gate.weight` | same order |  |
| `model.visual.blocks.0.mlp.up_proj.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.down_proj.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.mlp.gate_proj.weight` | `mmproj:v.blk.{L}.ffn_gate.weight` | same order |  |
| `model.visual.blocks.1.mlp.up_proj.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.downsample.bias` | `mmproj:mm.patch_merger.bias` | same order |  |
| `model.visual.downsample.weight` | `mmproj:mm.patch_merger.weight` | same order |  |
| `model.visual.embeddings.position_embedding.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `model.visual.merger.down_proj.weight` | `mmproj:mm.down.weight` | same order |  |
| `model.visual.merger.gate_proj.weight` | `mmproj:mm.gate.weight` | same order |  |
| `model.visual.merger.post_projection_norm.bias` | `mmproj:mm.post_norm.bias` | same order |  |
| `model.visual.merger.post_projection_norm.weight` | `mmproj:mm.post_norm.weight` | same order |  |
| `model.visual.merger.proj.weight` | `mmproj:mm.model.fc.weight` | same order |  |
| `model.visual.merger.up_proj.weight` | `mmproj:mm.up.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.post_conv_layernorm.weight` | `mmproj:v.norm_embd.weight` | same order |  |
| `model.visual.post_layernorm.weight` | `mmproj:v.post_ln.weight` | same order |  |

## Glm4vMoeForConditionalGeneration (GGUF arch `glm4moe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.language_model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.down_proj.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.mlp.gate_proj.weight` | `mmproj:v.blk.{L}.ffn_gate.weight` | same order |  |
| `model.visual.blocks.0.mlp.up_proj.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.down_proj.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.mlp.gate_proj.weight` | `mmproj:v.blk.{L}.ffn_gate.weight` | same order |  |
| `model.visual.blocks.1.mlp.up_proj.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.downsample.bias` | `mmproj:mm.patch_merger.bias` | same order |  |
| `model.visual.downsample.weight` | `mmproj:mm.patch_merger.weight` | same order |  |
| `model.visual.embeddings.position_embedding.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `model.visual.merger.down_proj.weight` | `mmproj:mm.down.weight` | same order |  |
| `model.visual.merger.gate_proj.weight` | `mmproj:mm.gate.weight` | same order |  |
| `model.visual.merger.post_projection_norm.bias` | `mmproj:mm.post_norm.bias` | same order |  |
| `model.visual.merger.post_projection_norm.weight` | `mmproj:mm.post_norm.weight` | same order |  |
| `model.visual.merger.proj.weight` | `mmproj:mm.model.fc.weight` | same order |  |
| `model.visual.merger.up_proj.weight` | `mmproj:mm.up.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.post_conv_layernorm.weight` | `mmproj:v.norm_embd.weight` | same order |  |
| `model.visual.post_layernorm.weight` | `mmproj:v.post_ln.weight` | same order |  |

## GlmForCausalLM (GGUF arch `chatglm`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GlmMoeDsaForCausalLM (GGUF arch `glm-dsa`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.k_norm.bias` | `blk.{L}.indexer.k_norm.bias` | same order |  |
| `model.layers.{L}.self_attn.indexer.k_norm.weight` | `blk.{L}.indexer.k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.weights_proj.weight` | `blk.{L}.indexer.proj.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.wk.weight` | `blk.{L}.indexer.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.wq_b.weight` | `blk.{L}.indexer.attn_q_b.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_k_b.weight` | hf axis 0 scattered rows -> reordered |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_v_b.weight` | hf axis 0 scattered rows -> same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GlmOcrForConditionalGeneration (GGUF arch `glm4`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_mlp_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_self_attn_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.k_norm.weight` | `mmproj:v.blk.{L}.attn_k_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.q_norm.weight` | `mmproj:v.blk.{L}.attn_q_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.down_proj.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.down_proj.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.mlp.gate_proj.bias` | `mmproj:v.blk.{L}.ffn_gate.bias` | same order |  |
| `model.visual.blocks.0.mlp.gate_proj.weight` | `mmproj:v.blk.{L}.ffn_gate.weight` | same order |  |
| `model.visual.blocks.0.mlp.up_proj.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.up_proj.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.k_norm.weight` | `mmproj:v.blk.{L}.attn_k_norm.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.q_norm.weight` | `mmproj:v.blk.{L}.attn_q_norm.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.down_proj.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.down_proj.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.mlp.gate_proj.bias` | `mmproj:v.blk.{L}.ffn_gate.bias` | same order |  |
| `model.visual.blocks.1.mlp.gate_proj.weight` | `mmproj:v.blk.{L}.ffn_gate.weight` | same order |  |
| `model.visual.blocks.1.mlp.up_proj.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.up_proj.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.downsample.bias` | `mmproj:mm.patch_merger.bias` | same order |  |
| `model.visual.downsample.weight` | `mmproj:mm.patch_merger.weight` | same order |  |
| `model.visual.merger.down_proj.weight` | `mmproj:mm.down.weight` | same order |  |
| `model.visual.merger.gate_proj.weight` | `mmproj:mm.gate.weight` | same order |  |
| `model.visual.merger.post_projection_norm.bias` | `mmproj:mm.post_norm.bias` | same order |  |
| `model.visual.merger.post_projection_norm.weight` | `mmproj:mm.post_norm.weight` | same order |  |
| `model.visual.merger.proj.weight` | `mmproj:mm.model.fc.weight` | same order |  |
| `model.visual.merger.up_proj.weight` | `mmproj:mm.up.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.post_layernorm.weight` | `mmproj:v.post_ln.weight` | same order |  |

## GptOssForCausalLM (GGUF arch `gpt-oss`): LOSSLESS

Experts: 8 experts (tiny test); HF: fused 3-D tensors; GGUF: stacked ffn_gate/up/down_exps; gate_up split: hf axis 2 [0:191:2] / hf axis 2 [1:192:2]

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.down_proj` | `blk.{L}.ffn_down_exps.weight` | transposed (last two axes) |  |
| `model.layers.{L}.mlp.experts.down_proj_bias` | `blk.{L}.ffn_down_exps.bias` | same order |  |
| `model.layers.{L}.mlp.experts.gate_up_proj` | `blk.{L}.ffn_gate_exps.weight` | hf axis 2 [0:191:2] -> reordered |  |
| `model.layers.{L}.mlp.experts.gate_up_proj` | `blk.{L}.ffn_up_exps.weight` | hf axis 2 [1:192:2] -> reordered |  |
| `model.layers.{L}.mlp.experts.gate_up_proj_bias` | `blk.{L}.ffn_gate_exps.bias` | hf axis 1 [0:191:2] -> same order |  |
| `model.layers.{L}.mlp.experts.gate_up_proj_bias` | `blk.{L}.ffn_up_exps.bias` | hf axis 1 [1:192:2] -> same order |  |
| `model.layers.{L}.mlp.router.bias` | `blk.{L}.ffn_gate_inp.bias` | same order |  |
| `model.layers.{L}.mlp.router.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.sinks` | `blk.{L}.attn_sinks.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GraniteForCausalLM (GGUF arch `granite`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GraniteMoeForCausalLM (GGUF arch `granitemoe`): LOSSLESS

Experts: 8 experts (tiny test); HF: ?; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.input_linear.weight` | `blk.{L}.ffn_gate_exps.weight` | hf axis 1 [0:96] -> same order |  |
| `model.layers.{L}.block_sparse_moe.input_linear.weight` | `blk.{L}.ffn_up_exps.weight` | hf axis 1 [96:192] -> same order |  |
| `model.layers.{L}.block_sparse_moe.output_linear.weight` | `blk.{L}.ffn_down_exps.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.router.layer.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GraniteMoeHybridForCausalLM (GGUF arch `granitehybrid`): LOSSLESS-BF16

Experts: 8 experts (tiny test); HF: ?; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.input_linear.weight` | `blk.{L}.ffn_gate_exps.weight` | hf axis 1 [0:96] -> same order |  |
| `model.layers.{L}.block_sparse_moe.input_linear.weight` | `blk.{L}.ffn_up_exps.weight` | hf axis 1 [96:192] -> same order |  |
| `model.layers.{L}.block_sparse_moe.output_linear.weight` | `blk.{L}.ffn_down_exps.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.router.layer.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mamba.A_log` | `blk.{L}.ssm_a` | same order | -exp(x) |
| `model.layers.{L}.mamba.D` | `blk.{L}.ssm_d` | same order |  |
| `model.layers.{L}.mamba.conv1d.bias` | `blk.{L}.ssm_conv1d.bias` | same order |  |
| `model.layers.{L}.mamba.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order |  |
| `model.layers.{L}.mamba.dt_bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `model.layers.{L}.mamba.in_proj.weight` | `blk.{L}.ssm_in.weight` | same order |  |
| `model.layers.{L}.mamba.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.mamba.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.shared_mlp.input_linear.weight` | `blk.{L}.ffn_gate_shexp.weight` | hf axis 0 [0:1024] -> same order |  |
| `model.layers.{L}.shared_mlp.input_linear.weight` | `blk.{L}.ffn_up_shexp.weight` | hf axis 0 [1024:2048] -> same order |  |
| `model.layers.{L}.shared_mlp.output_linear.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GraniteMoeSWAForCausalLM (GGUF arch `granite_swa`): LOSSLESS

Experts: 8 experts (tiny test); HF: fused 3-D tensors; GGUF: gate+up fused (ffn_gate_up_exps); gate_up split: same order

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.experts.down_proj` | `blk.{L}.ffn_down_exps.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.experts.gate_up_proj` | `blk.{L}.ffn_gate_up_exps.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.router.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.sinks` | `blk.{L}.attn_sinks.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GraniteMoeSharedForCausalLM (GGUF arch `granitemoe`): LOSSLESS

Experts: 8 experts (tiny test); HF: ?; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.input_linear.weight` | `blk.{L}.ffn_gate_exps.weight` | hf axis 1 [0:96] -> same order |  |
| `model.layers.{L}.block_sparse_moe.input_linear.weight` | `blk.{L}.ffn_up_exps.weight` | hf axis 1 [96:192] -> same order |  |
| `model.layers.{L}.block_sparse_moe.output_linear.weight` | `blk.{L}.ffn_down_exps.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.router.layer.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## GraniteSWAForCausalLM (GGUF arch `granite_swa`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.sinks` | `blk.{L}.attn_sinks.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## HYV3ForCausalLM (GGUF arch `hy_v3`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.expert_bias` | `blk.{L}.exp_probs_b` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.router.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_mlp.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_mlp.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_mlp.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## HrmTextForCausalLM (GGUF arch `hrm_text`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.H_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_gate.weight` | hf axis 0 [0:64] -> same order |  |
| `model.H_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_k.weight` | hf axis 0 [128:192] -> same order |  |
| `model.H_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_q.weight` | hf axis 0 [64:128] -> same order |  |
| `model.H_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_v.weight` | hf axis 0 [192:256] -> same order |  |
| `model.H_module.layers.{L}.attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `model.H_module.layers.{L}.mlp.down_proj.weight` | `blk.{MTP}.ffn_down.weight` | same order |  |
| `model.H_module.layers.{L}.mlp.gate_up_proj.weight` | `blk.{MTP}.ffn_gate.weight` | hf axis 0 [0:96] -> same order |  |
| `model.H_module.layers.{L}.mlp.gate_up_proj.weight` | `blk.{MTP}.ffn_up.weight` | hf axis 0 [96:192] -> same order |  |
| `model.H_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_gate.weight` | hf axis 0 [0:64] -> same order |  |
| `model.H_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_k.weight` | hf axis 0 [128:192] -> same order |  |
| `model.H_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_q.weight` | hf axis 0 [64:128] -> same order |  |
| `model.H_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_v.weight` | hf axis 0 [192:256] -> same order |  |
| `model.H_module.layers.{MTP}.attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `model.H_module.layers.{MTP}.mlp.down_proj.weight` | `blk.{MTP}.ffn_down.weight` | same order |  |
| `model.H_module.layers.{MTP}.mlp.gate_up_proj.weight` | `blk.{MTP}.ffn_gate.weight` | hf axis 0 [0:96] -> same order |  |
| `model.H_module.layers.{MTP}.mlp.gate_up_proj.weight` | `blk.{MTP}.ffn_up.weight` | hf axis 0 [96:192] -> same order |  |
| `model.L_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{L}.attn_gate.weight` | hf axis 0 [0:64] -> same order |  |
| `model.L_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{L}.attn_k.weight` | hf axis 0 [128:192] -> same order |  |
| `model.L_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{L}.attn_q.weight` | hf axis 0 [64:128] -> same order |  |
| `model.L_module.layers.{L}.attn.gqkv_proj.weight` | `blk.{L}.attn_v.weight` | hf axis 0 [192:256] -> same order |  |
| `model.L_module.layers.{L}.attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.L_module.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.L_module.layers.{L}.mlp.gate_up_proj.weight` | `blk.{L}.ffn_gate.weight` | hf axis 0 [0:96] -> same order |  |
| `model.L_module.layers.{L}.mlp.gate_up_proj.weight` | `blk.{L}.ffn_up.weight` | hf axis 0 [96:192] -> same order |  |
| `model.L_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_gate.weight` | hf axis 0 [0:64] -> same order |  |
| `model.L_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_k.weight` | hf axis 0 [128:192] -> same order |  |
| `model.L_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_q.weight` | hf axis 0 [64:128] -> same order |  |
| `model.L_module.layers.{MTP}.attn.gqkv_proj.weight` | `blk.{MTP}.attn_v.weight` | hf axis 0 [192:256] -> same order |  |
| `model.L_module.layers.{MTP}.attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `model.L_module.layers.{MTP}.mlp.down_proj.weight` | `blk.{MTP}.ffn_down.weight` | same order |  |
| `model.L_module.layers.{MTP}.mlp.gate_up_proj.weight` | `blk.{MTP}.ffn_gate.weight` | hf axis 0 [0:96] -> same order |  |
| `model.L_module.layers.{MTP}.mlp.gate_up_proj.weight` | `blk.{MTP}.ffn_up.weight` | hf axis 0 [96:192] -> same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.z_L_init` | `hrm.z_l_init` | same order |  |

## Jais2ForCausalLM (GGUF arch `jais2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.bias` | `output_norm.bias` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## JambaForCausalLM (GGUF arch `jamba`): NEAR-EXACT

bf16: 2 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.final_layernorm.weight` | `output_norm.weight` | same order |  |
| `model.layers.{L}.feed_forward.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.feed_forward.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.feed_forward.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.feed_forward.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.feed_forward.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.feed_forward.router.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.feed_forward.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mamba.A_log` | `blk.{L}.ssm_a` | same order | -exp(x) |
| `model.layers.{L}.mamba.D` | `blk.{L}.ssm_d` | same order |  |
| `model.layers.{L}.mamba.b_layernorm.weight` | `blk.{L}.ssm_b_norm.weight` | same order |  |
| `model.layers.{L}.mamba.c_layernorm.weight` | `blk.{L}.ssm_c_norm.weight` | same order |  |
| `model.layers.{L}.mamba.conv1d.bias` | `blk.{L}.ssm_conv1d.bias` | same order |  |
| `model.layers.{L}.mamba.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order |  |
| `model.layers.{L}.mamba.dt_layernorm.weight` | `blk.{L}.ssm_dt_norm.weight` | same order |  |
| `model.layers.{L}.mamba.dt_proj.bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `model.layers.{L}.mamba.dt_proj.weight` | `blk.{L}.ssm_dt.weight` | same order |  |
| `model.layers.{L}.mamba.in_proj.weight` | `blk.{L}.ssm_in.weight` | same order |  |
| `model.layers.{L}.mamba.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `model.layers.{L}.mamba.x_proj.weight` | `blk.{L}.ssm_x.weight` | same order |  |
| `model.layers.{L}.pre_ff_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |

## JanusForConditionalGeneration (GGUF arch `llama`): TEXT-LOSSLESS

vision/audio tower not carried

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.aligner.fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.aligner.fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.aligner.hidden_layers.{L}.bias` | `mmproj:mm.1.bias` | same order |  |
| `model.aligner.hidden_layers.{L}.weight` | `mmproj:mm.1.weight` | same order |  |
| `model.generation_aligner.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.generation_aligner.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.generation_aligner.hidden_layers.{L}.bias` | `-` | LOST (not in the GGUF) |  |
| `model.generation_aligner.hidden_layers.{L}.weight` | `-` | LOST (not in the GGUF) |  |
| `model.generation_embeddings.weight` | `-` | LOST (not in the GGUF) |  |
| `model.generation_head.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.generation_head.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.generation_head.vision_head.bias` | `-` | LOST (not in the GGUF) |  |
| `model.generation_head.vision_head.weight` | `-` | LOST (not in the GGUF) |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.vision_model.embeddings.patch_embedding.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.vision_model.embeddings.patch_embedding.weight` | `mmproj:v.patch_embd.weight` | same order |  |
| `model.vision_model.embeddings.position_embedding.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.layer_norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.layer_norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.layer_norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.layer_norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.mlp.fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.mlp.fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.mlp.fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.mlp.fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.k_proj.bias` | `mmproj:v.blk.{L}.attn_k.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.k_proj.weight` | `mmproj:v.blk.{L}.attn_k.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.projection_layer.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.projection_layer.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.q_proj.bias` | `mmproj:v.blk.{L}.attn_q.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.q_proj.weight` | `mmproj:v.blk.{L}.attn_q.weight` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.v_proj.bias` | `mmproj:v.blk.{L}.attn_v.bias` | same order |  |
| `model.vision_model.encoder.layers.{L}.self_attn.v_proj.weight` | `mmproj:v.blk.{L}.attn_v.weight` | same order |  |
| `model.vision_model.post_layernorm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.vision_model.post_layernorm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.vqmodel.decoder.conv_in.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.conv_in.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.conv_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.conv_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.k.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.k.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.q.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.v.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.attn_1.v.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.mid.block_2.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.norm_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.norm_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.k.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.k.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.q.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.v.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.0.v.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.k.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.k.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.q.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.v.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.1.v.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.k.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.k.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.q.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.v.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.attn.2.v.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.2.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.2.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.2.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.2.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.2.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.2.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.block.2.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.0.upsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.nin_shortcut.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.nin_shortcut.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.block.2.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.upsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.1.upsample.conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.block.2.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.upsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.2.upsample.conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.nin_shortcut.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.nin_shortcut.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.block.2.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.upsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.3.upsample.conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.decoder.up.4.block.2.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.conv_in.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.conv_in.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.conv_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.conv_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.downsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.0.downsample.conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.downsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.1.downsample.conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.nin_shortcut.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.nin_shortcut.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.downsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.2.downsample.conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.downsample.conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.3.downsample.conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.k.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.k.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.q.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.v.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.0.v.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.k.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.k.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.q.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.v.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.attn.1.v.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.nin_shortcut.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.nin_shortcut.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.down.4.block.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.k.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.k.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.proj_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.proj_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.q.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.q.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.v.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.attn_1.v.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.mid.block_2.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.norm_out.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.encoder.norm_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.post_quant_conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.post_quant_conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.quant_conv.bias` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.quant_conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vqmodel.quantize.embedding.weight` | `-` | LOST (not in the GGUF) |  |

## Kolibri1ForCausalLM (GGUF arch `kolibri1`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=5, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.moe.router.expert_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.post_attn_norm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_ffn_norm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Lfm2ForCausalLM (GGUF arch `lfm2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.embedding_norm.weight` | `token_embd_norm.weight` | same order |  |
| `model.layers.{L}.feed_forward.w1.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.feed_forward.w2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.feed_forward.w3.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.ffn_norm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.operator_norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_layernorm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.out_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_layernorm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |

## Lfm2Model (GGUF arch `lfm2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embed_tokens.weight` | `token_embd.weight` | same order |  |
| `embedding_norm.weight` | `token_embd_norm.weight` | same order |  |
| `layers.{L}.feed_forward.w1.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `layers.{L}.feed_forward.w2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.feed_forward.w3.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.ffn_norm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `layers.{L}.operator_norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_layernorm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `layers.{L}.self_attn.out_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.self_attn.q_layernorm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |

## Lfm3ForCausalLM (GGUF arch `lfm3`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=5, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.embedding_norm.weight` | `output_norm.weight` | same order |  |
| `model.layers.{L}.conv.conv.weight` | `blk.{L}.shortconv.conv.weight` | same order |  |
| `model.layers.{L}.conv.in_proj.weight` | `blk.{L}.shortconv.in_proj.weight` | same order |  |
| `model.layers.{L}.conv.out_proj.weight` | `blk.{L}.shortconv.out_proj.weight` | same order |  |
| `model.layers.{L}.feed_forward.w1.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.feed_forward.w2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.feed_forward.w3.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.ffn_norm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.operator_norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.post_ffn_norm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.post_operator_norm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.gate_proj.weight` | `blk.{L}.attn_gate.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |

GGUF values with no HF source (made by the converter): rope_freqs.weight

## Lfm3VlForConditionalGeneration (GGUF arch `lfm3`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: KeyError: 'projector_layer_norm_eps')

Experts: dense

Tiny config used: num_hidden_layers=5, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.embedding_norm.weight` | `output_norm.weight` | same order |  |
| `model.language_model.layers.{L}.conv.conv.weight` | `blk.{L}.shortconv.conv.weight` | same order |  |
| `model.language_model.layers.{L}.conv.in_proj.weight` | `blk.{L}.shortconv.in_proj.weight` | same order |  |
| `model.language_model.layers.{L}.conv.out_proj.weight` | `blk.{L}.shortconv.out_proj.weight` | same order |  |
| `model.language_model.layers.{L}.feed_forward.w1.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.feed_forward.w2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.feed_forward.w3.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.ffn_norm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.operator_norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_ffn_norm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.language_model.layers.{L}.post_operator_norm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.gate_proj.weight` | `blk.{L}.attn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.multi_modal_projector.layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.linear_1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.linear_2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.linear_2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.embedding_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.conv.in_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.conv.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.conv.spatial_conv.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.feed_forward.w1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.feed_forward.w2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.feed_forward.w3.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.ffn_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.operator_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.self_attn.k_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.self_attn.q_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.vision_tower.patchifier.weight` | `-` | LOST (not in the GGUF) |  |

GGUF values with no HF source (made by the converter): rope_freqs.weight

## Llama4ForCausalLM (GGUF arch `llama4`): LOSSLESS

Experts: 8 experts (tiny test); HF: fused 3-D tensors; GGUF: stacked ffn_gate/up/down_exps; gate_up split: hf axis 2 [0:96] / hf axis 2 [96:192]; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_local_experts=8, num_experts_per_tok=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.feed_forward.experts.down_proj` | `blk.{L}.ffn_down_exps.weight` | transposed (last two axes) |  |
| `model.layers.{L}.feed_forward.experts.gate_up_proj` | `blk.{L}.ffn_gate_exps.weight` | hf axis 2 [0:96] -> reordered |  |
| `model.layers.{L}.feed_forward.experts.gate_up_proj` | `blk.{L}.ffn_up_exps.weight` | hf axis 2 [96:192] -> reordered |  |
| `model.layers.{L}.feed_forward.router.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.feed_forward.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.feed_forward.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.feed_forward.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Llama4ForConditionalGeneration (GGUF arch `llama4`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'vision_model.vision_adapter.mlp.fc2.weight')

Experts: 8 experts (tiny test); HF: fused 3-D tensors; GGUF: stacked ffn_gate/up/down_exps; gate_up split: hf axis 2 [0:96] / hf axis 2 [96:192]; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_local_experts=8, num_experts_per_tok=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `language_model.lm_head.weight` | `output.weight` | same order |  |
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.feed_forward.experts.down_proj` | `blk.{L}.ffn_down_exps.weight` | transposed (last two axes) |  |
| `language_model.model.layers.{L}.feed_forward.experts.gate_up_proj` | `blk.{L}.ffn_gate_exps.weight` | hf axis 2 [0:96] -> reordered |  |
| `language_model.model.layers.{L}.feed_forward.experts.gate_up_proj` | `blk.{L}.ffn_up_exps.weight` | hf axis 2 [96:192] -> reordered |  |
| `language_model.model.layers.{L}.feed_forward.router.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `language_model.model.layers.{L}.feed_forward.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `language_model.model.layers.{L}.feed_forward.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `language_model.model.layers.{L}.feed_forward.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order |  |
| `multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.class_embedding` | `-` | LOST (not in the GGUF) |  |
| `vision_model.layernorm_post.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.layernorm_post.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.layernorm_pre.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.layernorm_pre.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.input_layernorm.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.input_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.mlp.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.mlp.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.post_attention_layernorm.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.post_attention_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.k_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.o_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.o_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_model.model.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.patch_embedding.linear.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.positional_embedding_vlm` | `-` | LOST (not in the GGUF) |  |
| `vision_model.vision_adapter.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_model.vision_adapter.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |

## LlamaForCausalLM (GGUF arch `llama`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## LlamaModel (GGUF arch `llama`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embed_tokens.weight` | `token_embd.weight` | same order |  |
| `layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `norm.weight` | `output_norm.weight` | same order |  |

## LlavaForConditionalGeneration (GGUF arch `llama`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Unsupported model type: clip_vision_model)

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `language_model.lm_head.weight` | `output.weight` | same order |  |
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order |  |
| `multi_modal_projector.linear_1.bias` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_2.bias` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_2.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.embeddings.class_embedding` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.embeddings.patch_embedding.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.embeddings.position_embedding.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.layer_norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.k_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.encoder.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.post_layernorm.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.post_layernorm.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.pre_layrnorm.bias` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.pre_layrnorm.weight` | `-` | LOST (not in the GGUF) |  |

## Mamba2ForCausalLM (GGUF arch `mamba2`): NEAR-EXACT

bf16: 1 tensors off by at most 3.0e-08

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `backbone.embeddings.weight` | `token_embd.weight` | same order |  |
| `backbone.layers.{L}.mixer.A_log` | `blk.{L}.ssm_a` | same order | -exp(x) |
| `backbone.layers.{L}.mixer.D` | `blk.{L}.ssm_d` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.bias` | `blk.{L}.ssm_conv1d.bias` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order |  |
| `backbone.layers.{L}.mixer.dt_bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `backbone.layers.{L}.mixer.in_proj.weight` | `blk.{L}.ssm_in.weight` | same order |  |
| `backbone.layers.{L}.mixer.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `backbone.layers.{L}.mixer.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `backbone.layers.{L}.norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `backbone.norm_f.weight` | `output_norm.weight` | same order |  |
| `lm_head.weight` | `output.weight` | same order |  |

## MambaForCausalLM (GGUF arch `mamba`): NEAR-EXACT

bf16: 2 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `backbone.embeddings.weight` | `token_embd.weight` | same order |  |
| `backbone.layers.{L}.mixer.A_log` | `blk.{L}.ssm_a` | same order | -exp(x) |
| `backbone.layers.{L}.mixer.D` | `blk.{L}.ssm_d` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.bias` | `blk.{L}.ssm_conv1d.bias` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order |  |
| `backbone.layers.{L}.mixer.dt_proj.bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `backbone.layers.{L}.mixer.dt_proj.weight` | `blk.{L}.ssm_dt.weight` | same order |  |
| `backbone.layers.{L}.mixer.in_proj.weight` | `blk.{L}.ssm_in.weight` | same order |  |
| `backbone.layers.{L}.mixer.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `backbone.layers.{L}.mixer.x_proj.weight` | `blk.{L}.ssm_x.weight` | same order |  |
| `backbone.layers.{L}.norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `backbone.norm_f.weight` | `output_norm.weight` | same order |  |

## MellumForCausalLM (GGUF arch `mellum`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## MiniCPM3ForCausalLM (GGUF arch `minicpm3`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_kv_b.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## MiniCPMOcrForConditionalGeneration (GGUF arch `qwen35`): NEAR-EXACT

bf16: 12 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.language_model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order | x+1 |
| `model.merger.mlp.0.linear_1.bias` | `mmproj:mm.up.bias` | same order |  |
| `model.merger.mlp.0.linear_1.weight` | `mmproj:mm.up.weight` | same order |  |
| `model.merger.mlp.0.linear_2.bias` | `mmproj:mm.down.bias` | same order |  |
| `model.merger.mlp.0.linear_2.weight` | `mmproj:mm.down.weight` | same order |  |
| `model.merger.mlp.0.pre_norm.bias` | `mmproj:mm.input_norm.bias` | same order |  |
| `model.merger.mlp.0.pre_norm.weight` | `mmproj:mm.input_norm.weight` | same order |  |
| `model.vision_tower.embeddings.patch_embedding.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.vision_tower.embeddings.patch_embedding.weight` | `mmproj:v.patch_embd.weight` | same order |  |
| `model.vision_tower.embeddings.position_embedding.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.layer_norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.layer_norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.layer_norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.layer_norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.mlp.fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.mlp.fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.mlp.fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.mlp.fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.k_proj.bias` | `mmproj:v.blk.{L}.attn_k.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.k_proj.weight` | `mmproj:v.blk.{L}.attn_k.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.out_proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.out_proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.q_proj.bias` | `mmproj:v.blk.{L}.attn_q.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.q_proj.weight` | `mmproj:v.blk.{L}.attn_q.weight` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.v_proj.bias` | `mmproj:v.blk.{L}.attn_v.bias` | same order |  |
| `model.vision_tower.encoder.layers.{L}.self_attn.v_proj.weight` | `mmproj:v.blk.{L}.attn_v.weight` | same order |  |
| `model.vision_tower.post_layernorm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.vision_tower.post_layernorm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.vision_tower.vit_merger.layer_norm1.bias` | `mmproj:v.vit_merger.ln1.bias` | same order |  |
| `model.vision_tower.vit_merger.layer_norm1.weight` | `mmproj:v.vit_merger.ln1.weight` | same order |  |
| `model.vision_tower.vit_merger.linear_1.bias` | `mmproj:v.vit_merger.ds_ffn_up.bias` | same order |  |
| `model.vision_tower.vit_merger.linear_1.weight` | `mmproj:v.vit_merger.ds_ffn_up.weight` | same order |  |
| `model.vision_tower.vit_merger.linear_2.bias` | `mmproj:v.vit_merger.ds_ffn_down.bias` | same order |  |
| `model.vision_tower.vit_merger.linear_2.weight` | `mmproj:v.vit_merger.ds_ffn_down.weight` | same order |  |
| `model.vision_tower.vit_merger.pre_norm.bias` | `mmproj:v.vit_merger.ds_ln.bias` | same order |  |
| `model.vision_tower.vit_merger.pre_norm.weight` | `mmproj:v.vit_merger.ds_ln.weight` | same order |  |
| `model.vision_tower.vit_merger.self_attn.k_proj.bias` | `mmproj:v.vit_merger.attn_k.bias` | same order |  |
| `model.vision_tower.vit_merger.self_attn.k_proj.weight` | `mmproj:v.vit_merger.attn_k.weight` | same order |  |
| `model.vision_tower.vit_merger.self_attn.out_proj.bias` | `mmproj:v.vit_merger.attn_out.bias` | same order |  |
| `model.vision_tower.vit_merger.self_attn.out_proj.weight` | `mmproj:v.vit_merger.attn_out.weight` | same order |  |
| `model.vision_tower.vit_merger.self_attn.q_proj.bias` | `mmproj:v.vit_merger.attn_q.bias` | same order |  |
| `model.vision_tower.vit_merger.self_attn.q_proj.weight` | `mmproj:v.vit_merger.attn_q.weight` | same order |  |
| `model.vision_tower.vit_merger.self_attn.v_proj.bias` | `mmproj:v.vit_merger.attn_v.bias` | same order |  |
| `model.vision_tower.vit_merger.self_attn.v_proj.weight` | `mmproj:v.vit_merger.attn_v.weight` | same order |  |

## MiniMaxM2ForCausalLM (GGUF arch `minimax-m2`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.block_sparse_moe.experts.{E}.w1.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.block_sparse_moe.experts.{E}.w2.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.block_sparse_moe.experts.{E}.w3.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.block_sparse_moe.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Ministral3ForCausalLM (GGUF arch `mistral3`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Mistral3ForConditionalGeneration (GGUF arch `mistral3`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: FileNotFoundError: [Errno 2] No such file or directory: '<work>/)

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order |  |
| `multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_2.weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.patch_merger.merging_layer.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.ln_pre.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.patch_conv.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.attention.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.attention.o_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.attention.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.attention.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.attention_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.feed_forward.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.feed_forward.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.feed_forward.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `vision_tower.transformer.layers.{L}.ffn_norm.weight` | `-` | LOST (not in the GGUF) |  |

## MistralForCausalLM (GGUF arch `llama`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## MixtralForCausalLM (GGUF arch `llama`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.block_sparse_moe.experts.{E}.w1.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.block_sparse_moe.experts.{E}.w2.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.block_sparse_moe.experts.{E}.w3.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.block_sparse_moe.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## ModernBertModel (GGUF arch `modern-bert`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embeddings.norm.weight` | `token_embd_norm.weight` | same order |  |
| `embeddings.tok_embeddings.weight` | `token_embd.weight` | same order |  |
| `final_norm.weight` | `output_norm.weight` | same order |  |
| `layers.{L}.attn.Wo.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.attn.Wqkv.weight` | `blk.{L}.attn_qkv.weight` | same order |  |
| `layers.{L}.attn_norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `layers.{L}.mlp.Wi.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.mlp.Wo.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.mlp_norm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |

## MuseGlimmerAssistantModel (GGUF arch `dflash`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `encoder.fc.weight` | `fc.weight` | same order |  |
| `encoder.output_norm_enc.weight` | `enc.output_norm.weight` | same order |  |
| `layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `norm.weight` | `output_norm.weight` | same order |  |

## MuseGlimmerForConditionalGeneration (GGUF arch `muse-glimmer`): TEXT-NEAR-EXACT

vision/audio tower not carried; bf16: 16 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.pre_feedforward_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.gate_proj.weight` | `blk.{L}.attn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.vision_adapter.fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.vision_adapter.fc2.weight` | `mmproj:mm.1.weight` | same order |  |
| `model.vision_projection.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.vision_tower.layers.{L}.attn.k_proj.bias` | `mmproj:v.blk.{L}.attn_k.bias` | reordered |  |
| `model.vision_tower.layers.{L}.attn.k_proj.weight` | `mmproj:v.blk.{L}.attn_k.weight` | reordered |  |
| `model.vision_tower.layers.{L}.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.vision_tower.layers.{L}.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.vision_tower.layers.{L}.attn.q_proj.bias` | `mmproj:v.blk.{L}.attn_q.bias` | reordered |  |
| `model.vision_tower.layers.{L}.attn.q_proj.weight` | `mmproj:v.blk.{L}.attn_q.weight` | reordered |  |
| `model.vision_tower.layers.{L}.attn.v_proj.bias` | `mmproj:v.blk.{L}.attn_v.bias` | same order |  |
| `model.vision_tower.layers.{L}.attn.v_proj.weight` | `mmproj:v.blk.{L}.attn_v.weight` | same order |  |
| `model.vision_tower.layers.{L}.mlp.fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.vision_tower.layers.{L}.mlp.fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.vision_tower.layers.{L}.mlp.fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.vision_tower.layers.{L}.mlp.fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.vision_tower.layers.{L}.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.vision_tower.layers.{L}.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.vision_tower.layers.{L}.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.vision_tower.layers.{L}.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.vision_tower.ln_post.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.vision_tower.ln_post.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.vision_tower.ln_pre.bias` | `mmproj:v.pre_ln.bias` | same order |  |
| `model.vision_tower.ln_pre.weight` | `mmproj:v.pre_ln.weight` | same order |  |
| `model.vision_tower.patch_embedder.patch_embedding.weight` | `mmproj:v.patch_embd.weight` | hf axis 0 scattered rows; hf axis 1 scattered rows -> reordered | -x |
| `model.vision_tower.patch_embedder.position_embedding_table.weight` | `mmproj:v.position_embd.weight` | same order |  |

GGUF values with no HF source (made by the converter): blk.{L}.attn_k_norm.weight, blk.{L}.attn_q_norm.weight, mmproj:v.patch_embd.weight

## NemotronHForCausalLM (GGUF arch `nemotron_h_moe`): NEAR-EXACT

bf16: 1 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; shared expert(s)

Tiny config used: hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `backbone.embeddings.weight` | `token_embd.weight` | same order |  |
| `backbone.layers.{L}.mixer.A_log` | `blk.{L}.ssm_a` | same order | -exp(x) |
| `backbone.layers.{L}.mixer.D` | `blk.{L}.ssm_d` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.bias` | `blk.{L}.ssm_conv1d.bias` | same order |  |
| `backbone.layers.{L}.mixer.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order |  |
| `backbone.layers.{L}.mixer.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `backbone.layers.{L}.mixer.dt_bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `backbone.layers.{L}.mixer.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `backbone.layers.{L}.mixer.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `backbone.layers.{L}.mixer.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `backbone.layers.{L}.mixer.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `backbone.layers.{L}.mixer.in_proj.weight` | `blk.{L}.ssm_in.weight` | same order |  |
| `backbone.layers.{L}.mixer.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `backbone.layers.{L}.mixer.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `backbone.layers.{L}.mixer.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `backbone.layers.{L}.mixer.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `backbone.layers.{L}.mixer.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `backbone.layers.{L}.mixer.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `backbone.layers.{L}.mixer.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `backbone.layers.{L}.mixer.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `backbone.layers.{L}.mixer.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `backbone.layers.{L}.norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `backbone.norm_f.weight` | `output_norm.weight` | same order |  |
| `lm_head.weight` | `output.weight` | same order |  |

## Olmo2ForCausalLM (GGUF arch `olmo2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Olmo3ForCausalLM (GGUF arch `olmo2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.post_feedforward_layernorm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## OlmoForCausalLM (GGUF arch `olmo`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |

## OlmoeForCausalLM (GGUF arch `olmoe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## PaddleOCRVLForConditionalGeneration (GGUF arch `paddleocr`): TEXT-LOSSLESS

vision/audio tower not carried

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `mlp_AR.linear_1.bias` | `-` | LOST (not in the GGUF) |  |
| `mlp_AR.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `mlp_AR.linear_2.bias` | `-` | LOST (not in the GGUF) |  |
| `mlp_AR.linear_2.weight` | `-` | LOST (not in the GGUF) |  |
| `mlp_AR.pre_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `mlp_AR.pre_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |
| `visual.vision_model.embeddings.patch_embedding.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.embeddings.patch_embedding.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.embeddings.position_embedding.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.layer_norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.layer_norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.layer_norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.layer_norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.mlp.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.mlp.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.k_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.encoder.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.post_layernorm.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.vision_model.post_layernorm.weight` | `-` | LOST (not in the GGUF) |  |

## Phi3ForCausalLM (GGUF arch `phi3`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.qkv_proj.weight` | `blk.{L}.attn_qkv.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## PhiForCausalLM (GGUF arch `phi2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.bias` | `output.bias` | same order |  |
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.final_layernorm.bias` | `output_norm.bias` | same order |  |
| `model.final_layernorm.weight` | `output_norm.weight` | same order |  |
| `model.layers.{L}.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.fc1.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `model.layers.{L}.mlp.fc1.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.mlp.fc2.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `model.layers.{L}.mlp.fc2.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.self_attn.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `model.layers.{L}.self_attn.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |

## Qwen2AudioForConditionalGeneration (GGUF arch `qwen2`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'audio_tower.conv2.bias')

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `audio_tower.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.embed_positions.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.final_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.final_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `language_model.lm_head.weight` | `output.weight` | same order |  |
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order |  |
| `multi_modal_projector.linear.bias` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear.weight` | `-` | LOST (not in the GGUF) |  |

## Qwen2ForCausalLM (GGUF arch `qwen2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Qwen2Model (GGUF arch `qwen2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embed_tokens.weight` | `token_embd.weight` | same order |  |
| `layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `norm.weight` | `output_norm.weight` | same order |  |

## Qwen2MoeForCausalLM (GGUF arch `qwen2moe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Qwen2VLForConditionalGeneration (GGUF arch `qwen2vl`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'visual.merger.mlp.2.bias')

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |
| `visual.blocks.0.attn.proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.attn.proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.attn.qkv.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.attn.qkv.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.qkv.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.qkv.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.norm1.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.norm2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.ln_q.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.ln_q.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.0.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.0.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.patch_embed.proj.weight` | `-` | LOST (not in the GGUF) |  |

## Qwen2_5_VLForConditionalGeneration (GGUF arch `qwen2vl`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'visual.merger.mlp.2.bias')

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |
| `visual.blocks.0.attn.proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.attn.proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.attn.qkv.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.attn.qkv.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.down_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.gate_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.up_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.mlp.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.0.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.qkv.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.attn.qkv.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.down_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.gate_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.up_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.mlp.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.norm1.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.blocks.1.norm2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.ln_q.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.0.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.0.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.2.bias` | `-` | LOST (not in the GGUF) |  |
| `visual.merger.mlp.2.weight` | `-` | LOST (not in the GGUF) |  |
| `visual.patch_embed.proj.weight` | `-` | LOST (not in the GGUF) |  |

## Qwen3ASRForConditionalGeneration (GGUF arch `qwen3vl`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: KeyError: 'thinker_config')

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.audio_tower.conv2d1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.conv2d1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.conv2d2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.conv2d2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.conv2d3.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.conv2d3.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.conv_out.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.final_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.final_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.k_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.layers.{L}.self_attn_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.ln_post.bias` | `-` | LOST (not in the GGUF) |  |
| `model.audio_tower.ln_post.weight` | `-` | LOST (not in the GGUF) |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.multi_modal_projector.linear_1.bias` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.linear_2.bias` | `-` | LOST (not in the GGUF) |  |
| `model.multi_modal_projector.linear_2.weight` | `-` | LOST (not in the GGUF) |  |

## Qwen3ForCausalLM (GGUF arch `qwen3`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Qwen3Model (GGUF arch `qwen3`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embed_tokens.weight` | `token_embd.weight` | same order |  |
| `layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `norm.weight` | `output_norm.weight` | same order |  |

## Qwen3MoeForCausalLM (GGUF arch `qwen3moe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Qwen3NextForCausalLM (GGUF arch `qwen3next`): NEAR-EXACT

bf16: 18 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | same order | -exp(x) |
| `model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order |  |
| `model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `model.layers.{L}.linear_attn.in_proj_ba.weight` | `blk.{L}.ssm_ba.weight` | same order |  |
| `model.layers.{L}.linear_attn.in_proj_qkvz.weight` | `blk.{L}.attn_gate.weight` | hf axis 0 scattered rows -> same order |  |
| `model.layers.{L}.linear_attn.in_proj_qkvz.weight` | `blk.{L}.attn_qkv.weight` | hf axis 0 scattered rows -> reordered |  |
| `model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order | x+1 |
| `mtp.fc.weight` | `blk.{MTP}.nextn.eh_proj.weight` | same order |  |
| `mtp.layers.{L}.input_layernorm.weight` | `blk.{MTP}.attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{MTP}.ffn_gate_inp_shexp.weight` | same order |  |
| `mtp.layers.{L}.post_attention_layernorm.weight` | `blk.{MTP}.post_attention_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.norm.weight` | `blk.{MTP}.nextn.shared_head_norm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen3VLForConditionalGeneration (GGUF arch `qwen3vl`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc1.bias` | `mmproj:v.deepstack.1.fc1.bias` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc1.weight` | `mmproj:v.deepstack.1.fc1.weight` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc2.bias` | `mmproj:v.deepstack.1.fc2.bias` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc2.weight` | `mmproj:v.deepstack.1.fc2.weight` | same order |  |
| `model.visual.deepstack_merger_list.0.norm.bias` | `mmproj:v.deepstack.1.norm.bias` | same order |  |
| `model.visual.deepstack_merger_list.0.norm.weight` | `mmproj:v.deepstack.1.norm.weight` | same order |  |
| `model.visual.merger.linear_fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.visual.merger.linear_fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.visual.merger.linear_fc2.bias` | `mmproj:mm.2.bias` | same order |  |
| `model.visual.merger.linear_fc2.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.visual.merger.norm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.visual.merger.norm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.pos_embed.weight` | `mmproj:v.position_embd.weight` | same order |  |

## Qwen3VLMoeForConditionalGeneration (GGUF arch `qwen3vlmoe`): LOSSLESS

Experts: 8 experts (tiny test); HF: fused 3-D tensors; GGUF: stacked ffn_gate/up/down_exps; gate_up split: hf axis 2 [0:32] / hf axis 2 [32:64]

Tiny config used: num_hidden_layers=2, hidden_size=64, num_local_experts=8, num_experts_per_tok=2, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.experts.down_proj` | `blk.{L}.ffn_down_exps.weight` | transposed (last two axes) |  |
| `model.language_model.layers.{L}.mlp.experts.gate_up_proj` | `blk.{L}.ffn_gate_exps.weight` | hf axis 2 [0:32] -> reordered |  |
| `model.language_model.layers.{L}.mlp.experts.gate_up_proj` | `blk.{L}.ffn_up_exps.weight` | hf axis 2 [32:64] -> reordered |  |
| `model.language_model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc1.bias` | `mmproj:v.deepstack.1.fc1.bias` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc1.weight` | `mmproj:v.deepstack.1.fc1.weight` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc2.bias` | `mmproj:v.deepstack.1.fc2.bias` | same order |  |
| `model.visual.deepstack_merger_list.0.linear_fc2.weight` | `mmproj:v.deepstack.1.fc2.weight` | same order |  |
| `model.visual.deepstack_merger_list.0.norm.bias` | `mmproj:v.deepstack.1.norm.bias` | same order |  |
| `model.visual.deepstack_merger_list.0.norm.weight` | `mmproj:v.deepstack.1.norm.weight` | same order |  |
| `model.visual.merger.linear_fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.visual.merger.linear_fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.visual.merger.linear_fc2.bias` | `mmproj:mm.2.bias` | same order |  |
| `model.visual.merger.linear_fc2.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.visual.merger.norm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.visual.merger.norm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.pos_embed.weight` | `mmproj:v.position_embd.weight` | same order |  |

## Qwen3_5ForCausalLM (GGUF arch `qwen35`): NEAR-EXACT

bf16: 18 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order | x+1 |
| `mtp.fc.weight` | `blk.{MTP}.nextn.eh_proj.weight` | same order |  |
| `mtp.layers.{L}.input_layernorm.weight` | `blk.{MTP}.attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp.down_proj.weight` | `blk.{MTP}.ffn_down.weight` | same order |  |
| `mtp.layers.{L}.mlp.gate_proj.weight` | `blk.{MTP}.ffn_gate.weight` | same order |  |
| `mtp.layers.{L}.mlp.up_proj.weight` | `blk.{MTP}.ffn_up.weight` | same order |  |
| `mtp.layers.{L}.post_attention_layernorm.weight` | `blk.{MTP}.post_attention_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.norm.weight` | `blk.{MTP}.nextn.shared_head_norm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen3_5ForConditionalGeneration (GGUF arch `qwen35`): NEAR-EXACT

bf16: 19 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.language_model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order | x+1 |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.merger.linear_fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.visual.merger.linear_fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.visual.merger.linear_fc2.bias` | `mmproj:mm.2.bias` | same order |  |
| `model.visual.merger.linear_fc2.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.visual.merger.norm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.visual.merger.norm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.pos_embed.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `mtp.fc.weight` | `blk.{MTP}.nextn.eh_proj.weight` | same order |  |
| `mtp.layers.{L}.input_layernorm.weight` | `blk.{MTP}.attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp.down_proj.weight` | `blk.{MTP}.ffn_down.weight` | same order |  |
| `mtp.layers.{L}.mlp.gate_proj.weight` | `blk.{MTP}.ffn_gate.weight` | same order |  |
| `mtp.layers.{L}.mlp.up_proj.weight` | `blk.{MTP}.ffn_up.weight` | same order |  |
| `mtp.layers.{L}.post_attention_layernorm.weight` | `blk.{MTP}.post_attention_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.norm.weight` | `blk.{MTP}.nextn.shared_head_norm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen3_5MoeForCausalLM (GGUF arch `qwen35moe`): NEAR-EXACT

bf16: 18 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order | x+1 |
| `mtp.fc.weight` | `blk.{MTP}.nextn.eh_proj.weight` | same order |  |
| `mtp.layers.{L}.input_layernorm.weight` | `blk.{MTP}.attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{MTP}.ffn_gate_inp_shexp.weight` | same order |  |
| `mtp.layers.{L}.post_attention_layernorm.weight` | `blk.{MTP}.post_attention_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.norm.weight` | `blk.{MTP}.nextn.shared_head_norm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen3_5MoeForConditionalGeneration (GGUF arch `qwen35moe`): NEAR-EXACT

bf16: 17 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.language_model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.language_model.norm.weight` | `output_norm.weight` | same order | x+1 |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.merger.linear_fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.visual.merger.linear_fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.visual.merger.linear_fc2.bias` | `mmproj:mm.2.bias` | same order |  |
| `model.visual.merger.linear_fc2.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.visual.merger.norm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.visual.merger.norm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.pos_embed.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `mtp.fc.weight` | `blk.{MTP}.nextn.eh_proj.weight` | same order |  |
| `mtp.layers.{L}.input_layernorm.weight` | `blk.{MTP}.attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{MTP}.ffn_gate_inp_shexp.weight` | same order |  |
| `mtp.layers.{L}.post_attention_layernorm.weight` | `blk.{MTP}.post_attention_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.norm.weight` | `blk.{MTP}.nextn.shared_head_norm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen3_5TextModel (GGUF arch `qwen35`): NEAR-EXACT

bf16: 12 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embed_tokens.weight` | `token_embd.weight` | same order |  |
| `layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order | x+1 |
| `layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order | x+1 |
| `layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `norm.weight` | `output_norm.weight` | same order | x+1 |

## Qwen4ExpForCausalLM (GGUF arch `qwen4exp`): NEAR-EXACT

bf16: 24 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.hyper_connection_mixer.hc_norm.weight` | `output_hc_norm.weight` | same order | x+1 |
| `model.hyper_connection_mixer.input_mix_weight_down.weight` | `output_hc_down.weight` | same order |  |
| `model.hyper_connection_mixer.input_mix_weight_up.weight` | `output_hc_up.weight` | same order |  |
| `model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{L}.hc_attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_attn_up.weight` | same order |  |
| `model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{L}.hc_ffn_norm.weight` | same order | x+1 |
| `model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_ffn_up.weight` | same order |  |
| `model.layers.{L}.ple.conv1d.weight` | `blk.{L}.ple_conv1d.weight` | same order |  |
| `model.layers.{L}.ple.key_proj.weight` | `blk.{L}.ple_key.weight` | same order |  |
| `model.layers.{L}.ple.norm_conv.weight` | `blk.{L}.ple_norm_conv.weight` | same order | x+1 |
| `model.layers.{L}.ple.norm_key.weight` | `blk.{L}.ple_norm_key.weight` | same order | x+1 |
| `model.layers.{L}.ple.norm_query.weight` | `blk.{L}.ple_norm_query.weight` | same order | x+1 |
| `model.layers.{L}.ple.ple_embedding.layer_multipliers` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [0:2496] of 4992 |  |
| `model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [2496:4992] of 4992 |  |
| `model.layers.{L}.ple.ple_embedding.ngram_heads_offsets` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.layers.{L}.ple.ple_embedding.ngram_heads_vocab_sizes` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.layers.{L}.ple.value_proj.weight` | `blk.{L}.ple_value.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `model.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{L}.indexer.k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{L}.indexer.q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `mtp.fc_embedding.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.fc_hidden.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `blk.{MTP}.nextn.hc_head_norm.weight` | same order | x+1 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `blk.{MTP}.nextn.hc_head_down.weight` | same order |  |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `blk.{MTP}.nextn.hc_head_up.weight` | same order |  |
| `mtp.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_attn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{MTP}.ffn_gate_inp_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_ffn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_ffn_up.weight` | same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{MTP}.indexer.k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{MTP}.indexer.q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen4ExpForConditionalGeneration (GGUF arch `qwen4exp`): NEAR-EXACT

bf16: 27 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | `output_hc_norm.weight` | same order | x+1 |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | `output_hc_down.weight` | same order |  |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | `output_hc_up.weight` | same order |  |
| `model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{L}.hc_attn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_attn_up.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.language_model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{L}.hc_ffn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.ple.conv1d.weight` | `blk.{L}.ple_conv1d.weight` | same order |  |
| `model.language_model.layers.{L}.ple.key_proj.weight` | `blk.{L}.ple_key.weight` | same order |  |
| `model.language_model.layers.{L}.ple.norm_conv.weight` | `blk.{L}.ple_norm_conv.weight` | same order | x+1 |
| `model.language_model.layers.{L}.ple.norm_key.weight` | `blk.{L}.ple_norm_key.weight` | same order | x+1 |
| `model.language_model.layers.{L}.ple.norm_query.weight` | `blk.{L}.ple_norm_query.weight` | same order | x+1 |
| `model.language_model.layers.{L}.ple.ple_embedding.layer_multipliers` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [0:2496] of 4992 |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [2496:4992] of 4992 |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_heads_offsets` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_heads_vocab_sizes` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.language_model.layers.{L}.ple.value_proj.weight` | `blk.{L}.ple_value.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{L}.indexer.k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{L}.indexer.q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.merger.linear_fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.visual.merger.linear_fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.visual.merger.linear_fc2.bias` | `mmproj:mm.2.bias` | same order |  |
| `model.visual.merger.linear_fc2.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.visual.merger.norm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.visual.merger.norm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.pos_embed.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `mtp.fc_embedding.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.fc_hidden.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `blk.{MTP}.nextn.hc_head_norm.weight` | same order | x+1 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `blk.{MTP}.nextn.hc_head_down.weight` | same order |  |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `blk.{MTP}.nextn.hc_head_up.weight` | same order |  |
| `mtp.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_attn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{MTP}.ffn_gate_inp_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_ffn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_ffn_up.weight` | same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{MTP}.indexer.k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{MTP}.indexer.q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen4ForCausalLM (GGUF arch `qwen4exp`): NEAR-EXACT

bf16: 23 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.hyper_connection_mixer.hc_norm.weight` | `output_hc_norm.weight` | same order | x+1 |
| `model.hyper_connection_mixer.input_mix_weight_down.weight` | `output_hc_down.weight` | same order |  |
| `model.hyper_connection_mixer.input_mix_weight_up.weight` | `output_hc_up.weight` | same order |  |
| `model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{L}.hc_attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_attn_up.weight` | same order |  |
| `model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{L}.hc_ffn_norm.weight` | same order | x+1 |
| `model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_ffn_up.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `model.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{L}.indexer.k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{L}.indexer.q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `mtp.fc_embedding.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.fc_hidden.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `blk.{MTP}.nextn.hc_head_norm.weight` | same order | x+1 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `blk.{MTP}.nextn.hc_head_down.weight` | same order |  |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `blk.{MTP}.nextn.hc_head_up.weight` | same order |  |
| `mtp.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_attn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp.down_proj.weight` | `blk.{MTP}.ffn_down.weight` | same order |  |
| `mtp.layers.{L}.mlp.gate_proj.weight` | `blk.{MTP}.ffn_gate.weight` | same order |  |
| `mtp.layers.{L}.mlp.up_proj.weight` | `blk.{MTP}.ffn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_ffn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_ffn_up.weight` | same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{MTP}.indexer.k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{MTP}.indexer.q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen4ForConditionalGeneration (GGUF arch `qwen4exp`): NEAR-EXACT

bf16: 23 tensors off by at most 6.0e-08

Experts: dense

Tiny config used: num_hidden_layers=4, hidden_size=64, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | `output_hc_norm.weight` | same order | x+1 |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | `output_hc_down.weight` | same order |  |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | `output_hc_up.weight` | same order |  |
| `model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{L}.hc_attn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_attn_up.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.language_model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{L}.hc_ffn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{L}.indexer.k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{L}.indexer.q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.merger.linear_fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.visual.merger.linear_fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.visual.merger.linear_fc2.bias` | `mmproj:mm.2.bias` | same order |  |
| `model.visual.merger.linear_fc2.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.visual.merger.norm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.visual.merger.norm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.pos_embed.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `mtp.fc_embedding.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.fc_hidden.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `blk.{MTP}.nextn.hc_head_norm.weight` | same order | x+1 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `blk.{MTP}.nextn.hc_head_down.weight` | same order |  |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `blk.{MTP}.nextn.hc_head_up.weight` | same order |  |
| `mtp.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_attn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp.down_proj.weight` | `blk.{MTP}.ffn_down.weight` | same order |  |
| `mtp.layers.{L}.mlp.gate_proj.weight` | `blk.{MTP}.ffn_gate.weight` | same order |  |
| `mtp.layers.{L}.mlp.up_proj.weight` | `blk.{MTP}.ffn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_ffn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_ffn_up.weight` | same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{MTP}.indexer.k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{MTP}.indexer.q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen4MoeForCausalLM (GGUF arch `qwen4exp`): NEAR-EXACT

bf16: 24 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.hyper_connection_mixer.hc_norm.weight` | `output_hc_norm.weight` | same order | x+1 |
| `model.hyper_connection_mixer.input_mix_weight_down.weight` | `output_hc_down.weight` | same order |  |
| `model.hyper_connection_mixer.input_mix_weight_up.weight` | `output_hc_up.weight` | same order |  |
| `model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{L}.hc_attn_norm.weight` | same order | x+1 |
| `model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_attn_up.weight` | same order |  |
| `model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{L}.hc_ffn_norm.weight` | same order | x+1 |
| `model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_ffn_up.weight` | same order |  |
| `model.layers.{L}.ple.conv1d.weight` | `blk.{L}.ple_conv1d.weight` | same order |  |
| `model.layers.{L}.ple.key_proj.weight` | `blk.{L}.ple_key.weight` | same order |  |
| `model.layers.{L}.ple.norm_conv.weight` | `blk.{L}.ple_norm_conv.weight` | same order | x+1 |
| `model.layers.{L}.ple.norm_key.weight` | `blk.{L}.ple_norm_key.weight` | same order | x+1 |
| `model.layers.{L}.ple.norm_query.weight` | `blk.{L}.ple_norm_query.weight` | same order | x+1 |
| `model.layers.{L}.ple.ple_embedding.layer_multipliers` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [0:2496] of 4992 |  |
| `model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [2496:4992] of 4992 |  |
| `model.layers.{L}.ple.ple_embedding.ngram_heads_offsets` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.layers.{L}.ple.ple_embedding.ngram_heads_vocab_sizes` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.layers.{L}.ple.value_proj.weight` | `blk.{L}.ple_value.weight` | same order |  |
| `model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `model.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{L}.indexer.k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{L}.indexer.q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `mtp.fc_embedding.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.fc_hidden.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `blk.{MTP}.nextn.hc_head_norm.weight` | same order | x+1 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `blk.{MTP}.nextn.hc_head_down.weight` | same order |  |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `blk.{MTP}.nextn.hc_head_up.weight` | same order |  |
| `mtp.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_attn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{MTP}.ffn_gate_inp_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_ffn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_ffn_up.weight` | same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{MTP}.indexer.k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{MTP}.indexer.q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## Qwen4MoeForConditionalGeneration (GGUF arch `qwen4exp`): NEAR-EXACT

bf16: 27 tensors off by at most 6.0e-08

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=4, hidden_size=64, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=48, mtp_num_hidden_layers=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.language_model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | `output_hc_norm.weight` | same order | x+1 |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | `output_hc_down.weight` | same order |  |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | `output_hc_up.weight` | same order |  |
| `model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{L}.hc_attn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_attn_up.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.A_log` | `blk.{L}.ssm_a` | reordered | -exp(x) |
| `model.language_model.layers.{L}.linear_attn.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.dt_bias` | `blk.{L}.ssm_dt.bias` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_a.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_b.weight` | `blk.{L}.ssm_beta_alpha.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.in_proj_z.weight` | `blk.{L}.attn_qkv_gate.weight` | reordered |  |
| `model.language_model.layers.{L}.linear_attn.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.language_model.layers.{L}.linear_attn.out_proj.weight` | `blk.{L}.ssm_out.weight` | reordered |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.language_model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{L}.ffn_gate_inp_shexp.weight` | same order |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{L}.hc_ffn_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{L}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{L}.hc_ffn_up.weight` | same order |  |
| `model.language_model.layers.{L}.ple.conv1d.weight` | `blk.{L}.ple_conv1d.weight` | same order |  |
| `model.language_model.layers.{L}.ple.key_proj.weight` | `blk.{L}.ple_key.weight` | same order |  |
| `model.language_model.layers.{L}.ple.norm_conv.weight` | `blk.{L}.ple_norm_conv.weight` | same order | x+1 |
| `model.language_model.layers.{L}.ple.norm_key.weight` | `blk.{L}.ple_norm_key.weight` | same order | x+1 |
| `model.language_model.layers.{L}.ple.norm_query.weight` | `blk.{L}.ple_norm_query.weight` | same order | x+1 |
| `model.language_model.layers.{L}.ple.ple_embedding.layer_multipliers` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [0:2496] of 4992 |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight` | `per_layer_token_embd.weight` | same order, gguf flat [2496:4992] of 4992 |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_heads_offsets` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_heads_vocab_sizes` | `-` | non-float (kept as GGUF metadata or dropped; check KV) |  |
| `model.language_model.layers.{L}.ple.value_proj.weight` | `blk.{L}.ple_value.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{L}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{L}.indexer.k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{L}.indexer.q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `blk.{L}.attn_k_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `blk.{L}.attn_q_norm.weight` | same order | x+1 |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.visual.blocks.0.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.0.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.0.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.0.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.0.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.0.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.0.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.0.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.0.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.blocks.1.attn.proj.bias` | `mmproj:v.blk.{L}.attn_out.bias` | same order |  |
| `model.visual.blocks.1.attn.proj.weight` | `mmproj:v.blk.{L}.attn_out.weight` | same order |  |
| `model.visual.blocks.1.attn.qkv.bias` | `mmproj:v.blk.{L}.attn_qkv.bias` | same order |  |
| `model.visual.blocks.1.attn.qkv.weight` | `mmproj:v.blk.{L}.attn_qkv.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.bias` | `mmproj:v.blk.{L}.ffn_up.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc1.weight` | `mmproj:v.blk.{L}.ffn_up.weight` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.bias` | `mmproj:v.blk.{L}.ffn_down.bias` | same order |  |
| `model.visual.blocks.1.mlp.linear_fc2.weight` | `mmproj:v.blk.{L}.ffn_down.weight` | same order |  |
| `model.visual.blocks.1.norm1.bias` | `mmproj:v.blk.{L}.ln1.bias` | same order |  |
| `model.visual.blocks.1.norm1.weight` | `mmproj:v.blk.{L}.ln1.weight` | same order |  |
| `model.visual.blocks.1.norm2.bias` | `mmproj:v.blk.{L}.ln2.bias` | same order |  |
| `model.visual.blocks.1.norm2.weight` | `mmproj:v.blk.{L}.ln2.weight` | same order |  |
| `model.visual.merger.linear_fc1.bias` | `mmproj:mm.0.bias` | same order |  |
| `model.visual.merger.linear_fc1.weight` | `mmproj:mm.0.weight` | same order |  |
| `model.visual.merger.linear_fc2.bias` | `mmproj:mm.2.bias` | same order |  |
| `model.visual.merger.linear_fc2.weight` | `mmproj:mm.2.weight` | same order |  |
| `model.visual.merger.norm.bias` | `mmproj:v.post_ln.bias` | same order |  |
| `model.visual.merger.norm.weight` | `mmproj:v.post_ln.weight` | same order |  |
| `model.visual.patch_embed.proj.bias` | `mmproj:v.patch_embd.bias` | same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight` | hf axis 2 scattered rows -> same order |  |
| `model.visual.patch_embed.proj.weight` | `mmproj:v.patch_embd.weight.1` | hf axis 2 scattered rows -> same order |  |
| `model.visual.pos_embed.weight` | `mmproj:v.position_embd.weight` | same order |  |
| `mtp.fc_embedding.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.fc_hidden.weight` | `blk.{MTP}.nextn.eh_proj.weight` | reordered |  |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `blk.{MTP}.nextn.hc_head_norm.weight` | same order | x+1 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `blk.{MTP}.nextn.hc_head_down.weight` | same order |  |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `blk.{MTP}.nextn.hc_head_up.weight` | same order |  |
| `mtp.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_attn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_attn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_attn_up.weight` | same order |  |
| `mtp.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{MTP}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{MTP}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{MTP}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `mtp.layers.{L}.mlp.gate.weight` | `blk.{MTP}.ffn_gate_inp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `blk.{MTP}.ffn_down_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `blk.{MTP}.ffn_gate_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `blk.{MTP}.ffn_up_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `blk.{MTP}.ffn_gate_inp_shexp.weight` | same order |  |
| `mtp.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [2048:3072] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `blk.{MTP}.hc_ffn_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `blk.{MTP}.hc_ffn_down_inject.weight` | same order, gguf flat [0:2048] of 3072 |  |
| `mtp.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `blk.{MTP}.hc_ffn_up.weight` | same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.k_proj.weight` | hf axis 0 [32:48] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `blk.{MTP}.indexer.q_proj.weight` | hf axis 0 [0:32] -> same order |  |
| `mtp.layers.{L}.self_attn.indexer.k_layernorm.weight` | `blk.{MTP}.indexer.k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.indexer.q_layernorm.weight` | `blk.{MTP}.indexer.q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_norm.weight` | `blk.{MTP}.attn_k_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `blk.{MTP}.attn_k.weight` | same order |  |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `blk.{MTP}.attn_output.weight` | same order |  |
| `mtp.layers.{L}.self_attn.q_norm.weight` | `blk.{MTP}.attn_q_norm.weight` | same order | x+1 |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `blk.{MTP}.attn_q.weight` | same order |  |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `blk.{MTP}.attn_v.weight` | same order |  |
| `mtp.pre_fc_norm_embedding.weight` | `blk.{MTP}.nextn.enorm.weight` | same order | x+1 |
| `mtp.pre_fc_norm_hidden.weight` | `blk.{MTP}.nextn.hnorm.weight` | same order | x+1 |

## RobertaForSequenceClassification (GGUF arch `bert`): CHECK

not carried: roberta.embeddings.position_embeddings.weight; bf16: 1 tensors off by at most inf

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `classifier.dense.bias` | `cls.bias` | same order |  |
| `classifier.dense.weight` | `cls.weight` | same order |  |
| `classifier.out_proj.bias` | `cls.output.bias` | same order |  |
| `classifier.out_proj.weight` | `cls.output.weight` | same order |  |
| `roberta.embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `roberta.embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `roberta.embeddings.position_embeddings.weight` | `position_embd.weight` | hf axis 0 [2:512] -> same order |  |
| `roberta.embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `roberta.embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `roberta.encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `roberta.encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `roberta.encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `roberta.encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `roberta.encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `roberta.encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `roberta.encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `roberta.encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `roberta.encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `roberta.encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `roberta.encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `roberta.encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `roberta.encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `roberta.encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `roberta.encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `roberta.encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `roberta.encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `roberta.encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `roberta.encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `roberta.encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `roberta.encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `roberta.encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `roberta.encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `roberta.encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `roberta.encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `roberta.encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `roberta.encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `roberta.encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `roberta.encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `roberta.encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `roberta.encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `roberta.encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |

## RobertaModel (GGUF arch `bert`): CHECK

not carried: embeddings.position_embeddings.weight, pooler.dense.bias, pooler.dense.weight; bf16: 1 tensors off by at most inf

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `embeddings.position_embeddings.weight` | `position_embd.weight` | hf axis 0 [2:512] -> same order |  |
| `embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `pooler.dense.bias` | `-` | LOST (not in the GGUF) |  |
| `pooler.dense.weight` | `-` | LOST (not in the GGUF) |  |

## SeedOssForCausalLM (GGUF arch `seed_oss`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## SmolLM3ForCausalLM (GGUF arch `smollm3`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## SolarOpenForCausalLM (GGUF arch `glm4moe`): LOSSLESS

Experts: 8 experts (tiny test); HF: one tensor per expert; GGUF: stacked ffn_gate/up/down_exps; shared expert(s)

Tiny config used: num_hidden_layers=2, hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.experts.{E}.down_proj.weight` | `blk.{L}.ffn_down_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` | `blk.{L}.ffn_gate_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.experts.{E}.up_proj.weight` | `blk.{L}.ffn_up_exps.weight` | same order, expert {E}'s slot in the stack |  |
| `model.layers.{L}.mlp.gate.e_score_correction_bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## StableLmForCausalLM (GGUF arch `stablelm`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.bias` | `output_norm.bias` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## Starcoder2ForCausalLM (GGUF arch `starcoder2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.bias` | `blk.{L}.attn_norm.bias` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.c_fc.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `model.layers.{L}.mlp.c_fc.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.mlp.c_proj.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `model.layers.{L}.mlp.c_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.bias` | `blk.{L}.ffn_norm.bias` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.k_proj.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_proj.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.self_attn.v_proj.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.norm.bias` | `output_norm.bias` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |

## T5EncoderModel (GGUF arch `t5encoder`): LOSSLESS

Experts: dense

Tiny config used: tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `encoder.block.0.layer.0.SelfAttention.k.weight` | `enc.blk.{L}.attn_k.weight` | same order |  |
| `encoder.block.0.layer.0.SelfAttention.o.weight` | `enc.blk.{L}.attn_o.weight` | same order |  |
| `encoder.block.0.layer.0.SelfAttention.q.weight` | `enc.blk.{L}.attn_q.weight` | same order |  |
| `encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight` | `enc.blk.{L}.attn_rel_b.weight` | same order |  |
| `encoder.block.0.layer.0.SelfAttention.v.weight` | `enc.blk.{L}.attn_v.weight` | same order |  |
| `encoder.block.0.layer.0.layer_norm.weight` | `enc.blk.{L}.attn_norm.weight` | same order |  |
| `encoder.block.0.layer.1.DenseReluDense.wi.weight` | `enc.blk.{L}.ffn_up.weight` | same order |  |
| `encoder.block.0.layer.1.DenseReluDense.wo.weight` | `enc.blk.{L}.ffn_down.weight` | same order |  |
| `encoder.block.0.layer.1.layer_norm.weight` | `enc.blk.{L}.ffn_norm.weight` | same order |  |
| `encoder.block.1.layer.0.SelfAttention.k.weight` | `enc.blk.{L}.attn_k.weight` | same order |  |
| `encoder.block.1.layer.0.SelfAttention.o.weight` | `enc.blk.{L}.attn_o.weight` | same order |  |
| `encoder.block.1.layer.0.SelfAttention.q.weight` | `enc.blk.{L}.attn_q.weight` | same order |  |
| `encoder.block.1.layer.0.SelfAttention.v.weight` | `enc.blk.{L}.attn_v.weight` | same order |  |
| `encoder.block.1.layer.0.layer_norm.weight` | `enc.blk.{L}.attn_norm.weight` | same order |  |
| `encoder.block.1.layer.1.DenseReluDense.wi.weight` | `enc.blk.{L}.ffn_up.weight` | same order |  |
| `encoder.block.1.layer.1.DenseReluDense.wo.weight` | `enc.blk.{L}.ffn_down.weight` | same order |  |
| `encoder.block.1.layer.1.layer_norm.weight` | `enc.blk.{L}.ffn_norm.weight` | same order |  |
| `encoder.final_layer_norm.weight` | `enc.output_norm.weight` | same order |  |
| `shared.weight` | `token_embd.weight` | same order |  |

## VoxtralForConditionalGeneration (GGUF arch `llama`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'audio_tower.conv2.bias')

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=False

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `audio_tower.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.embed_positions.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc1.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc1.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc2.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.fc2.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.final_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.final_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.out_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.out_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn_layer_norm.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `language_model.lm_head.weight` | `output.weight` | same order |  |
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order |  |
| `multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_2.weight` | `-` | LOST (not in the GGUF) |  |

## VoxtralRealtimeForConditionalGeneration (GGUF arch `mistral3`): TEXT-LOSSLESS

vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'audio_tower.embedder.conv2.bias')

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `audio_tower.embedder.conv1.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.embedder.conv1.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.embedder.conv2.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.embedder.conv2.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.final_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.mlp.down_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.mlp.down_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.mlp.gate_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.mlp.up_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.k_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.o_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.o_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.q_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.bias` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn.v_proj.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.layers.{L}.self_attn_layer_norm.weight` | `-` | LOST (not in the GGUF) |  |
| `audio_tower.norm.weight` | `-` | LOST (not in the GGUF) |  |
| `language_model.model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `language_model.model.layers.{L}.ada_rms_norm.linear1.weight` | `blk.{L}.ffn_norm_ada_down.weight` | same order |  |
| `language_model.model.layers.{L}.ada_rms_norm.linear2.weight` | `blk.{L}.ffn_norm_ada_up.weight` | same order |  |
| `language_model.model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `language_model.model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `language_model.model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `language_model.model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | reordered |  |
| `language_model.model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `language_model.model.norm.weight` | `output_norm.weight` | same order |  |
| `multi_modal_projector.linear_1.weight` | `-` | LOST (not in the GGUF) |  |
| `multi_modal_projector.linear_2.weight` | `-` | LOST (not in the GGUF) |  |

## XLMRobertaForSequenceClassification (GGUF arch `bert`): CHECK

not carried: roberta.embeddings.position_embeddings.weight; bf16: 1 tensors off by at most inf

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `classifier.dense.bias` | `cls.bias` | same order |  |
| `classifier.dense.weight` | `cls.weight` | same order |  |
| `classifier.out_proj.bias` | `cls.output.bias` | same order |  |
| `classifier.out_proj.weight` | `cls.output.weight` | same order |  |
| `roberta.embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `roberta.embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `roberta.embeddings.position_embeddings.weight` | `position_embd.weight` | hf axis 0 [2:512] -> same order |  |
| `roberta.embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `roberta.embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `roberta.encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `roberta.encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `roberta.encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `roberta.encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `roberta.encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `roberta.encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `roberta.encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `roberta.encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `roberta.encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `roberta.encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `roberta.encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `roberta.encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `roberta.encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `roberta.encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `roberta.encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `roberta.encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `roberta.encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `roberta.encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `roberta.encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `roberta.encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `roberta.encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `roberta.encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `roberta.encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `roberta.encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `roberta.encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `roberta.encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `roberta.encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `roberta.encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `roberta.encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `roberta.encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `roberta.encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `roberta.encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |

## XLMRobertaModel (GGUF arch `bert`): CHECK

not carried: embeddings.position_embeddings.weight, pooler.dense.bias, pooler.dense.weight; bf16: 1 tensors off by at most inf

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `embeddings.LayerNorm.bias` | `token_embd_norm.bias` | same order |  |
| `embeddings.LayerNorm.weight` | `token_embd_norm.weight` | same order |  |
| `embeddings.position_embeddings.weight` | `position_embd.weight` | hf axis 0 [2:512] -> same order |  |
| `embeddings.token_type_embeddings.weight` | `token_types.weight` | same order |  |
| `embeddings.word_embeddings.weight` | `token_embd.weight` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.0.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.0.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.0.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.0.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.0.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.0.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.0.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.0.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.0.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.0.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.0.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.0.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.0.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.0.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.0.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.bias` | `blk.{L}.attn_output_norm.bias` | same order |  |
| `encoder.layer.1.attention.output.LayerNorm.weight` | `blk.{L}.attn_output_norm.weight` | same order |  |
| `encoder.layer.1.attention.output.dense.bias` | `blk.{L}.attn_output.bias` | same order |  |
| `encoder.layer.1.attention.output.dense.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `encoder.layer.1.attention.self.key.bias` | `blk.{L}.attn_k.bias` | same order |  |
| `encoder.layer.1.attention.self.key.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `encoder.layer.1.attention.self.query.bias` | `blk.{L}.attn_q.bias` | same order |  |
| `encoder.layer.1.attention.self.query.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `encoder.layer.1.attention.self.value.bias` | `blk.{L}.attn_v.bias` | same order |  |
| `encoder.layer.1.attention.self.value.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `encoder.layer.1.intermediate.dense.bias` | `blk.{L}.ffn_up.bias` | same order |  |
| `encoder.layer.1.intermediate.dense.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `encoder.layer.1.output.LayerNorm.bias` | `blk.{L}.layer_output_norm.bias` | same order |  |
| `encoder.layer.1.output.LayerNorm.weight` | `blk.{L}.layer_output_norm.weight` | same order |  |
| `encoder.layer.1.output.dense.bias` | `blk.{L}.ffn_down.bias` | same order |  |
| `encoder.layer.1.output.dense.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `pooler.dense.bias` | `-` | LOST (not in the GGUF) |  |
| `pooler.dense.weight` | `-` | LOST (not in the GGUF) |  |

## YoutuForCausalLM (GGUF arch `deepseek2`): LOSSLESS

Experts: dense

Tiny config used: num_hidden_layers=2, hidden_size=64, tie_word_embeddings=True

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_k_b.weight` | hf axis 0 scattered rows -> reordered |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_v_b.weight` | hf axis 0 scattered rows -> same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |


## Dory2ForCausalLM (GGUF arch `dory2`): NEAR-EXACT

Added by hand (0489, Dec 24): transformers has no class, so this is NVIDIA's real release (BF16, revision d6a003a0), converted
and compared with NVIDIA's own GGUF: every tensor bit for bit, `ssm_a` within 1.2e-7. `{L}` is the real layer (0 to 51), not the pass.

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.layers.{L}.mixer.A_log` | `blk.{L}.ssm_a` | same order | -exp(x),inverse: log(-y) |
| `model.layers.{L}.mixer.a_proj.weight` | `blk.{L}.ssm_alpha.weight` | same order |  |
| `model.layers.{L}.mixer.b_proj.weight` | `blk.{L}.ssm_beta.weight` | same order |  |
| `model.layers.{L}.mixer.conv1d.weight` | `blk.{L}.ssm_conv1d.weight` | same order | squeeze(1) |
| `model.layers.{L}.mixer.dt_bias` | `blk.{L}.ssm_dt.bias` | same order |  |
| `model.layers.{L}.mixer.k_proj.weight` | `blk.{L}.attn_k.weight` | same order |  |
| `model.layers.{L}.mixer.norm.weight` | `blk.{L}.ssm_norm.weight` | same order |  |
| `model.layers.{L}.mixer.out_proj.weight` | `blk.{L}.ssm_out.weight` | same order |  |
| `model.layers.{L}.mixer.q_proj.weight` | `blk.{L}.attn_q.weight` | same order |  |
| `model.layers.{L}.mixer.v_proj.weight` | `blk.{L}.attn_v.weight` | same order |  |
| `model.layers.{L}.mixer.z_proj.weight` | `blk.{L}.attn_gate.weight` | same order |  |
| `model.layers.{L}.norm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mixer.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mixer.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.mixer.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.loop_conditioning.adapter_gate.bias` | `blk.{L}.loop_adapter_gate.bias` | same order |  |
| `model.layers.{L}.loop_conditioning.adapter_gate.weight` | `blk.{L}.loop_adapter_gate.weight` | same order |  |
| `model.layers.{L}.loop_conditioning.beta_head.bias` | `blk.{L}.loop_beta.bias` | same order |  |
| `model.layers.{L}.loop_conditioning.beta_head.weight` | `blk.{L}.loop_beta.weight` | same order |  |
| `model.layers.{L}.loop_conditioning.down_proj.weight` | `blk.{L}.loop_adapter_down.weight` | same order |  |
| `model.layers.{L}.loop_conditioning.gamma_head.bias` | `blk.{L}.loop_gamma.bias` | same order |  |
| `model.layers.{L}.loop_conditioning.gamma_head.weight` | `blk.{L}.loop_gamma.weight` | same order |  |
| `model.layers.{L}.loop_conditioning.gate_head.bias` | `blk.{L}.loop_gate.bias` | same order |  |
| `model.layers.{L}.loop_conditioning.gate_head.weight` | `blk.{L}.loop_gate.weight` | same order |  |
| `model.layers.{L}.loop_conditioning.up_proj.weight` | `blk.{L}.loop_adapter_up.weight` | same order |  |
| `model.loop_conditioner.mlp.0.bias` | `loop_cond_up.bias` | same order |  |
| `model.loop_conditioner.mlp.0.weight` | `loop_cond_up.weight` | same order |  |
| `model.loop_conditioner.mlp.2.bias` | `loop_cond_down.bias` | same order |  |
| `model.loop_conditioner.mlp.2.weight` | `loop_cond_down.weight` | same order |  |
| `model.loop_seam.entry_beta.bias` | `loop_entry_beta.bias` | same order |  |
| `model.loop_seam.entry_beta.weight` | `loop_entry_beta.weight` | same order |  |
| `model.loop_seam.entry_gamma.bias` | `loop_entry_gamma.bias` | same order |  |
| `model.loop_seam.entry_gamma.weight` | `loop_entry_gamma.weight` | same order |  |
| `model.loop_seam.entry_norm.weight` | `loop_entry_norm.weight` | same order |  |
| `model.loop_seam.exit_gate.bias` | `loop_exit_gate.bias` | same order |  |
| `model.loop_seam.exit_gate.weight` | `loop_exit_gate.weight` | same order |  |
| `model.loop_seam.input_mix.bias` | `loop_input_mix.bias` | same order |  |
| `model.loop_seam.input_mix.weight` | `loop_input_mix.weight` | same order |  |
| `model.norm_f.weight` | `output_norm.weight` | same order |  |
| `model.state_update.base_alpha_raw` | `state_alpha.weight` | same order |  |
| `model.state_update.proj.bias` | `state_update.bias` | same order |  |
| `model.state_update.proj.weight` | `state_update.weight` | same order |  |

## HYV4FlashForConditionalGeneration (GGUF arch `hy_v4_flash`): NEAR-EXACT

Added by hand (0490, Dec 24): transformers has no class, so the rows come from the converter itself on a tiny random brain with
the real layout. Experts: 512, stacked in both; a shared expert. `ffn_*_exps` work in the latent width, the router and the
shared expert at full width.

| HF tensor | GGUF tensor | layout | transform |
|---|---|---|---|
| `lm_head.weight` | `output.weight` | same order |  |
| `model.embed_tokens.weight` | `token_embd.weight` | same order |  |
| `model.hc_head.hc_head_base` | `output_hc_base.weight` | same order |  |
| `model.hc_head.hc_head_fn` | `output_hc_fn.weight` | same order |  |
| `model.hc_head.hc_head_scale` | `output_hc_scale.weight` | same order |  |
| `model.layers.{L}.engram_layer.lookup_per_head_norms.{0..15}.weight` | `blk.{L}.engram_lookup_norm.weight` | merged | stacked by head |
| `model.layers.{L}.engram_layer.norm_key.{0..3}.weight, norm_query.{0..3}.weight` | `blk.{L}.engram_gate.weight` | merged | key x query for each stream (folded: only the product is used, so any split with the same product runs the same) |
| `model.layers.{L}.engram_layer.unified_per_hc_scales.{0..3}` | `blk.{L}.engram_hc_scale.weight` | merged | stacked by stream |
| `model.layers.{L}.engram_layer.unified_pre_gamma` | `blk.{L}.engram_pre_gamma.weight` | same order |  |
| `model.layers.{L}.engram_layer.key_projs.{0..3}.bias, value_proj.bias` | `blk.{L}.engram_kv_b.weight` | merged | stacked in this order |
| `model.layers.{L}.engram_layer.key_projs.{0..3}.weight, value_proj.weight` | `blk.{L}.engram_kv.weight` | merged | joined by row in this order |
| `model.layers.{L}.hc_attn_layer.hc_pre.hc_base` | `blk.{L}.hc_attn_base.weight` | same order |  |
| `model.layers.{L}.hc_attn_layer.hc_pre.hc_fn` | `blk.{L}.hc_attn_fn.weight` | same order |  |
| `model.layers.{L}.hc_attn_layer.hc_pre.hc_scale` | `blk.{L}.hc_attn_scale.weight` | same order |  |
| `model.layers.{L}.hc_mlp_layer.hc_pre.hc_base` | `blk.{L}.hc_ffn_base.weight` | same order |  |
| `model.layers.{L}.hc_mlp_layer.hc_pre.hc_fn` | `blk.{L}.hc_ffn_fn.weight` | same order |  |
| `model.layers.{L}.hc_mlp_layer.hc_pre.hc_scale` | `blk.{L}.hc_ffn_scale.weight` | same order |  |
| `model.layers.{L}.input_layernorm.weight` | `blk.{L}.attn_norm.weight` | same order |  |
| `model.layers.{L}.mlp.combine_output_norm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | same order |  |
| `model.layers.{L}.mlp.experts.down_proj` | `blk.{L}.ffn_down_exps.weight` | same order |  |
| `model.layers.{L}.mlp.experts.gate_up_proj` | `blk.{L}.ffn_gate_exps.weight` | split | rows [0:n_ff_exp] of each expert |
| `model.layers.{L}.mlp.experts.gate_up_proj` | `blk.{L}.ffn_up_exps.weight` | split | rows [n_ff_exp:] of each expert |
| `model.layers.{L}.mlp.gate.e_score_correction.bias` | `blk.{L}.exp_probs_b.bias` | same order |  |
| `model.layers.{L}.mlp.gate.weight` | `blk.{L}.ffn_gate_inp.weight` | same order |  |
| `model.layers.{L}.mlp.gate_proj.weight` | `blk.{L}.ffn_gate.weight` | same order |  |
| `model.layers.{L}.mlp.post_fc2_norm.weight` | `blk.{L}.post_ffw_norm.weight` | same order |  |
| `model.layers.{L}.mlp.routed_expert_down_proj.weight` | `blk.{L}.ffn_routed_down.weight` | same order |  |
| `model.layers.{L}.mlp.routed_expert_up_proj.weight` | `blk.{L}.ffn_routed_up.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.shared_experts.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | same order |  |
| `model.layers.{L}.mlp.up_proj.weight` | `blk.{L}.ffn_up.weight` | same order |  |
| `model.layers.{L}.post_attention_layernorm.weight` | `blk.{L}.ffn_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.head_weight_projection.weight` | `blk.{L}.indexer.proj.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.intra_group_ape` | `blk.{L}.indexer_compressor_ape.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.key_gate_projection.weight` | `blk.{L}.indexer_compressor_gate.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.key_norm.weight` | `blk.{L}.indexer_compressor_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.key_value_projection.weight` | `blk.{L}.indexer_compressor_value.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.query_projection.weight` | `blk.{L}.indexer.attn_q_b.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.token_key_norm.weight` | `blk.{L}.indexer.k_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.compressed_indexer.token_key_projection.weight` | `blk.{L}.indexer.attn_k.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_layernorm.weight` | `blk.{L}.attn_kv_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight` | `blk.{L}.attn_kv_a_mqa.weight` | same order |  |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_k_b.weight` | split | 3-D: the rest of the rows, one matrix a head, transposed |
| `model.layers.{L}.self_attn.kv_b_proj.weight` | `blk.{L}.attn_v_b.weight` | split | 3-D: rows [0:n_head*v_head_dim], one matrix a head |
| `model.layers.{L}.self_attn.learnable_sink_param` | `blk.{L}.attn_sinks.weight` | same order |  |
| `model.layers.{L}.self_attn.linear_gate.weight` | `blk.{L}.attn_gate.weight` | same order |  |
| `model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | same order |  |
| `model.layers.{L}.self_attn.post_proj_norm.weight` | `blk.{L}.post_attention_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_layernorm.weight` | `blk.{L}.attn_q_a_norm.weight` | same order |  |
| `model.layers.{L}.self_attn.q_a_proj.weight` | `blk.{L}.attn_q_a.weight` | same order |  |
| `model.layers.{L}.self_attn.q_b_proj.weight` | `blk.{L}.attn_q_b.weight` | same order |  |
| `model.norm.weight` | `output_norm.weight` | same order |  |
| `model.layers.{L}.engram_layer.multi_head_embedding.embedding.weight` | `per_layer_token_embd.weight` | merged | the tables of all Engram layers by row, in layer order; split back by `ple_head_vocab_sizes` |
| `model.layers.{L}.engram_layer.lookup_table` | `(metadata `engram_token_map`)` | not trained | the token to compressed id map |
| `vit.*` | `mmproj file` | see `conversion/hy_v4_flash.py` | the picture reader (`--mmproj`) |
| `model.dfly_layers.*` | `(left out)` | - | the DFly guess-ahead helper: not converted |
