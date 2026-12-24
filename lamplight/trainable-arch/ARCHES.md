| GGUF arch | Verdict | Proven with | Experts (GGUF) | Custom parts | Note |
|---|---|---|---|---|---|
| `dory` | UNPROVEN | - | dense |  | DoryForCausalLM: ValueError: n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers |
| `clip` | NO CONVERTER | - | stacked gate/up/down | attention sinks; relative-position bias | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `llama` | LOSSLESS | JanusForConditionalGeneration, LlamaForCausalLM, LlamaModel, LlavaForConditionalGeneration, MistralForCausalLM, MixtralForCausalLM, VoxtralForConditionalGeneration | stacked gate/up/down |  |  |
| `llama4` | LOSSLESS | Llama4ForCausalLM, Llama4ForConditionalGeneration | stacked gate/up/down + shared |  |  |
| `deci` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for DeciLMForCausalLM |
| `falcon` | UNPROVEN | - | dense |  | FalconForCausalLM: RuntimeError: shape '[71, 2, 16, 64]' is invalid for input of size 6144 |
| `grok` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for GrokForCausalLM, Grok1ForCausalLM |
| `gpt2` | UNPROVEN | - | dense |  | GPT2LMHeadModel: KeyError: 'n_ctx' |
| `gptj` | NO CONVERTER | - | dense |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `gptneox` | UNPROVEN | - | dense |  | GPTNeoXForCausalLM: KeyError: 'rotary_pct' |
| `mpt` | UNPROVEN | - | dense |  | transformers has no class for MPTForCausalLM |
| `baichuan` | UNPROVEN | - | dense |  | transformers has no class for BaichuanForCausalLM, BaiChuanForCausalLM |
| `starcoder` | LOSSLESS | GPTBigCodeForCausalLM | dense |  |  |
| `refact` | UNPROVEN | - | dense |  | transformers has no class for GPTRefactForCausalLM |
| `bert` | LOSSLESS | DistilBertModel | dense |  | BertForMaskedLM: CHECK, not carried: cls.predictions.bias, cls.predictions.transform.LayerNorm.bias, cls.predictions.transform.LayerNorm.weight, cls.predictions.transform.dense.bias, cls.predictions.transform.dense.weight; BertForSequenceClassification: CHECK, not carried: bert.pooler.dense.bias, bert.pooler.dense.weight; BertModel: CHECK, not carried: pooler.dense.bias, pooler.dense.weight; CamembertModel: CHECK, not carried: pooler.dense.bias, pooler.dense.weight; DistilBertForMaskedLM: CHECK, not carried: vocab_layer_norm.bias, vocab_layer_norm.weight, vocab_projector.bias, vocab_transform.bias, vocab_transform.weight; RobertaForSequenceClassification: CHECK, not carried: roberta.embeddings.position_embeddings.weight; bf16: 1 tensors off by at most inf; RobertaModel: CHECK, not carried: embeddings.position_embeddings.weight, pooler.dense.bias, pooler.dense.weight; bf16: 1 tensors off by at most inf; XLMRobertaForSequenceClassification: CHECK, not carried: roberta.embeddings.position_embeddings.weight; bf16: 1 tensors off by at most inf; XLMRobertaModel: CHECK, not carried: embeddings.position_embeddings.weight, pooler.dense.bias, pooler.dense.weight; bf16: 1 tensors off by at most inf |
| `modern-bert` | LOSSLESS | ModernBertModel | dense |  |  |
| `nomic-bert` | NO CONVERTER | - | dense |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `nomic-bert-moe` | NO CONVERTER | - | stacked gate/up/down |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `neo-bert` | UNPROVEN | - | dense |  | transformers has no class for NeoBERT, NeoBERTLMHead, NeoBERTForSequenceClassification |
| `jina-bert-v2` | UNPROVEN | - | dense |  | transformers has no class for JinaBertModel, JinaBertForMaskedLM |
| `jina-bert-v3` | NO CONVERTER | - | dense |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `eurobert` | UNPROVEN | - | dense |  | EuroBertModel: NotImplementedError: Unsupported classifier_pooling: late |
| `bloom` | LOSSLESS | BloomForCausalLM, BloomModel | dense |  |  |
| `stablelm` | LOSSLESS | StableLmForCausalLM | dense |  |  |
| `qwen` | UNPROVEN | - | dense |  | transformers has no class for QWenLMHeadModel |
| `qwen2` | LOSSLESS | AudioFlamingo3ForConditionalGeneration, Qwen2AudioForConditionalGeneration, Qwen2ForCausalLM, Qwen2Model | dense |  |  |
| `qwen2moe` | LOSSLESS | Qwen2MoeForCausalLM | stacked gate/up/down + shared |  |  |
| `qwen2vl` | TEXT-LOSSLESS | Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration | dense |  | vision/audio tower not carried (mmproj: ValueError: Can not map tensor 'visual.merger.mlp.2.bias') |
| `sensenova_u1` | UNPROVEN | - | dense |  | transformers has no class for NEOChatModel |
| `qwen3` | LOSSLESS | Qwen3ForCausalLM, Qwen3Model | dense |  |  |
| `flint` | UNPROVEN | - | stacked gate/up/down + shared | attention sinks | FlintForCausalLM: KeyError: 'no_rope_layer_indices' |
| `qwen3moe` | LOSSLESS | Qwen3MoeForCausalLM | stacked gate/up/down |  |  |
| `clover_moe` | UNPROVEN | - | stacked gate/up/down or fused gate_up + shared | linear attention / SSM state (conv + recurrent state) | transformers has no class for CloverMoeModelLM |
| `qwen3next` | NEAR-EXACT | Qwen3NextForCausalLM | stacked gate/up/down or fused gate_up + shared | MTP / NextN head; linear attention / SSM state (conv + recurrent state) | bf16: 18 tensors off by at most 6.0e-08 |
| `qwen3vl` | LOSSLESS | Qwen3ASRForConditionalGeneration, Qwen3VLForConditionalGeneration | dense |  |  |
| `qwen3vlmoe` | LOSSLESS | Qwen3VLMoeForConditionalGeneration | stacked gate/up/down |  |  |
| `qwen35` | NEAR-EXACT | MiniCPMOcrForConditionalGeneration, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5TextModel | dense | MTP / NextN head; linear attention / SSM state (conv + recurrent state) | bf16: 12 tensors off by at most 6.0e-08 |
| `qwen35moe` | NEAR-EXACT | Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration | stacked gate/up/down or fused gate_up + shared | MTP / NextN head; linear attention / SSM state (conv + recurrent state) | bf16: 18 tensors off by at most 6.0e-08 |
| `clef` | UNPROVEN | - | dense | linear attention / SSM state (conv + recurrent state) | transformers has no class for ClefModel |
| `vllm-decision2` | UNPROVEN | - | dense |  | transformers has no class for VllmDecision2Model |
| `qwen4exp` | NEAR-EXACT | Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration, Qwen4ForCausalLM, Qwen4ForConditionalGeneration, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration | stacked gate/up/down or fused gate_up + shared | MTP / NextN head; hyper-connections; linear attention / SSM state (conv + recurrent state); per-layer table (PLE n-gram hash / Engram / Gemma PLE); sparse-attention indexer (QSA / DSA keys) | bf16: 24 tensors off by at most 6.0e-08 |
| `phi2` | LOSSLESS | PhiForCausalLM | dense |  |  |
| `phi3` | LOSSLESS | Phi3ForCausalLM | dense |  |  |
| `phimoe` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for PhiMoEForCausalLM |
| `plamo` | UNPROVEN | - | dense |  | transformers has no class for PlamoForCausalLM |
| `plamo2` | UNPROVEN | - | dense | linear attention / SSM state (conv + recurrent state) | transformers has no class for Plamo2ForCausalLM, PLaMo2ForCausalLM |
| `plamo3` | UNPROVEN | - | dense |  | transformers has no class for Plamo3ForCausalLM, PLaMo3ForCausalLM |
| `codeshell` | UNPROVEN | - | dense |  | transformers has no class for CodeShellForCausalLM |
| `orion` | UNPROVEN | - | dense |  | transformers has no class for OrionForCausalLM |
| `internlm2` | UNPROVEN | - | dense |  | transformers has no class for InternLM2ForCausalLM |
| `minicpm` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for MiniCPMForCausalLM |
| `minicpm3` | LOSSLESS | MiniCPM3ForCausalLM | dense |  |  |
| `gemma` | NEAR-EXACT | GemmaForCausalLM | dense |  | bf16: 5 tensors off by at most 6.0e-08 |
| `gemma2` | NEAR-EXACT | Gemma2ForCausalLM | dense |  | bf16: 9 tensors off by at most 6.0e-08 |
| `gemma3` | NEAR-EXACT | Gemma3ForCausalLM, Gemma3ForConditionalGeneration | dense |  | bf16: 34 tensors off by at most 6.0e-08 |
| `gemma3n` | UNPROVEN | - | dense | per-layer table (PLE n-gram hash / Engram / Gemma PLE) | Gemma3nForCausalLM: ValueError: intermediate_size must have an explicit intermediate size for every layer or one for all layers. Expected 5 values but got 35. |
| `gemma4` | LOSSLESS | Gemma4ForCausalLM, Gemma4ForCausalLM@moe, Gemma4ForConditionalGeneration | stacked gate/up/down or fused gate_up | per-layer table (PLE n-gram hash / Engram / Gemma PLE) |  |
| `gemma4-assistant` | UNPROVEN | - | dense | MTP / NextN head | Gemma4AssistantForCausalLM: ValueError: hidden_size_per_layer_input must be 0, got 256 |
| `gemma-embedding` | NEAR-EXACT | Gemma3TextModel | dense |  | bf16: 35 tensors off by at most 6.0e-08 |
| `gemma-embedding2` | UNPROVEN | - | dense |  | EmbeddingGemma2Model: AssertionError |
| `starcoder2` | LOSSLESS | Starcoder2ForCausalLM | dense |  |  |
| `mamba` | NEAR-EXACT | FalconMambaForCausalLM, MambaForCausalLM | dense | linear attention / SSM state (conv + recurrent state) | bf16: 2 tensors off by at most 6.0e-08 |
| `mamba2` | NEAR-EXACT | Mamba2ForCausalLM | dense | linear attention / SSM state (conv + recurrent state) | bf16: 1 tensors off by at most 3.0e-08 |
| `maple` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for MapleForCausalLM |
| `jamba` | NEAR-EXACT | JambaForCausalLM | stacked gate/up/down | linear attention / SSM state (conv + recurrent state) | bf16: 2 tensors off by at most 6.0e-08 |
| `falcon-h1` | UNPROVEN | - | dense | linear attention / SSM state (conv + recurrent state) | FalconH1ForCausalLM: ValueError: The dimensions for the Mamba head state do not match the model intermediate_size |
| `xverse` | UNPROVEN | - | dense |  | transformers has no class for XverseForCausalLM |
| `command-r` | LOSSLESS | CohereForCausalLM | dense |  |  |
| `cohere2` | UNPROVEN | - | dense |  | Cohere2ForCausalLM: KeyError: 'rotary_pct' |
| `cohere2moe` | LOSSLESS | Cohere2MoeForCausalLM | stacked gate/up/down or fused gate_up + shared | MTP / NextN head |  |
| `dbrx` | UNPROVEN | - | stacked gate/up/down |  | DbrxForCausalLM: AttributeError: 'DbrxAttentionConfig' object has no attribute 'rope_theta' |
| `olmo` | LOSSLESS | OlmoForCausalLM | dense |  |  |
| `olmo2` | LOSSLESS | Olmo2ForCausalLM, Olmo3ForCausalLM | dense |  |  |
| `olmoe` | LOSSLESS | OlmoeForCausalLM | stacked gate/up/down |  |  |
| `muse-glimmer` | TEXT-NEAR-EXACT | MuseGlimmerForConditionalGeneration | dense |  | vision/audio tower not carried; bf16: 16 tensors off by at most 6.0e-08 |
| `muse-spark` | UNPROVEN | - | stacked gate/up/down |  | MuseSparkForConditionalGeneration: ValueError: `patch_sizes`, `hidden_sizes` and `depths` must have one entry per layer, got 4, 4 and 4 for `num_hidden_layers`=2. |
| `openelm` | UNPROVEN | - | dense |  | transformers has no class for OpenELMForCausalLM |
| `arctic` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for ArcticForCausalLM |
| `deepseek` | UNPROVEN | - | stacked gate/up/down + shared |  | transformers has no class for DeepseekForCausalLM |
| `deepseek2` | LOSSLESS | DeepseekV2ForCausalLM, Glm4MoeLiteForCausalLM, YoutuForCausalLM | stacked gate/up/down + shared | MTP / NextN head | DeepseekV3ForCausalLM: CHECK, not carried: model.layers.N.eh_proj.weight, model.layers.N.embed_tokens.weight, model.layers.N.enorm.weight, model.layers.N.hnorm.weight, model.layers.N.input_layernorm.weight, model.layers.N.mlp.experts.N.down_proj.weight, model.lay |
| `deepseek2-ocr` | NO CONVERTER | - | stacked gate/up/down or fused gate_up + shared |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `deepseek32` | LOSSLESS | DeepseekV32ForCausalLM | stacked gate/up/down + shared | MTP / NextN head; sparse-attention indexer (QSA / DSA keys) |  |
| `deepseek4` | UNPROVEN | - | stacked gate/up/down + shared | MTP / NextN head; attention sinks; hash routing table; hyper-connections; sparse-attention indexer (QSA / DSA keys) | DeepseekV4ForCausalLM: KeyError: 'Missing hash routing tensor layers.0.ffn.gate.tid2eid' |
| `deepseek41` | UNPROVEN | - | stacked gate/up/down + shared | Engram n-gram memory; attention sinks; hyper-connections; per-layer table (PLE n-gram hash / Engram / Gemma PLE); sparse-attention indexer (QSA / DSA keys) | transformers has no class for DeepseekV41ForCausalLM |
| `xing4_0` | UNPROVEN | - | stacked gate/up/down + shared | MTP / NextN head; hyper-connections | transformers has no class for Xing4_0ForCausalLM |
| `chatglm` | LOSSLESS | GlmForCausalLM | dense |  |  |
| `glm4` | LOSSLESS | Glm4ForCausalLM, Glm4vForConditionalGeneration, GlmOcrForConditionalGeneration | dense | MTP / NextN head |  |
| `glm4moe` | LOSSLESS | Glm4MoeForCausalLM, Glm4vMoeForConditionalGeneration, SolarOpenForCausalLM | stacked gate/up/down + shared | MTP / NextN head |  |
| `glm-dsa` | LOSSLESS | GlmMoeDsaForCausalLM | stacked gate/up/down + shared | MTP / NextN head; sparse-attention indexer (QSA / DSA keys) |  |
| `bitnet` | UNPROVEN | - | dense |  | BitNetForCausalLM: ValueError: Can not map tensor 'lm_head.weight' |
| `t5` | UNPROVEN | - | dense | relative-position bias | MT5ForConditionalGeneration: ValueError: Can not map tensor 'decoder.block.2.layer.0.SelfAttention.k.weight' |
| `t5encoder` | LOSSLESS | T5EncoderModel | dense | relative-position bias |  |
| `jais` | UNPROVEN | - | dense |  | transformers has no class for JAISLMHeadModel |
| `jais2` | LOSSLESS | Jais2ForCausalLM | dense |  |  |
| `nemotron` | UNPROVEN | - | dense |  | NemotronForCausalLM: TypeError: '<' not supported between instances of 'int' and 'NoneType' |
| `nemotron_h` | UNPROVEN | - | dense | linear attention / SSM state (conv + recurrent state) | Nemotron3_5TranscribeForConditionalGeneration: TypeError: argument of type 'NoneType' is not iterable |
| `nemotron_h_moe` | NEAR-EXACT | NemotronHForCausalLM | stacked gate/up/down + shared | MTP / NextN head; linear attention / SSM state (conv + recurrent state) | bf16: 1 tensors off by at most 6.0e-08 |
| `metis16` | UNPROVEN | - | stacked gate/up/down or fused gate_up + shared | hyper-connections; linear attention / SSM state (conv + recurrent state) | transformers has no class for Metis16ForCausalLM |
| `exaone` | UNPROVEN | - | dense |  | transformers has no class for ExaoneForCausalLM |
| `exaone4` | LOSSLESS | Exaone4ForCausalLM, Exaone4_5_ForConditionalGeneration | dense | MTP / NextN head |  |
| `exaone-moe` | LOSSLESS | ExaoneMoeForCausalLM | stacked gate/up/down + shared | MTP / NextN head |  |
| `rwkv6` | UNPROVEN | - | dense | RWKV time mix (recurrent) | transformers has no class for Rwkv6ForCausalLM |
| `rwkv6qwen2` | UNPROVEN | - | dense | RWKV time mix (recurrent) | transformers has no class for RWKV6Qwen2ForCausalLM |
| `rwkv7` | UNPROVEN | - | dense | RWKV time mix (recurrent) | transformers has no class for Rwkv7ForCausalLM, RWKV7ForCausalLM |
| `arwkv7` | UNPROVEN | - | dense | RWKV time mix (recurrent) | transformers has no class for RwkvHybridForCausalLM |
| `granite` | LOSSLESS | GraniteForCausalLM | dense |  |  |
| `granitemoe` | LOSSLESS | GraniteMoeForCausalLM, GraniteMoeSharedForCausalLM | stacked gate/up/down + shared |  |  |
| `granitehybrid` | LOSSLESS-BF16 | GraniteMoeHybridForCausalLM | stacked gate/up/down + shared | linear attention / SSM state (conv + recurrent state) |  |
| `graniteswitch` | UNPROVEN | - | dense |  | transformers has no class for GraniteSwitchForCausalLM |
| `granite_swa` | LOSSLESS | GraniteMoeSWAForCausalLM, GraniteSWAForCausalLM | stacked gate/up/down or fused gate_up + shared | attention sinks |  |
| `chameleon` | UNPROVEN | - | dense |  | ChameleonForConditionalGeneration: AttributeError: 'NoneType' object has no attribute 'get' |
| `wavtokenizer-dec` | UNPROVEN | - | dense |  | transformers has no class for WavTokenizerDec |
| `plm` | UNPROVEN | - | dense |  | transformers has no class for PLMForCausalLM |
| `bailingmoe` | UNPROVEN | - | stacked gate/up/down + shared |  | transformers has no class for BailingMoeForCausalLM |
| `bailingmoe2` | UNPROVEN | - | stacked gate/up/down + shared | MTP / NextN head | transformers has no class for BailingMoeV2ForCausalLM, SarvamMoEForCausalLM, modeling_sarvam_moe.SarvamMoEForCausalLM |
| `bailingmoe3` | UNPROVEN | - | stacked gate/up/down + shared | MTP / NextN head; linear attention / SSM state (conv + recurrent state) | transformers has no class for BailingMoeV3ForCausalLM, BailingMoeV3VLForConditionalGeneration |
| `dots1` | UNPROVEN | - | stacked gate/up/down + shared |  | Dots1ForCausalLM: TypeError: empty() takes 1 positional argument but 3 were given |
| `dots3note` | UNPROVEN | - | stacked gate/up/down + shared | MTP / NextN head; sparse-attention indexer (QSA / DSA keys) | Dots3NoteForCausalLM: ValueError: SWA head_dim must equal qk_nope_head_dim + qk_rope_head_dim |
| `arcee` | LOSSLESS | ArceeForCausalLM | dense |  |  |
| `afmoe` | LOSSLESS | AfmoeForCausalLM | stacked gate/up/down + shared |  |  |
| `laguna` | UNPROVEN | - | stacked gate/up/down + shared |  | LagunaForCausalLM: ValueError: num_attention_heads_per_layer length (40) must equal num_hidden_layers (2). |
| `ernie4_5` | LOSSLESS | Ernie4_5ForCausalLM | dense |  |  |
| `ernie4_5-moe` | LOSSLESS | Ernie4_5_MoeForCausalLM | stacked gate/up/down + shared |  |  |
| `hunyuan-moe` | UNPROVEN | - | stacked gate/up/down + shared |  | HunYuanMoEV1ForCausalLM: TypeError: unsupported operand type(s) for ** or pow(): 'NoneType' and 'float' |
| `hunyuan-dense` | UNPROVEN | - | dense |  | HunYuanDenseV1ForCausalLM: TypeError: unsupported operand type(s) for ** or pow(): 'NoneType' and 'float' |
| `hunyuan_vl` | UNPROVEN | - | dense |  | HunYuanVLForConditionalGeneration: TypeError: unsupported operand type(s) for ** or pow(): 'NoneType' and 'float' |
| `hy_v3` | LOSSLESS | HYV3ForCausalLM | stacked gate/up/down + shared | MTP / NextN head |  |
| `hy_v4` | UNPROVEN | - | stacked gate/up/down + shared | attention sinks; hyper-connections; sparse-attention indexer (QSA / DSA keys) | HYV4ForCausalLM: ValueError: Can not map tensor 'model.hc_pre.hc_head.hc_head_base.weight' |
| `smollm3` | LOSSLESS | SmolLM3ForCausalLM | dense |  |  |
| `gpt-oss` | LOSSLESS | GptOssForCausalLM | stacked gate/up/down | attention sinks |  |
| `lfm2` | LOSSLESS | Lfm2ForCausalLM, Lfm2Model | dense | short convolution |  |
| `lfm2moe` | UNPROVEN | - | stacked gate/up/down | short convolution | Lfm2MoeForCausalLM: TypeError: 'NoneType' object is not subscriptable |
| `lfm3` | LOSSLESS | Lfm3ForCausalLM, Lfm3VlForConditionalGeneration | dense | short convolution |  |
| `dream` | UNPROVEN | - | dense |  | transformers has no class for DreamModel |
| `smallthinker` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for SmallThinkerForCausalLM |
| `llada` | UNPROVEN | - | dense |  | transformers has no class for LLaDAModelLM |
| `llada-moe` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for LLaDAMoEModel, LLaDAMoEModelLM |
| `seed_oss` | LOSSLESS | SeedOssForCausalLM | dense |  |  |
| `grovemoe` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for GroveMoeForCausalLM, modeling_grove_moe.GroveMoeForCausalLM |
| `apertus` | LOSSLESS | ApertusForCausalLM | dense |  |  |
| `minimax-01` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for MiniMaxM1ForCausalLM, MiniMaxText01ForCausalLM |
| `hrm_text` | LOSSLESS | HrmTextForCausalLM | dense |  |  |
| `limite` | UNPROVEN | - | dense |  | transformers has no class for LimiteForCausalLM |
| `minimax-m2` | LOSSLESS | MiniMaxM2ForCausalLM | stacked gate/up/down |  |  |
| `minimax-m3` | UNPROVEN | - | stacked gate/up/down + shared | sparse-attention indexer (QSA / DSA keys) | MiniMaxM3SparseForConditionalGeneration: KeyError: "could not find any of: ['n_shared_experts']" |
| `cogvlm` | UNPROVEN | - | dense |  | transformers has no class for CogVLMForCausalLM |
| `rnd1` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for RND1 |
| `pangu-embedded` | UNPROVEN | - | dense |  | transformers has no class for PanguEmbeddedForCausalLM |
| `mistral3` | LOSSLESS | Ministral3ForCausalLM, Mistral3ForConditionalGeneration, VoxtralRealtimeForConditionalGeneration | stacked gate/up/down |  |  |
| `eagle3` | NO CONVERTER | - | dense |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `dflash` | LOSSLESS | MuseGlimmerAssistantModel | stacked gate/up/down + shared | attention sinks; hyper-connections |  |
| `mistral4` | NO CONVERTER | - | stacked gate/up/down or fused gate_up + shared |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `mistral-large4` | UNPROVEN | - | stacked gate/up/down + shared | sparse-attention indexer (QSA / DSA keys) | MistralLarge4ForConditionalGeneration: ValueError: `kv_source_layers` must have one entry per layer (2), got 72. |
| `paddleocr` | TEXT-LOSSLESS | PaddleOCRVLForConditionalGeneration | dense |  | vision/audio tower not carried |
| `mimo2` | UNPROVEN | - | stacked gate/up/down | MTP / NextN head; attention sinks | MiMoV2FlashForCausalLM: KeyError: 'swa_head_dim' |
| `step35` | UNPROVEN | - | stacked gate/up/down + shared | MTP / NextN head | Step3p7ForConditionalGeneration: KeyError: 'num_attention_groups' |
| `spark2_5` | UNPROVEN | - | dense |  | transformers has no class for Spark2_5ForCausalLM |
| `llama-embed` | UNPROVEN | - | stacked gate/up/down |  | transformers has no class for LlamaBidirectionalModel |
| `maincoder` | UNPROVEN | - | dense |  | transformers has no class for MaincoderForCausalLM |
| `maion-coder` | NO CONVERTER | - | stacked gate/up/down |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `kimi-linear` | UNPROVEN | - | stacked gate/up/down + shared | linear attention / SSM state (conv + recurrent state) | KimiLinearForCausalLM: ValueError: Can not map tensor 'model.layers.0.block_sparse_moe.down_proj.weight' |
| `kimi-k3` | UNPROVEN | - | stacked gate/up/down + shared | linear attention / SSM state (conv + recurrent state) | transformers has no class for KimiK3ForConditionalGeneration |
| `kimi-k31` | UNPROVEN | - | stacked gate/up/down + shared | linear attention / SSM state (conv + recurrent state); sparse-attention indexer (QSA / DSA keys) | transformers has no class for KimiK31ForConditionalGeneration |
| `raon1` | UNPROVEN | - | stacked gate/up/down + shared | hyper-connections; linear attention / SSM state (conv + recurrent state) | transformers has no class for Raon1MiniForCausalLM |
| `raon1nano` | UNPROVEN | - | dense | MTP / NextN head; hyper-connections; linear attention / SSM state (conv + recurrent state); per-layer table (PLE n-gram hash / Engram / Gemma PLE) | transformers has no class for Raon1NanoForCausalLM |
| `glm5-next` | UNPROVEN | - | stacked gate/up/down + shared | MTP / NextN head; hyper-connections; linear attention / SSM state (conv + recurrent state); sparse-attention indexer (QSA / DSA keys) | Glm5NextForConditionalGeneration: ValueError: index_topk (8) must be divisible by index_kpool (16). |
| `talkie` | UNPROVEN | - | dense |  | transformers has no class for TalkieForCausalLM |
| `mellum` | LOSSLESS | MellumForCausalLM | stacked gate/up/down | MTP / NextN head |  |
| `nanbeige` | UNPROVEN | - | dense |  | transformers has no class for NanbeigeForCausalLM |
| `qwen3tts` | UNPROVEN | - | dense |  | transformers has no class for Qwen3TTSForConditionalGeneration |
| `pockettts` | UNPROVEN | - | dense |  | PocketTTSModel: ValueError: <work>/hf32: the mimi encoder is partly zeroed out |
| `k2-horizon` | UNPROVEN | - | stacked gate/up/down + shared |  | transformers has no class for K2HorizonForCausalLM |
| `beam` | LOSSLESS | BeamForCausalLM | stacked gate/up/down |  |  |
| `ergo` | NEAR-EXACT-GATES | ErgoForCausalLM | stacked gate/up/down + shared |  | bf16: 16 tensors off by at most 2.5e-06 |
| `kolibri1` | LOSSLESS | Kolibri1ForCausalLM | stacked gate/up/down + shared |  |  |
| `ricursive` | UNPROVEN | - | dense |  | transformers has no class for RicursiveForCausalLM |
| `inkling2` | NO CONVERTER | - | ? (not in gguf-py) |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `inkling2_loop` | NO CONVERTER | - | ? (not in gguf-py) |  | no HF to GGUF converter in Lamplight: GGUFs come from elsewhere |
| `dory2` | NEAR-EXACT | Dory2ForCausalLM | dense | ssm_a = -exp(A_log), conv1d squeezed | real release, by hand (0489): same as NVIDIA's GGUF bit for bit, ssm_a within 1.2e-7 |
| `hy_v4_flash` | NEAR-EXACT | HYV4FlashForConditionalGeneration | stacked gate/up/down + shared | Engram key and query norms stored as their product; sparse-attention indexer; hyper-connections | tiny random brain, by hand (0490); no transformers class, the real weights were not converted |
