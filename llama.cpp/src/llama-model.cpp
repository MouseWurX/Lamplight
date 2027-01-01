#include "llama-table-window.h" // Lamplight 0030
#include "llama-table-keep.h"   // Lamplight 0305
#include "llama-page-warm.h"   // Lamplight 0141
#include "llama-load-stream.h"  // Lamplight 0200
#include "llama-expert-tiers.h" // Lamplight 0201
#include "llama-model.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_CLIP:
            return new llama_model_clip(params);
        case LLM_ARCH_DORY:
            return new llama_model_dory(params);
        case LLM_ARCH_DORY2:
            return new llama_model_dory2(params);
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_MAION_CODER:
            return new llama_model_maion_coder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_MELLUM:
            return new llama_model_mellum(params);
        case LLM_ARCH_NANBEIGE:
            return new llama_model_nanbeige(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_SENSENOVA_U1:
            return new llama_model_sensenova_u1(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_AION:
            return new llama_model_aion(params);
        case LLM_ARCH_FLINT:
            return new llama_model_flint(params);
        case LLM_ARCH_QWEN3MOE:
            return new llama_model_qwen3moe(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_QWEN3TTS:
            return new llama_model_qwen3tts(params);
        case LLM_ARCH_POCKETTTS:
            return new llama_model_pockettts(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return new llama_model_gemma4_assistant(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_GEMMA_EMBEDDING2:
            return new llama_model_gemma_embedding2(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_MAPLE:
            return new llama_model_maple(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_COHERE2MOE:
            return new llama_model_cohere2moe(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_MUSE_GLIMMER:
            return new llama_model_muse_glimmer(params);
        case LLM_ARCH_MUSE_SPARK:
            return new llama_model_muse_spark(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_DOTS3NOTE:
            return new llama_model_dots3note(params);
        case LLM_ARCH_DEEPSEEK4:
            return new llama_model_deepseek4(params);
        case LLM_ARCH_DEEPSEEK41:
            return new llama_model_deepseek41(params);
        case LLM_ARCH_XING4_0:
            return new llama_model_xing4_0(params);
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_MISTRAL_LARGE4:
            return new llama_model_mistral_large4(params);
        case LLM_ARCH_NEMOCHONK:
            return new llama_model_nemochonk(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_METIS16:
            return new llama_model_metis16(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_GRANITE_SWITCH:
            return new llama_model_granite_switch(params);
        case LLM_ARCH_MINICPM:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_GRANITE_SWA:
            return new llama_model_granite_swa(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_BAILINGMOE3:
            return new llama_model_bailingmoe3(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_MINICPM5_MOE:
            return new llama_model_minicpm5_moe(params);
        case LLM_ARCH_LAGUNA:
            return new llama_model_laguna(params);
        case LLM_ARCH_RICURSIVE:
            return new llama_model_ricursive(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_HY_V3:
            return new llama_model_hy_v3(params);
        case LLM_ARCH_HY_V4:
            return new llama_model_hy_v4(params);
        case LLM_ARCH_HY_V4_FLASH:
            return new llama_model_hy_v4_flash(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_INKLING2:
            return new llama_model_inkling2(params);
        case LLM_ARCH_INKLING2_LOOP:
            return new llama_model_inkling2_loop(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_LFM3:
            return new llama_model_lfm3(params);
        case LLM_ARCH_QUARK:
            return new llama_model_quark(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_01:
            return new llama_model_minimax_01(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_MINIMAX_M3:
            return new llama_model_minimax_m3(params);
        case LLM_ARCH_HRM_TEXT:
            return new llama_model_hrm_text(params);
        case LLM_ARCH_BEAM:
            return new llama_model_beam(params);
        case LLM_ARCH_ERGO:
            return new llama_model_ergo(params);
        case LLM_ARCH_LIMITE:
            return new llama_model_limite(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_QWEN35MOE:
            return new llama_model_qwen35moe(params);
        case LLM_ARCH_CLEF:
            return new llama_model_clef(params);
        case LLM_ARCH_VLLM_DECISION2:
            return new llama_model_vllm_decision2(params);
        case LLM_ARCH_CLOVER_MOE:
            return new llama_model_clover_moe(params);
        case LLM_ARCH_QWEN4EXP:
            return new llama_model_qwen4exp(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_EAGLE3:
            return new llama_model_eagle3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_DFLY:
            return new llama_model_dfly(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_KIMI_K3:
            return new llama_model_kimi_k3(params);
        case LLM_ARCH_KIMI_K31:
            return new llama_model_kimi_k31(params);
        case LLM_ARCH_RAON1:
            return new llama_model_raon1(params);
        case LLM_ARCH_RAON1_NANO:
            return new llama_model_raon1_nano(params);
        case LLM_ARCH_GLM5_NEXT:
            return new llama_model_glm5_next(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        case LLM_ARCH_SPARK2_5:
            return new llama_model_spark2_5(params);
        case LLM_ARCH_K2_HORIZON:
            return new llama_model_k2_horizon(params);
        case LLM_ARCH_KOLIBRI1:
            return new llama_model_kolibri1(params);
        case LLM_ARCH_DOMYN_EDGE:
            return new llama_model_domyn_edge(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    llama_model * model = llama_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llm_arch_supports_sm_tensor(arch)) {
            throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'");
        }
    }

    return model;
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    const std::string tensor_name = tensor->name;
    const bool is_dsv4 = ud->model->arch == LLM_ARCH_DEEPSEEK4 || ud->model->arch == LLM_ARCH_DEEPSEEK41 ||
        (ud->model->arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
    const bool is_glm5_next = ud->model->arch == LLM_ARCH_GLM5_NEXT;

    static const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    static const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    static const std::regex pattern_v_exps_weight   ("blk\\.\\d*\\.attn_v_exps.weight"); // K2 Horizon MoVA
    static const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv.weight");
    static const std::regex pattern_qkv_gate_weight ("blk\\.\\d*\\.attn_qkv_gate.weight");
    static const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    static const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    static const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    static const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    static const std::regex pattern_kv_cache        ("cache_(k|v)_l\\d*");
    static const std::regex pattern_idx_cache       ("cache_idx_(k|v)_l\\d*");
    static const std::regex pattern_dsv4_state      ("dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*");
    static const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    static const std::regex pattern_attn_gate_bias  ("blk\\.\\d*\\.attn_gate\\.bias");
    static const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output.weight");
    static const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    static const std::regex pattern_attn_out_a_weight("blk\\.\\d*\\.attn_output_a\\.weight");
    static const std::regex pattern_attn_out_b_weight("blk\\.\\d*\\.attn_output_b\\.weight");
    static const std::regex pattern_attn_q_b_weight ("blk\\.\\d*\\.attn_q_b\\.weight");
    static const std::regex pattern_attn_kv_b_weight("blk\\.\\d*\\.attn_(k|v)_b\\.weight");
    static const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");

    static const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    static const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a");
    static const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    static const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    static const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    static const std::regex pattern_ssm_beta_alpha_cat("blk\\.\\d*\\.ssm_beta_alpha.weight");
    static const std::regex pattern_r_cache         ("cache_r_l\\d*");
    static const std::regex pattern_ple_r_cache     ("cache_ple_r_l\\d*");
    static const std::regex pattern_s_cache         ("cache_s_l\\d*");
    static const std::regex pattern_spk_cache       ("cache_spk_l\\d*");
    static const std::regex pattern_spv_cache       ("cache_spv_l\\d*");
    static const std::regex pattern_spgb_cache      ("cache_spgb_l\\d*");
    static const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    static const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");
    static const std::regex pattern_kda_conv1d      ("blk\\.\\d*\\.ssm_conv1d_(q|k|v)\\.weight");
    static const std::regex pattern_kda_gate_b      ("blk\\.\\d*\\.ssm_(f|g)_b\\.weight");

    static const std::regex pattern_ffn_up_weight     ("blk\\.\\d*\\.ffn_up(_exps)?.weight");
    static const std::regex pattern_ffn_up_bias       ("blk\\.\\d*\\.ffn_up(_exps)?.bias");
    static const std::regex pattern_ffn_gate_weight   ("blk\\.\\d*\\.ffn_gate(_exps)?.weight");
    static const std::regex pattern_ffn_gate_bias     ("blk\\.\\d*\\.ffn_gate(_exps)?.bias");
    static const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps)?.weight");
    static const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps)?.weight");
    static const std::regex pattern_ffn_down_bias         ("blk\\.\\d*\\.ffn_down.bias");
    static const std::regex pattern_ffn_down_exps_bias    ("blk\\.\\d*\\.ffn_down_exps.bias");
    static const std::regex pattern_ffn_up_shexp_weight   ("blk\\.\\d*\\.ffn_up_shexp.weight");
    static const std::regex pattern_ffn_gate_shexp_weight ("blk\\.\\d*\\.ffn_gate_shexp.weight");
    static const std::regex pattern_ffn_down_shexp_weight ("blk\\.\\d*\\.ffn_down_shexp.weight");

    static const std::regex pattern_output_weight("output\\.weight");
    static const std::regex pattern_output_bias  ("output\\.bias");

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation
    };

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "") -> tensor_config {
        // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
        //     count only the same type of previous layers to avoid this
        auto get_il_eff = [&](const size_t il){
            size_t ret = 0;
            const bool il_is_recr = hparams.is_recr(il);
            const bool il_is_swa  = hparams.is_swa(il);
            for (size_t il_prev = 0; il_prev < il; il_prev++) {
                ret += hparams.is_recr(il_prev) == il_is_recr && hparams.is_swa(il_prev) == il_is_swa;
            }
            return ret;
        };

        uint32_t il;
        std::string prefix;
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            const bool is_attn = tensor_name.compare(prefix.size(), 5, "attn_") == 0;
            // attention heads must be on the same device as the KV of the source layer
            rotation = get_il_eff(is_attn ? hparams.kv_source(il) : il) % ud->n_devices;
        } else if (tensor_name.substr(0, 6) == "cache_") {
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff(il) % ud->n_devices;
        } else {
            il = 0;
            rotation = hparams.n_layer() % ud->n_devices;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation};
    };

    auto get_tensor_config = [&]() -> tensor_config {
        if (ud->model->arch == LLM_ARCH_HRM_TEXT || ud->model->arch == LLM_ARCH_METIS16) {
            // aliased cache slots cannot satisfy the meta-split invariants, so replicate all tensors
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
        }
        if (ud->model->arch == LLM_ARCH_DFLASH && hparams.lilicorr_layers > 0 && tensor_name.compare(0, 4, "blk.") == 0 &&
                std::stoul(tensor_name.substr(4)) >= hparams.n_layer_all) {
            // Lamplight 0482: the layers of the LiLiCorr head come after the draft's own; its attention mixes all heads
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
        }
        if (is_dsv4) {
            if (std::regex_match(tensor_name, pattern_kv_cache) ||
                    std::regex_match(tensor_name, pattern_dsv4_state)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2);
            }
            if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
            }
        }
        if (is_glm5_next) {
            // split the KDA and MLA heads, the MLA latent cache and the indexer stay mirrored
            if (std::regex_match(tensor_name, pattern_kv_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_beta)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight) || std::regex_match(tensor_name, pattern_kda_conv1d)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                    std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
        }
        if (is_dsv4 || is_glm5_next) {
            if (std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                    std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down_shexp.weight");
            }
            if (std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down_shexp.weight");
            }
        }

        // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
        if (std::regex_match(tensor_name, pattern_idx_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
        if (std::regex_match(tensor_name, pattern_ple_r_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        // routed value experts {n_embd, n_embd_v_gqa, n_expert} produce V, so they split like attn_v
        if (std::regex_match(tensor_name, pattern_v_exps_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks) ||
                std::regex_match(tensor_name, pattern_attn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha) || std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache)) {
            if (ud->model->arch == LLM_ARCH_LFM2 || ud->model->arch == LLM_ARCH_LFM2MOE || ud->model->arch == LLM_ARCH_LFM3) {
                // the LFM2 shortconv block runs fully mirrored, so its conv state must be mirrored too
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED, "");
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_bias) || std::regex_match(tensor_name, pattern_ffn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL, "ffn_down_exps.weight");
        }

        // output
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            if (is_dsv4) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    // if a model has fused tensors they need to be separated into "segments", see the comments on ggml_backend_meta_split_state struct
    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<std::pair<int64_t, uint32_t>> {
        if (is_glm5_next && std::regex_match(tensor_name, pattern_r_cache)) {
            // the conv state holds the q, k and v windows one after the other
            const int64_t d_inner         = hparams.n_head(il) * hparams.n_embd_head_kda;
            const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * d_inner;
            if (tensor->ne[axis] != 3*conv_state_size) {
                // replay: q, k and v histories [d_inner, window + pending], every column is a block of heads
                GGML_ASSERT(tensor->ne[axis] % (3*d_inner) == 0);
                return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
            }
            return {{conv_state_size, 3}};
        }
        if (is_glm5_next && (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache))) {
            // replay pending inputs, per token: k [S_k, H], v [S_v, H], then the gates [S_v, H] and the betas (in element 0)
            const int64_t d_inner = hparams.n_head(il) * hparams.n_embd_head_kda;
            GGML_ASSERT(tensor->ne[axis] % d_inner == 0);
            return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
        }
        // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                ud->model->arch == LLM_ARCH_QWEN4EXP) {

            // fused full attention layers with Q gate tensors that need n_embd doubled:
            if (!hparams.is_recr(il) && (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias))) {
                const int64_t n_embd      = hparams.n_head(il) * hparams.n_embd_head_k(il) * 2;
                const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
                GGML_ASSERT(hparams.n_embd_k_gqa(il) == n_embd_gqa);
                GGML_ASSERT(tensor->ne[axis] == n_embd + 2*n_embd_gqa);
                return {{n_embd, 1}, {n_embd_gqa, 2}};
            }

            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;

            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2}, {value_dim, 1}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    // the replay layouts need the Qwen 3.5 pattern, llama_context keeps Qwen 3 Next on snapshots
                    GGML_ASSERT(tensor->ne[axis] == (2*key_dim + value_dim) * (hparams.ssm_d_conv - 1));
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2}, {value_dim * (hparams.ssm_d_conv - 1), 1}};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + 2*value_dim);
                    return {{key_dim, 2 + 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*n_v_heads);
                    return {{n_k_heads, 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_attn_gate_weight) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return {{key_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    const int64_t n_conv_ch = 2*key_dim + value_dim;
                    if (tensor->ne[axis] != n_conv_ch * (hparams.ssm_d_conv - 1)) {
                        // replay: [channels, window + pending] per cell, every column is a q, k, v block
                        GGML_ASSERT(tensor->ne[axis] % n_conv_ch == 0);
                        return {{key_dim, uint32_t((2 + head_ratio) * (tensor->ne[axis] / n_conv_ch))}};
                    }
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {{n_k_heads * head_v_dim * head_v_dim, head_ratio}};
                }
                // replay pending inputs, per token: k [S_k, H_k], v [S_v, H_v], then the gates and betas [H_v]
                if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % key_dim == 0);
                    return {{key_dim, uint32_t(tensor->ne[axis] / key_dim)}};
                }
                if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % n_k_heads == 0);
                    return {{n_k_heads, uint32_t(tensor->ne[axis] / n_k_heads)}};
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
                const int64_t n_ff_exp = hparams.n_ff_exp(il);
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }

        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
            const int64_t n_embd_q = hparams.n_head(il) * hparams.n_embd_head_k(il);
            const int64_t n_embd_k = hparams.n_embd_k_gqa(il);
            const int64_t n_embd_v = hparams.n_embd_v_gqa(il);
            GGML_ASSERT(tensor->ne[axis] == n_embd_q + n_embd_k + n_embd_v);
            if (n_embd_k == n_embd_v) {
                return {{n_embd_q, 1}, {n_embd_k, 2}};
            }
            // uneven K/V head sizes (e.g. MiMo d_k=192 d_v=128): split K and V as separate
            // segments so each device gets whole heads of both
            return {{n_embd_q, 1}, {n_embd_k, 1}, {n_embd_v, 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias)) {
            const int64_t n_ff = hparams.n_ff(il);
            // some models such as Phi 3 have fused up + gate tensors named "up" tensors, which need to be segmented
            if (tensor->ne[axis] == 2*n_ff) {
                return {{n_ff, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {{n_ff_exp, 2}};
        }
        return {{tensor->ne[axis], 1}};
    };

    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        // for better performance it may make sense to round up blck_size to a higher power of 2 so that more efficient kernels can be used
        if (is_glm5_next && hparams.is_recr(il)) {
            // KDA, each device holds whole heads
            const int64_t head_dim        = hparams.n_embd_head_kda;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
                    std::regex_match(tensor_name, pattern_kda_conv1d) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_qkv};
            }
            if (std::regex_match(tensor_name, pattern_ssm_a) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return {granularity_qkv / head_dim};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: channels first, each segment is a single conv column
                const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * hparams.n_head(il) * head_dim;
                const bool    replay          = tensor->ne[0] != 3*conv_state_size;
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return {granularity_qkv * head_dim};
            }
        } else if (is_glm5_next) {
            // MLA, each device holds whole heads
            // an even number of heads per device, the HIP tile FA kernel for D=512 needs an even GQA ratio
            const int64_t granularity_head = std::lcm(std::lcm(hparams.n_embd_head_v_mla(), blck_size) / hparams.n_embd_head_v_mla(), int64_t(2));
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return {granularity_head * hparams.n_embd_head_k_mla()};
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight)) {
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_head * hparams.n_embd_head_v_mla()};
            }
        } else if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim        = hparams.ssm_d_state;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight) ||
                    std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: [channels, window + pending], each segment is a single conv column
                const int64_t n_conv_ch = 2*hparams.ssm_n_group*hparams.ssm_d_state + hparams.ssm_d_inner;
                const bool    replay    = tensor->ne[0] != n_conv_ch * (hparams.ssm_d_conv - 1);
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // to handle head sizes like 80, only increase granularity while it doesn't cause underutilization
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*ud->n_devices < n_embd_q) {
                blck_size_perf *= 2;
            }

            const int64_t granularity_q    = std::lcm(n_embd_q, blck_size_perf);
            const int64_t granularity_head = granularity_q / hparams.n_embd_head_k(il); // for tensors with one value per head
            if (std::regex_match(tensor_name, pattern_attn_gate_bias)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                if (is_dsv4) {
                    return {hparams.n_head(il) / hparams.dsv4_o_group_count};
                }
                return {granularity_head};
            }

            if (is_dsv4) {
                if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the grouped output projection requires each device to hold whole groups of heads
                    const int64_t n_head_group = hparams.n_head(il) / hparams.dsv4_o_group_count;
                    return {n_head_group * hparams.n_embd_head_k(il)};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    return {1};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the boundaries must align with wo_a's per-group split, so quant blocks must not straddle groups
                    GGML_ASSERT(hparams.dsv4_o_lora_rank % blck_size == 0);
                    return {hparams.dsv4_o_lora_rank};
                }
            }
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP) {
                    return {std::lcm(2*n_embd_q, blck_size_perf)};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head * hparams.n_embd_head_v(il)};
            }
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                GGML_ASSERT(segments.size() == 1);
                if (tensor->ne[1] == hparams.n_head(il)) {
                    return {granularity_head};
                }
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            // the V head size can differ from the K head size (e.g. MiMo d_k=192 d_v=128):
            // align V tensors to whole V heads at the same head-index scale as Q and K so all
            // three stay in lockstep per device
            const int64_t granularity_v  = (granularity_kv / hparams.n_embd_head_k(il)) * hparams.n_embd_head_v(il);
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_v_exps_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias) ||
                std::regex_match(tensor_name, pattern_kv_cache)) {
                GGML_ASSERT(segments.size() == 1);
                const bool is_v = tensor_name.find("attn_v") != std::string::npos || tensor_name.find("cache_v") != std::string::npos;
                return {is_v ? granularity_v : granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
                // fused full attention layers need Q gate tensors handled like above:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP) {
                    return {std::lcm(2*n_embd_q, blck_size_perf), granularity_kv};
                }
                if (segments.size() == 3) {
                    // uneven K/V head sizes: per-segment granularity, V aligned to whole V heads
                    return {granularity_q, granularity_kv, granularity_v};
                }
                GGML_ASSERT(segments.size() == 2);
                return {granularity_q, granularity_kv};
            }
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_weight) || std::regex_match(tensor_name, pattern_ffn_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_weight) ||
                std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
            const int64_t blck_size_perf = std::lcm(blck_size, 128);
            GGML_ASSERT(segments.size() == 1);
            return {blck_size_perf};
        }

        if (ud->model->arch == LLM_ARCH_STEP35 || ud->model->arch == LLM_ARCH_LAGUNA) {
            GGML_ASSERT(segments.size() == 1);
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                return {hparams.n_head(il) / hparams.n_head_kv(il)};
            }
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));
    tensor_config tc = get_tensor_config();
    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);
        const float * tensor_split = ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }
        const std::vector<std::pair<int64_t, uint32_t>> segments = get_split_segments(split_state.axis, tc.il);
        const std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t  ne_s = segments[is].first;
            const uint32_t nr_s = segments[is].second;
            const int64_t  g_s  = granularity[is];
            int64_t low = 0;
            size_t j = 0;
            for (; j < ud->n_devices - 1; j++) {
                int64_t high = tensor_split_scan.back() == 0.0f ?
                    ne_s * (j+1)/ud->n_devices : ne_s * tensor_split_scan[j]/tensor_split_scan.back();
                if (high % g_s != 0) {
                    high -= high % g_s;
                }
                split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = high - low;
                low = high;
            }
            split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = ne_s - low;
            split_state.nr[is] = nr_s;
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            GGML_ASSERT(tc.tensor_axis_0 != tensor);
            const ggml_backend_meta_split_state source_split_state = llama_meta_device_get_split_state(tc.tensor_axis_0, userdata);
            GGML_ASSERT(source_split_state.axis >= 0 && source_split_state.axis < GGML_MAX_DIMS);
            for (size_t j = 0; j < ud->n_devices; j++) {
                for (size_t is = 0; is < source_split_state.n_segments; is++) {
                    split_state.ne[j] += source_split_state.ne[is*ud->n_devices + j] * source_split_state.nr[is];
                }
            }
        }
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_10B:           return "10B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_456B:          return "456B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_816B_A42B:     return "816B.A42B";
        case LLM_TYPE_78B_A3_5B:     return "78B.A3.5B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_1B_A400M:      return "1B.A400M";
        case LLM_TYPE_3B_A800M:      return "3B.A800M";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_7_9B_A1_3B:    return "7.9B.A1.3B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_29B_A4B:       return "29B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_32B_A9B:       return "32B.A9B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_75B_A9B:       return "75B.A9B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_118B_A8B:      return "118B.A8B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_124B_A5_1B:    return "124B.A5.1B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_428B_A23B:     return "428B.A23B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_288B_A19B:     return "288B.A19B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_2_8T_A50B:     return "2.8T.A50B";
        case LLM_TYPE_320B_A18B:     return "320B.A18B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static llama_rope_section_order llama_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// Maps GGUF activation names to the FFN op type used by the graph builders.
static const std::map<std::string, llm_ffn_op_type> LLM_FFN_OP_TYPES_FROM_STRING = {
    { "gelu",              LLM_FFN_GEGLU_ERF },
    { "gelu_python",       LLM_FFN_GEGLU_ERF },
    { "gelu_pytorch_tanh", LLM_FFN_GEGLU     },
    { "gelu_new",          LLM_FFN_GEGLU     },
    { "gelu_fast",         LLM_FFN_GEGLU     },
    { "gelu_accurate",     LLM_FFN_GEGLU     },
    { "gelu_python_tanh",  LLM_FFN_GEGLU     },
    { "geglu",             LLM_FFN_GEGLU     },
    { "silu",              LLM_FFN_SWIGLU    },
    { "swish",             LLM_FFN_SWIGLU    },
    { "swiglu",            LLM_FFN_SWIGLU    },
    { "relu",              LLM_FFN_RELU      },
    { "reglu",             LLM_FFN_REGLU     },
};

// transformers names, "gelu" is the exact (erf) variant
static const std::map<std::string, ggml_unary_op> LLM_CLS_ACT_TYPES_FROM_STRING = {
    { "gelu", GGML_UNARY_OP_GELU_ERF },
    { "silu", GGML_UNARY_OP_SILU     },
    { "tanh", GGML_UNARY_OP_TANH     },
};

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback) {
    const auto it = LLM_FFN_OP_TYPES_FROM_STRING.find(name);
    if (it != LLM_FFN_OP_TYPES_FROM_STRING.end()) {
        return it->second;
    }
    return fallback;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        } else {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
    }

    // add the device extra buffer types (if any) before the default one, as the CPU's are: a weight goes to the
    // first that takes its op (Lamplight 0232: CUDA's FLYX buffer type, only with GGML_CUDA_FLYX_ROUNDS=1)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    return buft_list;
}

struct llama_model::impl {
    impl() = default;
    ~impl() = default;

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    // model memory mapped files
    llama_mmaps mappings;

    // Lamplight 0141: the helper that reads the mapped file's pages once after load; declared after the
    // mappings so it is stopped before they are unmapped
    struct page_warm_holder {
        llama_page_warm * w = nullptr;
        ~page_warm_holder() { llama_page_warm_stop(w); }
    } page_warm;

    // Lamplight 0030: the lookup tables read through a window of our own (LLAMA_TABLE_DIRECT=1)
    struct table_windows {
        std::vector<llama_table_window *> list;
        ~table_windows() { for (auto * w : list) { llama_table_window_close(w); } }
    } table_windows;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    // Lamplight 0423: the expert tables in buffers of their own, and the job that copies one back. Declared after
    // the buffers and the mappings, so the job is joined before they go
    struct pin_piece {
        ggml_tensor *              t    = nullptr;
        uint32_t                   idx  = 0;        // file
        size_t                     offs = SIZE_MAX; // in the file (SIZE_MAX: can't be moved)
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_backend_buffer_t      own  = nullptr;  // its own buffer (owned by ctxs_bufs), null while on the map
        ggml_backend_buffer_ptr    map_buf;         // the map's buffer while on the map
    };
    std::vector<pin_piece>                    pins;
    pin_piece                                 embd;      // Lamplight 0622: the word table, moved onto the map at load
    std::vector<std::string>                  pin_paths;
    std::vector<std::unique_ptr<llama_file>>  pin_files;
    std::vector<llama_mmap *>                 pin_maps;  // owned by mappings
    mutable std::mutex                        pin_mtx;
    // Lamplight 0497: one job copies as many tables as the call asks for (pin2 on npc: one 110 MiB table a tick
    // took 2.5 s each, so only 660 MiB of 3486 came home in two minutes)
    struct pin_job_t {
        std::thread                        th;
        std::vector<int32_t>               pieces;
        std::vector<ggml_backend_buffer_t> bufs; // copied, not yet in place
        std::atomic<bool>                  done{false};
        void join() { if (th.joinable()) { th.join(); } }
        void drop() { join(); for (auto b : bufs) { if (b) { ggml_backend_buffer_free(b); } } bufs.clear(); pieces.clear(); done = false; }
        ~pin_job_t() { drop(); }
    } pin_job;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;

    // Lamplight 0171: layers moved onto a card while the brain stays loaded. Each moved weight remembers its home
    // (the buffer and address it was loaded into, which keeps its bytes), so going home is only a pointer change.
    struct live_home {
        ggml_tensor *         t;
        ggml_backend_buffer_t buf;
        void *                data;
        void *                extra;
    };
    std::map<int, std::vector<live_home>>      live_moved;
    std::map<int, ggml_backend_buffer_ptr>     live_bufs;
    std::map<int, layer_dev>                   live_dev_home;
};

bool llama_prec_policy::apply(ggml_tensor * res) const {
    if (!res || !res->src[0]) {
        return false;
    }

    const auto it = prec_src1.find(res->src[0]);
    if (it == prec_src1.end()) {
        return false;
    }

    return ggml_prec_set_src(res, it->second, 1);
}

void llama_prec_policy::load(llama_model_loader & ml, const llama_model & model) {
    std::vector<std::string> tensor_names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != tensor_names.size()) {
        throw std::runtime_error(format(
            "%s tensor/value length mismatch (%zu vs %zu)",
            key.c_str(), tensor_names.size(), n_values));
    }

    // tensors that can not use 4-bit activations, keep src1 at higher precision
    const int8_t * values = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> want;
    for (size_t i = 0; i < n_values; ++i) {
        if (values[i] == 0) {
            want.insert(tensor_names[i]);
        }
    }

    // resolve names to tensor pointers
    for (const auto & [name, w] : model.tensors_by_name) {
        if (want.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    if (params.tensor_split != nullptr) {
        // llama_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
    llama_expert_tiers_forget(*this); // Lamplight 0286: the warm tier's locks go before the mapping does
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    load_hparams_hadamard(ml);

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_CLASSIFIER_POOLING_TYPE, hparams.pooling_type_cls, false);
    ml.get_key(LLM_KV_CLASSIFIER_FREE_GUIDANCE, hparams.classifier_free_guidance, false);
    std::string act_cls;
    if (ml.get_key(LLM_KV_CLASSIFIER_ACTIVATION, act_cls, false)) {
        const auto it = LLM_CLS_ACT_TYPES_FROM_STRING.find(act_cls);
        GGML_ASSERT(it != LLM_CLS_ACT_TYPES_FROM_STRING.end() && "unsupported classifier activation");
        hparams.act_cls = it->second;
    }
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= LLAMA_MAX_LAYERS);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,    hparams.n_layer_nextn,   false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);
    std::fill(hparams.n_expert_arr.begin(), hparams.n_expert_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_COUNT,      hparams.n_expert_arr,      hparams.n_layer_all, false);
    hparams.n_expert = hparams.n_expert_max();
    std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert = 0;
            std::fill(hparams.n_expert_arr.begin(),      hparams.n_expert_arr.end(),      0);
            std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);

        GGML_ASSERT(hparams.posnet.n_layer   <= hparams.n_layer_all);
        GGML_ASSERT(hparams.convnext.n_layer <= hparams.n_layer_all);
    }

    // models may route a different number of experts per layer, so validate the maximum
    uint32_t n_expert_used_max = hparams.n_expert_used_max();

    if (hparams.n_expert > LLAMA_MAX_EXPERTS) {
        throw std::runtime_error(format("n_expert (%u) exceeds LLAMA_MAX_EXPERTS (%d)", hparams.n_expert, LLAMA_MAX_EXPERTS));
    }
    if (n_expert_used_max > hparams.n_expert) {
        throw std::runtime_error(format("n_expert_used_max (%u) exceeds n_expert (%u)", n_expert_used_max, hparams.n_expert));
    }
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t n_exp = hparams.n_expert_layer(il);
        const uint32_t n_exp_used = hparams.n_expert_used(il);
        if (n_exp_used > n_exp) {
            throw std::runtime_error(format("layer %u has n_expert_used (%u) > n_expert (%u)", il, n_exp_used, n_exp));
        }
    }
    if (hparams.n_expert > 0) {
        if (n_expert_used_max == 0) {
            throw std::runtime_error("n_expert > 0 requires n_expert_used_max > 0");
        }
        if (hparams.n_expert_groups >= hparams.n_expert) {
            throw std::runtime_error(format("n_expert_groups (%u) >= n_expert (%u)", hparams.n_expert_groups, hparams.n_expert));
        }
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            const uint32_t n_exp = hparams.n_expert_layer(il);
            if (n_exp > 0) {
                if (hparams.n_expert_groups >= n_exp) {
                    throw std::runtime_error(format("layer %u has n_expert_groups (%u) >= n_expert (%u)", il, hparams.n_expert_groups, n_exp));
                }
                if (hparams.n_expert_groups > 1 && n_exp % hparams.n_expert_groups != 0) {
                    throw std::runtime_error(format("layer %u has n_expert (%u) not divisible by n_expert_groups (%u)", il, n_exp, hparams.n_expert_groups));
                }
            }
        }
        if (hparams.n_expert_groups > 1) {
            if (hparams.n_group_used == 0) {
                throw std::runtime_error("n_expert_groups > 1 requires n_group_used > 0");
            }
            if (hparams.n_group_used >= hparams.n_expert_groups) {
                throw std::runtime_error(format("n_group_used (%u) >= n_expert_groups (%u)", hparams.n_group_used, hparams.n_expert_groups));
            }
        }
    } else {
        if (n_expert_used_max != 0) {
            throw std::runtime_error(format("n_expert == 0 requires n_expert_used_max == 0, got %u", n_expert_used_max));
        }
        if (hparams.n_expert_groups != 0) {
            throw std::runtime_error(format("n_expert == 0 requires n_expert_groups == 0, got %u", hparams.n_expert_groups));
        }
    }

    std::fill(hparams.n_head_arr.begin(),       hparams.n_head_arr.end(),       0);
    std::fill(hparams.n_head_kv_arr.begin(),    hparams.n_head_kv_arr.end(),    0);
    std::fill(hparams.n_ff_arr.begin(),         hparams.n_ff_arr.end(),         0);
    std::fill(hparams.n_ff_exp_arr.begin(),     hparams.n_ff_exp_arr.end(),     0);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(), 1);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 0);
    std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(),    hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(),     hparams.xielu_eps.end(), 0.0f);

    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);
    std::fill(hparams.swiglu_clamp.begin(),       hparams.swiglu_clamp.end(),       0.0f);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer_all, false);

    // Populate deepstack_mapping_arr - initialized to -1 (no deepstack)
    std::fill(hparams.deepstack_mapping_arr.begin(), hparams.deepstack_mapping_arr.end(), -1);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer_all, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = llama_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR,      hparams.rope_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,            hparams.rope_scaling_alpha, false);
    // Lamplight 0132 (upstream #33032): every family reads its file's YaRN settings only with LLAMA_YARN_KEYS=1 (off
    // unless set; it changes words for brains whose file has them but whose family didn't read them). Unset, only the
    // families that read them at b12359 do (grok, k2-horizon, laguna, mistral3, in their own load_arch_hparams).
    if (getenv("LLAMA_YARN_KEYS") != nullptr && atoi(getenv("LLAMA_YARN_KEYS")) != 0) {
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  hparams.yarn_ext_factor,    false);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor,   false);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,     false);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,     false);
    }

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // for decision models
    ml.get_arr(LLM_KV_DECISION_LABELS, decision_labels, false);

    // per-arch hparams
    load_arch_hparams(ml);

    // arch-aware per-layer expert validation (after load_arch_hparams populates n_layer_dense_lead, etc.)
    if (hparams.n_expert > 0) {
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            const uint32_t n_exp = hparams.n_expert_layer(il);
            const uint32_t n_exp_used = hparams.n_expert_used(il);
            if (n_exp_used > n_exp) {
                throw std::runtime_error(format("layer %u has n_expert_used (%u) > n_expert (%u)", il, n_exp_used, n_exp));
            }
            if (arch == LLM_ARCH_ERGO) {
                // Lamplight 0312: a leading dense layer has no experts, so its counts are not checked. Upstream #33735
                // refuses a used count there, which refuses every Ergo file written with one count for all layers
                // (scalar keys, as upstream's own converter writes them).
                if (il < hparams.n_layer_dense_lead) {
                    continue;
                } else if (il < hparams.n_layer()) {
                    if (n_exp == 0) {
                        throw std::runtime_error(format("ergo: routed layer %u has n_expert == 0", il));
                    }
                    if (n_exp_used == 0) {
                        throw std::runtime_error(format("ergo: routed layer %u has n_expert_used == 0", il));
                    }
                }
            } else if (arch != LLM_ARCH_NEMOTRON_H && n_exp > 0 && n_exp_used == 0) {
                if (il >= hparams.n_layer_dense_lead && il < hparams.n_layer() && hparams.moe_every_n_layers == 0) {
                    throw std::runtime_error(format("layer %u has n_expert (%u) > 0 but n_expert_used == 0", il, n_exp));
                }
            }
        }
    }

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

// the trellis gathers index activations and logits without bounds checks in every backend, so a file whose gathers
// are not permutations is rejected once here instead of reading out of bounds at run time
static void check_trellis_gathers(const llama_trellis & trellis) {
    std::vector<int32_t> idx;
    std::vector<uint8_t> seen;
    auto check = [&](const ggml_tensor * t) {
        if (t == nullptr) {
            return;
        }
        const int64_t n = ggml_nelements(t);
        idx.resize(n);
        ggml_backend_tensor_get(t, idx.data(), 0, n * sizeof(int32_t));
        seen.assign(n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int32_t v = idx[i];
            if (v < 0 || v >= n || seen[v]) {
                throw std::runtime_error(format("trellis: %s is not a permutation of [0, %lld): entry %lld is %d",
                        ggml_get_name(t), (long long) n, (long long) i, v));
            }
            seen[v] = 1;
        }
    };
    for (const auto & it : trellis.weights) {
        check(it.second.pin);
        check(it.second.pout);
    }
    check(trellis.vocab_gather);
    check(trellis.embed_gather);
}

// some paths do not use the trellis ops: the MTP block reads its embedding with a plain get_rows and needs a head
// matrix, and the Hadamard input transform is applied only on the plain matmul path
static void check_trellis_uses(const llama_model & model) {
    if (model.trellis.weights.empty()) {
        return;
    }
    for (const auto & it : model.hdmd.rot) {
        if (model.trellis_weight(it.first) != nullptr) {
            throw std::runtime_error(format("trellis: %s is coded and Hadamard-folded; coded weights cannot be folded",
                    ggml_get_name(it.first)));
        }
    }
    const bool plain_embd = model.tok_embd != nullptr && model.trellis_weight(model.tok_embd) == nullptr;
    for (uint32_t il = model.hparams.n_layer(); il < model.hparams.n_layer_all; ++il) {
        const auto & nextn = model.layers[il].nextn;
        if (nextn.eh_proj == nullptr) {
            continue; // MTP block not loaded
        }
        if (nextn.embed_tokens == nullptr && !plain_embd) {
            throw std::runtime_error("trellis: the MTP block needs a plain token embedding (nextn.embed_tokens or an uncoded token_embd.weight)");
        }
        if (nextn.shared_head_head == nullptr && model.output == nullptr) {
            throw std::runtime_error("trellis: the MTP block needs an lm_head (nextn.shared_head_head or output.weight), a banded lm_head has none");
        }
    }
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const bool use_mlock      = params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    const auto & tensor_split = params.tensor_split;

    const int n_layer_all = hparams.n_layer_all;
    const int n_layer_physical = this->n_layer_physical();
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                break;
            }
        }
    }

    // resolve AUTO on systems without mmap support (e.g. iGPUs): fall back to OFF unless mmap is in use; see #28160, #31943
    if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && !ml.use_mmap) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.lazy.mode = LLAMA_LAZY_MODE_OFF;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == LLAMA_LOAD_MODE_AUTO
        ? llama_load_mode_name(ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE)
        : llama_load_mode_name(params.load_mode);

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n_devices();
    }

    const int i_gpu_start = std::max(n_layer_physical + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_physical + 1);
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        const bool is_swa = il < n_layer_all && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
        auto * dev = devices.at(layer_gpu).dev;
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the input layer
    // there is very little benefit to offloading the input layer, so always keep it on the CPU
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };

    // assign the repeating layers to the devices according to the splits
    pimpl->dev_layer.resize(n_layer_physical);
    for (int il = 0; il < n_layer_physical; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer_physical);

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert = hparams.n_expert;

        if (n_expert > 0 && hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(n_layer_all);

        // call the per-model loading function
        load_arch_tensors(ml);

        // generic pass: load optional per-tensor/per-expert ".scale" tensors (e.g. NVFP4 scale2)
        // this avoids having to add scale loading to every architecture
        std::vector<int> first(n_layer_physical, -1);
        for (int il = 0; il < n_layer_all; ++il) {
            auto & layer = layers[il];
            const int i = layer_physical(il);
            if (first[i] >= 0) {
                layer = layers[first[i]];
                continue;
            }
            first[i] = il;

            if (hparams.has_kv(il)) {
                layer.k_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_K, "k_scale", i), {1}, TENSOR_NOT_REQUIRED);
                layer.v_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_V, "v_scale", i), {1}, TENSOR_NOT_REQUIRED);

                if ((layer.k_cache_s && layer.k_cache_s->type != GGML_TYPE_F32) ||
                    (layer.v_cache_s && layer.v_cache_s->type != GGML_TYPE_F32)) {
                    throw std::runtime_error(format("KV cache scales for layer %d must be F32", i));
                }
            }

            // attention weight scales (per-tensor, shape {1})
            if (!layer.wq_s && layer.wq) {
                layer.wq_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_s && layer.wk) {
                layer.wk_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_s && layer.wv) {
                layer.wv_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_s && layer.wo) {
                layer.wo_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_s && layer.wqkv) {
                layer.wqkv_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_s && layer.wqkv_gate) {
                layer.wqkv_gate_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // dense FFN weight scales (per-tensor, shape {1})
            if (!layer.ffn_gate_s && layer.ffn_gate) {
                layer.ffn_gate_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_s && layer.ffn_down) {
                layer.ffn_down_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_s && layer.ffn_up) {
                layer.ffn_up_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // MoE expert weight scales (per-expert, shape {n_expert})
            if (!layer.ffn_gate_exps_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
                if (layer.ffn_up_exps_s && layer.ffn_gate_up_exps) {
                    throw std::runtime_error(format("ffn_up_exps.scale and ffn_gate_up_exps.weight both exist for layer %d", i));
                }
            }
            if (!layer.ffn_up_exps_s && layer.ffn_gate_up_exps) {
                layer.ffn_up_exps_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }

            // recurrent / linear-attention weight scales (per-tensor, shape {1})
            if (!layer.ssm_in_s && layer.ssm_in) {
                layer.ssm_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_s && layer.ssm_out) {
                layer.ssm_out_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_s && layer.ssm_alpha) {
                layer.ssm_alpha_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_s && layer.ssm_beta) {
                layer.ssm_beta_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // input scales
            if (!layer.wq_in_s && layer.wq) {
                layer.wq_in_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_in_s && layer.wk) {
                layer.wk_in_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_in_s && layer.wv) {
                layer.wv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_in_s && layer.wo) {
                layer.wo_in_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_in_s && layer.wqkv) {
                layer.wqkv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_in_s && layer.wqkv_gate) {
                layer.wqkv_gate_in_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_in_s && layer.ffn_gate) {
                layer.ffn_gate_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_in_s && layer.ffn_down) {
                layer.ffn_down_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_in_s && layer.ffn_up) {
                layer.ffn_up_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_exps_in_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_in_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_in_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_in_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_in_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_in_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_in_in_s && layer.ssm_in) {
                layer.ssm_in_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_in_s && layer.ssm_out) {
                layer.ssm_out_in_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_in_s && layer.ssm_alpha) {
                layer.ssm_alpha_in_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_in_s && layer.ssm_beta) {
                layer.ssm_beta_in_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_in_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_in_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
        }
        // output scales
        if (output) {
            // weight scale
            if (!output_s && (ml.get_weight(tn(LLM_TENSOR_OUTPUT, "scale").str().c_str()) ||
                              gguf_find_tensor(ml.metadata, tn(LLM_TENSOR_OUTPUT, "scale").str().c_str()) >= 0)) {
                output_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "scale"), {1}, TENSOR_NOT_REQUIRED);
            }
            // input scale
            if (!output_in_s && (ml.get_weight(tn(LLM_TENSOR_OUTPUT, "input_scale").str().c_str()) ||
                                 gguf_find_tensor(ml.metadata, tn(LLM_TENSOR_OUTPUT, "input_scale").str().c_str()) >= 0)) {
                output_in_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "input_scale"), {1}, TENSOR_NOT_REQUIRED);
            }
        }
        post_arch_tensors(ml);
    }

    ml.done_getting_tensors();

    one_copy = ml.one_copy_used; // Lamplight 0669
    if (!one_copy.empty()) {
        LLAMA_LOG_INFO("%s: one copy of the layers this brain's file repeats: %zu tensors (%.1f MiB) use an earlier layer's memory\n",
                __func__, one_copy.size(), ml.one_copy_bytes/1048576.0);
    }

    if (per_layer_tok_embd && ml.lazy.has(per_layer_tok_embd)) {
        LLAMA_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, per_layer_tok_embd->name);

        can_prefetch.insert(per_layer_tok_embd);
        if (const auto * w = ml.get_weight(ggml_get_name(per_layer_tok_embd)); w != nullptr && w->idx < ml.file_paths.size()) {
            can_prefetch_file[per_layer_tok_embd] = { ml.file_paths[w->idx], w->offs }; // Lamplight 0426
        }
    }

    if (output && tok_embd &&
            strcmp(output->name, tok_embd->name) == 0 &&
            (output_s || output_in_s)) {
        throw std::runtime_error("output scales require a separate output weight");
    }
    // populate tensors_by_name
    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    // per-tensor activation precision policy
    prec_policy.load(ml, *this);

    llama_load_mem_report("before mapping");
    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);
    pimpl->mappings.reserve(ml.mappings.size());

    // create the backend buffers
    // note: the buffers are owned by pimpl->ctxs_bufs, this is a raw-pointer view used to load the data
    std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> ctx_bufs;
    ctx_bufs.reserve(ml.ctx_map.size());

    // reserve hint: each context creates one buffer per file, or more when its tensors are spread
    //     across disjoint ranges of a file (see get_mapping_ranges)
    pimpl->ctxs_bufs.reserve(ml.ctx_map.size() * ml.files.size());

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy context is mapped whatever the load mode, but the memory-fit pass maps nothing
        const bool is_lazy_mapped = ctx_key.lazy && !ml.no_alloc;

        if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
            GGML_ASSERT(!ml.no_alloc);
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // map the mmap regions that contain the tensors of this context
                // this is important for metal with apple silicon: a backend buffer pins everything it
                //     wraps, so the regions owned by the other contexts (lazy tensors read on demand
                //     from disk, MoE tensors kept on the CPU, etc) are left out and stay out of RAM
                // this also allows using partial offloading when the model size exceeds the metal buffer
                //     size, but not the RAM size
                void * addr = ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                    }
                    bufs.emplace_back(buf);
                }
            }
        } else if (!ml.no_alloc && !use_mlock && ggml_backend_buft_is_host(buft) && [&] {
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (llama_pin_pieces_wanted() && strstr(ggml_get_name(t), "_exps") != nullptr) { return true; }
                    if (llama_embd_map_wanted() && strncmp(ggml_get_name(t), "token_embd", 10) == 0) { return true; }
                }
                return false; }()) {
            // Lamplight 0423: each expert table in a buffer of its own, the rest in one, so a table's RAM can be given
            // back (and taken again) on its own while running (llama_pin_experts_live).
            // Lamplight 0622: the word table too (LLAMA_EMBD_MAP=1), so it can go onto the file's map after the load
            const bool pieces = llama_pin_pieces_wanted();
            const bool embd   = llama_embd_map_wanted();
            pimpl->pin_paths = ml.file_paths;
            const size_t align = ggml_backend_buft_get_alignment(buft);
            std::vector<ggml_tensor *> others;
            size_t rest = 0;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (t->view_src != nullptr) {
                    continue; // allocated with its source
                }
                const bool is_embd = embd && pimpl->embd.t == nullptr && strcmp(ggml_get_name(t), "token_embd.weight") == 0;
                if (is_embd) {
                    const auto * w = ml.get_weight(ggml_get_name(t));
                    if (w == nullptr || w->offs % 32 != 0) {
                        others.push_back(t);
                        rest += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
                        continue;
                    }
                }
                if (!is_embd && (!pieces || strstr(ggml_get_name(t), "_exps") == nullptr)) {
                    others.push_back(t);
                    rest += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
                    continue;
                }
                ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t));
                if (b == nullptr) {
                    throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                }
                if (ggml_backend_tensor_alloc(b, t, ggml_backend_buffer_get_base(b)) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error(format("unable to place %s in its own %s buffer", ggml_get_name(t), ggml_backend_buft_name(buft)));
                }
                bufs.emplace_back(b);
                llama_model::impl::pin_piece pc;
                pc.t    = t;
                pc.buft = buft;
                pc.own  = b;
                if (const auto * w = ml.get_weight(ggml_get_name(t)); w != nullptr && w->offs % 32 == 0) {
                    pc.idx  = w->idx; // the map starts on a page, so its tables sit as the file aligns them (GGUF: 32)
                    pc.offs = w->offs;
                }
                if (is_embd) {
                    pimpl->embd = std::move(pc);
                } else {
                    pimpl->pins.push_back(std::move(pc));
                }
            }
            if (!others.empty()) {
                ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, rest + align);
                if (b == nullptr) {
                    throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                }
                ggml_tallocr ta = ggml_tallocr_new(b);
                for (ggml_tensor * t : others) {
                    if (ggml_tallocr_alloc(&ta, t) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error(format("unable to place %s in the %s buffer", ggml_get_name(t), ggml_backend_buft_name(buft)));
                    }
                }
                bufs.emplace_back(b);
            }
            // views share their source's memory
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (t->view_src != nullptr && t->data == nullptr) {
                    ggml_backend_view_init(t);
                }
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            // lock the buffers that hold the tensors: a multi_buffer has no base, and its parts are pageable memory when pinning fails
            if (use_mlock && !ml.no_alloc && ggml_backend_buffer_is_host(buf)) {
                std::vector<ggml_backend_buffer_t> lock_bufs;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->buffer != nullptr && std::find(lock_bufs.begin(), lock_bufs.end(), t->buffer) == lock_bufs.end()) {
                        lock_bufs.push_back(t->buffer);
                    }
                }
                for (ggml_backend_buffer_t lock_buf : lock_bufs) {
                    pimpl->mlock_bufs.emplace_back(new llama_mlock);
                    auto & mlock_buf = pimpl->mlock_bufs.back();
                    mlock_buf->init   (ggml_backend_buffer_get_base(lock_buf));
                    mlock_buf->grow_to(ggml_backend_buffer_get_size(lock_buf));
                }
            }
            bufs.emplace_back(buf);
        }

        std::vector<ggml_backend_buffer_t> buf_ptrs;
        buf_ptrs.reserve(bufs.size());

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            buf_ptrs.emplace_back(buf.get());
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_bufs.emplace_back(ctx, std::move(buf_ptrs));
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_physical);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_physical + 1;
        const int max_offloadable_layers       = n_layer_physical + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc) {
        return true;
    }

    // without mmap, load non-host buffers first: their tensors go through a staging buffer, which is cheapest while the fewest weights are resident
    if (!ml.use_mmap) {
        std::stable_partition(ctx_bufs.begin(), ctx_bufs.end(), [](const auto & x) {
            const auto & bufs = x.second;
            return !bufs.empty() && !ggml_backend_buffer_is_host(bufs[0]);
        });
    }

    llama_load_mem_report("buffers made");

    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
        if (!ml.load_all_data(ctx, bufs, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }
    // Lamplight 0622: the word table goes onto the file's map: a step reads only the rows of its words, so most of its
    // pages never come in, and GUPPI's trim (0387) gives the rest back under the free line
    if (pimpl->embd.t != nullptr && pimpl->embd.own != nullptr) {
        std::lock_guard<std::mutex> lock(pimpl->pin_mtx);
        std::string why;
        const size_t n = pin_move_to_map(*pimpl, SIZE_MAX, why);
        if (n > 0) {
            // npc nmem2 (Dec 29, Nano WICK-2-R): with the table cold on the map, each new word's row came from the
            // drive at first touch, and writing ran 12-15% slower on CUDA, 8% on Vulkan. Read once through the file
            // cache, its pages wait as standby memory (counted as free) and a first touch is a soft fault.
            // LLAMA_EMBD_MAP_WARM=0 skips it
            const char * warm = getenv("LLAMA_EMBD_MAP_WARM");
            if (!(warm && strcmp(warm, "0") == 0) && pimpl->embd.idx < pimpl->pin_paths.size()) {
                try {
                    const int64_t t0 = ggml_time_us();
                    llama_file f(pimpl->pin_paths[pimpl->embd.idx].c_str(), "rb");
                    std::vector<uint8_t> tmp(4u << 20);
                    f.seek(pimpl->embd.offs, SEEK_SET);
                    for (size_t done = 0; done < n; ) {
                        const size_t k = std::min(tmp.size(), n - done);
                        f.read_raw(tmp.data(), k);
                        done += k;
                    }
                    LLAMA_LOG_INFO("%s: the word table's pages read into the file cache in %.2f s (LLAMA_EMBD_MAP_WARM=0 skips)\n", __func__, (ggml_time_us() - t0)/1e6);
                } catch (const std::exception & e) {
                    LLAMA_LOG_WARN("%s: the word table's pages could not be read ahead: %s\n", __func__, e.what());
                }
            }
            LLAMA_LOG_INFO("%s: the word table (%.0f MiB) reads from the file's map; its RAM goes back (0622, LLAMA_EMBD_MAP=1)\n", __func__, n/1048576.0);
        } else {
            LLAMA_LOG_WARN("%s: the word table stays in RAM: %s\n", __func__, why.c_str());
        }
        llama_load_mem_report("word table on the map");
    }
    grow_deferred = std::move(ml.grow_deferred); // Lamplight 0299
    if (ml.grow) {
        llama_grow_log_stats("brain loaded, experts still to come");
    }

    // Lamplight 0141: the parts of the mapped file that stay in RAM, read once by a helper so the first answer
    // finds their pages mapped (off unless LLAMA_PAGE_WARM=1)
    std::vector<std::pair<const uint8_t *, size_t>> warm_ranges;
    double warm_mib = 0.0;
    const char * warm_env  = getenv("LLAMA_PAGE_WARM");
    const char * drive_env = getenv("LLAMA_MOE_DRIVE");
    const bool warm_on = warm_env && strcmp(warm_env, "1") == 0;
    const bool drive_on = drive_env && atoi(drive_env) > 0;
    if (warm_on && use_mmap_buffer && ml.use_mmap && !drive_on) {
        for (const auto & [name, t] : tensors_by_name) {
            if (t == nullptr || t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer) || ml.lazy.has(t)) {
                continue;
            }
            const uint8_t * d = (const uint8_t *) t->data;
            for (const auto & m : ml.mappings) {
                const uint8_t * a = (const uint8_t *) m->addr();
                if (d >= a && d + ggml_nbytes(t) <= a + m->size()) {
                    warm_ranges.emplace_back(d, ggml_nbytes(t));
                    warm_mib += ggml_nbytes(t)/1048576.0;
                    break;
                }
            }
        }
    }

    if (use_mmap_buffer) {
        for (auto & mapping : ml.mappings) {
            pimpl->mappings.emplace_back(std::move(mapping));
        }
    }

    if (!warm_on) {
        // off unless LLAMA_PAGE_WARM=1: nothing to say
    } else if (drive_on) {
        LLAMA_LOG_WARN("%s: page warm-up (0141): NOT USED, the drive tier keeps the experts on the drive\n", __func__);
    } else if (!(use_mmap_buffer && ml.use_mmap)) {
        LLAMA_LOG_WARN("%s: page warm-up (0141): NOT USED, the brain was read into RAM, not mapped\n", __func__);
    } else {
        const char * fl = getenv("LLAMA_MOE_RAM_FLOOR_MIB");
        const double floor_mib = fl && atof(fl) >= 0 ? atof(fl) : 512.0;
        const double avail = llama_page_warm_avail_mib();
        if (const char * why = llama_page_warm_refuse(warm_mib, avail, floor_mib)) {
            LLAMA_LOG_WARN("%s: page warm-up (0141): NOT USED, %s (%.0f MiB to read, %.0f MiB free, floor %.0f MiB)\n",
                    __func__, why, warm_mib, avail, floor_mib);
        } else {
            LLAMA_LOG_WARN("%s: page warm-up (0141): reading %.0f MiB of the brain file in the background\n", __func__, warm_mib);
            pimpl->page_warm.w = llama_page_warm_start(std::move(warm_ranges));
        }
    }

    // Lamplight 0050: where each mapped expert tensor lies in its file, for the MoE cache's drive tier
    if (const char * dr = getenv("LLAMA_MOE_DRIVE"); dr && atoi(dr) > 0 && ml.use_mmap) {
        for (const auto & [name, w] : ml.weights_map) {
            if (name.find("_exps") != std::string::npos && w.idx < ml.file_paths.size()) {
                expert_file_of[name] = { ml.file_paths[w.idx], w.offs };
            }
        }
    }

    // Lamplight 0030: read the lazy lookup tables with unbuffered I/O into a window of our own
    if (const char * td = getenv("LLAMA_TABLE_DIRECT"); td && strcmp(td, "1") == 0) {
        const char * tm = getenv("LLAMA_TABLE_DIRECT_MIB");
        const double mib = tm && atof(tm) > 0 ? atof(tm) : 512.0; // a fraction is fine (the tests use a tiny window)
        if (can_prefetch.empty()) {
            LLAMA_LOG_INFO("%s: LLAMA_TABLE_DIRECT=1, but this brain has no lookup table read on demand\n", __func__);
        }
        for (const ggml_tensor * ct : can_prefetch) {
            ggml_tensor * t = const_cast<ggml_tensor *>(ct);
            const auto * w = ml.get_weight(ggml_get_name(t));
            if (w == nullptr || w->idx >= ml.file_paths.size()) {
                LLAMA_LOG_WARN("%s: !!! table window NOT USED for %s: its file is not known\n", __func__, ggml_get_name(t));
                continue;
            }
            if (auto * win = llama_table_window_open(t, ml.file_paths[w->idx], w->offs, (size_t) (mib*1048576.0))) {
                pimpl->table_windows.list.push_back(win);
            }
        }
    }

    // Lamplight 0305: a live row mask for the word-pair table (Models ask A11)
    if (const char * tc = getenv("LLAMA_TABLE_COUNT"); tc && *tc) {
        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_HY_V4_FLASH) && per_layer_tok_embd) {
            per_layer_tok_embd_count = llama_table_count_from_env(ggml_get_name(per_layer_tok_embd), per_layer_tok_embd->ne[1]);
        } else {
            LLAMA_LOG_WARN("%s: !!! LLAMA_TABLE_COUNT NOT USED: only the word table (per_layer_token_embd) of a qwen4exp or hy_v4_flash brain is counted\n", __func__);
        }
    }
    if (const char * tk = getenv("LLAMA_TABLE_KEEP"); tk && *tk) {
        if (arch == LLM_ARCH_QWEN4EXP && per_layer_tok_embd) {
            per_layer_tok_embd_keep = llama_table_keep_from_env(ggml_get_name(per_layer_tok_embd), per_layer_tok_embd->ne[1]);
        } else {
            LLAMA_LOG_WARN("%s: !!! LLAMA_TABLE_KEEP NOT USED: only a qwen4exp brain's word-pair table (per_layer_token_embd) has a row mask\n", __func__);
        }
    }

    // Lamplight 0331 (word-table model 1b): the second hash head's map and mask, on the host; the rows it names are
    // hidden from the first head
    // Lamplight 0334: with its own table (ple2_table) nothing is hidden: the slots index that table, and the first head
    // reads every row as before
    if (ple2_table && ple2_token_mask) {
        ple2_mask_host.resize(ggml_nelements(ple2_token_mask));
        ggml_backend_tensor_get(ple2_token_mask, ple2_mask_host.data(), 0, ggml_nbytes(ple2_token_mask));
        size_t n_cov = 0;
        for (uint8_t m : ple2_mask_host) {
            n_cov += m != 0;
        }
        LLAMA_LOG_WARN("%s: second hash head (word-table model 1b, own table %s): %u heads over %u-grams, %lld slots, %zu of %zu tokens covered\n",
                __func__, ggml_type_name(ple2_table->type), hparams.ple2_n_heads, hparams.ple2_ngram_size, (long long) ple2_table->ne[1], n_cov, ple2_mask_host.size());
    }
    if (ple2_rows && ple2_token_mask && per_layer_tok_embd) {
        ple2_rows_host.resize(ggml_nelements(ple2_rows));
        ggml_backend_tensor_get(ple2_rows, ple2_rows_host.data(), 0, ggml_nbytes(ple2_rows));
        ple2_mask_host.resize(ggml_nelements(ple2_token_mask));
        ggml_backend_tensor_get(ple2_token_mask, ple2_mask_host.data(), 0, ggml_nbytes(ple2_token_mask));
        const int64_t n_rows = per_layer_tok_embd->ne[1];
        ple2_hidden.assign((size_t) (n_rows + 63) / 64, 0);
        for (int32_t r : ple2_rows_host) {
            if (r < 0 || r >= n_rows) {
                throw std::runtime_error(format("ple2_rows names row %d, but %s has %lld rows", r, per_layer_tok_embd->name, (long long) n_rows));
            }
            ple2_hidden[r >> 6] |= 1ull << (r & 63);
        }
        size_t n_cov = 0;
        for (uint8_t m : ple2_mask_host) {
            n_cov += m != 0;
        }
        LLAMA_LOG_WARN("%s: second hash head (word-table model 1b): %u heads over %u-grams, %zu slots, %zu of %zu tokens covered\n",
                __func__, hparams.ple2_n_heads, hparams.ple2_ngram_size, ple2_rows_host.size(), n_cov, ple2_mask_host.size());
    }

    if (per_layer_tok_embd_s) {
        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    post_load_data(); // Lamplight 0111

    load_tensors_hadamard();

    check_trellis_gathers(trellis);
    check_trellis_uses(*this);

    return true;
}

// read and check the prism.hadamard metadata, and record the folded weights (load_tensors_hadamard makes the tensors)
void llama_model_base::load_hparams_hadamard(llama_model_loader & ml) {
    uint32_t hadamard_version = 0;
    ml.get_key(LLM_KV_PRISM_HADAMARD_TIED_OUTPUT, hdmd.tied_output, false);
    if (ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, hadamard_version, false)) {
        if (hadamard_version != 1 && hadamard_version != 2) {
            throw std::runtime_error(format("unsupported prism.hadamard.version: %u", hadamard_version));
        }

        if ((hadamard_version == 2) != hdmd.tied_output) {
            throw std::runtime_error("prism.hadamard version 2 requires tied_output=true; version 1 forbids it");
        }
        if (hdmd.tied_output && ml.get_weight("output.weight")) {
            throw std::runtime_error("prism.hadamard.tied_output requires output.weight to be absent");
        }

        uint32_t block_size = 0;
        std::string transform;
        std::string axis;
        std::string sign_mode;
        std::vector<std::string> weight_names;

        ml.get_key(LLM_KV_PRISM_HADAMARD_BLOCK_SIZE, block_size);
        ml.get_key(LLM_KV_PRISM_HADAMARD_TRANSFORM, transform);
        ml.get_key(LLM_KV_PRISM_HADAMARD_AXIS, axis);
        ml.get_key(LLM_KV_PRISM_HADAMARD_SIGN_MODE, sign_mode);
        ml.get_arr(LLM_KV_PRISM_HADAMARD_WEIGHT_NAMES, weight_names);

        if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
            throw std::runtime_error(format("invalid prism.hadamard.block_size: %u", block_size));
        }
        if (transform != "normalized-sylvester-walsh-hadamard") {
            throw std::runtime_error(format("unsupported prism.hadamard.transform: %s", transform.c_str()));
        }
        if (axis != "input-last-dimension") {
            throw std::runtime_error(format("unsupported prism.hadamard.axis: %s", axis.c_str()));
        }
        if (sign_mode != "identity" && sign_mode != "explicit") {
            throw std::runtime_error(format("unsupported prism.hadamard.sign_mode: %s", sign_mode.c_str()));
        }
        if (weight_names.empty()) {
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        }

        if (sign_mode == "explicit") {
            std::vector<int32_t> sign_widths;
            std::vector<int32_t> sign_values;
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_WIDTHS, sign_widths);
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_VALUES, sign_values);
            // explicit mode with no widths gives an empty sign table, which acts as identity and changes the model
            if (sign_widths.empty()) {
                throw std::runtime_error("prism.hadamard.sign_mode is explicit but sign_widths is empty");
            }
            size_t off = 0;
            for (const int32_t width : sign_widths) {
                if (width <= 0 || (uint32_t) width % block_size != 0 || off + width > sign_values.size()) {
                    throw std::runtime_error(format("invalid prism.hadamard sign width: %d", width));
                }
                if (hdmd.sign_data.count(width)) {
                    throw std::runtime_error(format("duplicate prism.hadamard sign width: %d", width));
                }
                auto & vec = hdmd.sign_data[width];
                vec.assign(sign_values.begin() + off, sign_values.begin() + off + width);
                for (const int32_t v : vec) {
                    if (v != 1 && v != -1) {
                        throw std::runtime_error("prism.hadamard sign values must be +/-1");
                    }
                }
                off += width;
            }
            if (off != sign_values.size()) {
                throw std::runtime_error("prism.hadamard.sign_values length mismatch");
            }
        }

        ml.get_key(LLM_KV_PRISM_HADAMARD_GDN_V_GROUPED, hdmd.gdn_v_grouped, false);

        // only build_lora_mm/build_lora_mm_id apply the transform: refuse archs and tensor kinds that can skip them
        switch (arch) {
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_QWEN3:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_QWEN3NEXT:
            case LLM_ARCH_QWEN4EXP: // Lamplight 0459 (upstream #34647)
                break;
            default:
                throw std::runtime_error(format(
                    "prism.hadamard: arch '%s' is not verified to apply the activation transform to all folded weights",
                    llm_arch_name(arch)));
        }

        // a folded weight W_f = W*D*H is the weight W with the +1/-1 signs D and the normalized block Hadamard H folded in
        // H*H = I and D*D = I, so W*x = W_f*(H*(D*x)): the graph applies D, then H, to the matmul input
        const auto is_foldable_weight = [](const std::string & name) {
            static const char * kinds[] = {
                "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_qkv_gate", "attn_output",
                "ffn_gate", "ffn_up", "ffn_down",
                "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                "ssm_out",
            };
            if (name == "output.weight") {
                return true; // the output head is built through build_lora_mm in every arch
            }
            if (name.compare(0, 4, "blk.") != 0) {
                return false;
            }
            size_t pos = 4;
            while (pos < name.size() && isdigit((unsigned char) name[pos])) {
                pos++;
            }
            if (pos == 4 || pos >= name.size() || name[pos] != '.') {
                return false;
            }
            pos++;
            for (const char * kind : kinds) {
                const std::string suffix = std::string(kind) + ".weight";
                if (name.compare(pos, std::string::npos, suffix) == 0) {
                    return true;
                }
            }
            return false;
        };

        for (const auto & weight_name : weight_names) {
            if (!is_foldable_weight(weight_name)) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not on a verified Hadamard-aware matmul path", weight_name.c_str()));
            }
            if (!hdmd.weight_blocks.emplace(weight_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard weight: %s", weight_name.c_str()));
            }
        }

        // tables read by row lookup store latent rows: the inverse transform goes on the lookup result
        std::vector<std::string> inverse_names;
        ml.get_arr(LLM_KV_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, inverse_names, false);
        for (const auto & name : inverse_names) {
            // the graph applies the inverse only after the token-embedding lookup, other latent tables stay rotated
            if (name != "token_embd.weight") {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not a verified inverse-after-lookup table", name.c_str()));
            }
            if (hdmd.weight_blocks.count(name) || !hdmd.inverse_blocks.emplace(name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard inverse weight: %s", name.c_str()));
            }
        }
    }

    if (hdmd.tied_output) {
        if (hadamard_version != 2) {
            throw std::runtime_error("prism.hadamard.tied_output requires version 2");
        }
        const auto it = hdmd.inverse_blocks.find("token_embd.weight");
        if (it == hdmd.inverse_blocks.end()) {
            throw std::runtime_error("prism.hadamard.tied_output requires a latent token embedding");
        }
        hdmd.weight_blocks.emplace("token_embd.weight", it->second);
    } else if (hdmd.inverse_blocks.count("token_embd.weight") && !ml.get_weight("output.weight")) {
        throw std::runtime_error("a tied Hadamard output requires version 2 and tied_output=true");
    }
}

// make one Hadamard matrix per block size and one sign vector per width (the GGUF does not contain them)
// each tensor goes on the buffer type of its weights (never a CPU extra type), and each transform goes in hdmd.rot or hdmd.inv
void llama_model_base::load_tensors_hadamard() {
    if (hdmd.weight_blocks.empty() && hdmd.inverse_blocks.empty()) {
        return;
    }

    struct hadamard_rotation {
        uint32_t block_size;
        ggml_backend_buffer_type_t buft;
        ggml_tensor * tensor;
    };

    std::vector<hadamard_rotation> rotations;
    std::map<std::pair<uint32_t, ggml_backend_buffer_type_t>, ggml_tensor *> sign_tensors;

    const std::pair<const std::unordered_map<std::string, uint32_t> *, llama_hadamard_rotations *> groups[] = {
        { &hdmd.weight_blocks,  &hdmd.rot },
        { &hdmd.inverse_blocks, &hdmd.inv  },
    };
    // inverse transforms use the buffer type of the forward rotations, not the host type of a CPU-mapped table (no PCIe round trip per token)
    ggml_backend_buffer_type_t preferred_buft = nullptr;

    for (const auto & [blocks, target] : groups) {
        for (const auto & entry : *blocks) {
            const std::string & weight_name = entry.first;
            const uint32_t block_size = entry.second;
            const ggml_tensor * weight = get_tensor(weight_name.c_str());
            if (hdmd.tied_output && weight_name == "token_embd.weight") {
                weight = target == &hdmd.rot ? output : tok_embd;
                if (!weight || strcmp(weight->name, "token_embd.weight") != 0) {
                    throw std::runtime_error("prism.hadamard.tied_output is not bound to the token embedding");
                }
            }
            if (weight == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight not found: %s", weight_name.c_str()));
            }
            if (weight->ne[0] % block_size != 0) {
                throw std::runtime_error(format(
                    "prism.hadamard block size %u does not divide input dimension %lld for %s",
                    block_size, (long long) weight->ne[0], weight_name.c_str()));
            }
            if (weight->buffer == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight has no buffer: %s", weight_name.c_str()));
            }

            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(weight->buffer);
            // CPU extra buffer types (e.g. CPU_REPACK) only accept tensors they can repack
            if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
                if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    buft = ggml_backend_dev_buffer_type(dev);
                }
            }
            if (target == &hdmd.rot) {
                preferred_buft = buft;
            } else if (preferred_buft) {
                buft = preferred_buft;
            }
            auto it = std::find_if(rotations.begin(), rotations.end(),
                    [block_size, buft](const hadamard_rotation & rotation) {
                        return rotation.block_size == block_size && rotation.buft == buft;
                    });

            if (it == rotations.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ ggml_tensor_overhead(),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context_ptr ctx { ggml_init(params) };
                if (!ctx) {
                    throw std::runtime_error("failed to create Hadamard rotation context");
                }

                ggml_tensor * rotation = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, block_size, block_size);
                char rotation_name[GGML_MAX_NAME];
                snprintf(rotation_name, sizeof(rotation_name), "prism.hadamard.%u", block_size);
                ggml_set_name(rotation, rotation_name);

                ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                if (!buffer) {
                    throw std::runtime_error(format("unable to allocate %s Hadamard rotation buffer", ggml_backend_buft_name(buft)));
                }
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<float> data((size_t) block_size * block_size);
                const float scale = 1.0f / sqrtf((float) block_size);
                for (uint32_t row = 0; row < block_size; ++row) {
                    for (uint32_t col = 0; col < block_size; ++col) {
                        uint32_t parity = row & col;
                        parity ^= parity >> 16;
                        parity ^= parity >> 8;
                        parity ^= parity >> 4;
                        parity ^= parity >> 2;
                        parity ^= parity >> 1;
                        data[(size_t) row * block_size + col] = (parity & 1) ? -scale : scale;
                    }
                }
                ggml_backend_tensor_set(rotation, data.data(), 0, data.size() * sizeof(float));

                std::vector<ggml_backend_buffer_ptr> buffers;
                buffers.emplace_back(std::move(buffer));
                pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                rotations.push_back({ block_size, buft, rotation });
                it = std::prev(rotations.end());
            }

            ggml_tensor * sign_tensor = nullptr;
            if (!hdmd.sign_data.empty()) {
                const uint32_t width = (uint32_t) weight->ne[0];
                const auto sd = hdmd.sign_data.find(width);
                if (sd == hdmd.sign_data.end()) {
                    throw std::runtime_error(format(
                        "prism.hadamard has no sign vector for width %u (%s)", width, weight_name.c_str()));
                }
                const auto key = std::make_pair(width, buft);
                auto st = sign_tensors.find(key);
                if (st == sign_tensors.end()) {
                    ggml_init_params params = {
                        /*.mem_size   =*/ ggml_tensor_overhead(),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    ggml_context_ptr ctx { ggml_init(params) };
                    if (!ctx) {
                        throw std::runtime_error("failed to create Hadamard sign context");
                    }

                    ggml_tensor * signs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
                    char sign_name[GGML_MAX_NAME];
                    snprintf(sign_name, sizeof(sign_name), "prism.hadamard.signs.%u", width);
                    ggml_set_name(signs, sign_name);

                    ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                    if (!buffer) {
                        throw std::runtime_error(format("unable to allocate %s Hadamard sign buffer", ggml_backend_buft_name(buft)));
                    }
                    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                    std::vector<float> data(width);
                    for (uint32_t i = 0; i < width; ++i) {
                        data[i] = (float) sd->second[i];
                    }
                    ggml_backend_tensor_set(signs, data.data(), 0, data.size() * sizeof(float));

                    std::vector<ggml_backend_buffer_ptr> buffers;
                    buffers.emplace_back(std::move(buffer));
                    pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                    st = sign_tensors.emplace(key, signs).first;
                }
                sign_tensor = st->second;
            }

            llama_hadamard_transform transform { it->tensor, sign_tensor };
            // the GDN output projection reads its value heads in tiled order, see set_gdn_v_perm
            if (hdmd.gdn_v_grouped && weight_name.find(".ssm_out.") != std::string::npos &&
                !transform.set_gdn_v_perm(weight->ne[0], hparams.ssm_dt_rank, hparams.ssm_n_group)) {
                throw std::runtime_error(format("prism.hadamard: bad GDN head geometry for %s", weight_name.c_str()));
            }
            target->emplace(weight, transform);
        }
    }

    LLAMA_LOG_INFO("%s: loaded %zu Hadamard-folded weight(s) (%zu inverse-lookup) using %zu rotation(s) and %zu sign vector(s)\n",
            __func__, hdmd.rot.size() + hdmd.inv.size(), hdmd.inv.size(), rotations.size(), sign_tensors.size());
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // BE 0150: a file whose output head is in bands (output.band0.weight, output.band1.weight, ... and
    // output.band_pos) has no output.weight. The arch asks for the head here; it gets band 0, and every band
    // and the positions are created with it. The graph sees model.output == band 0 and multiplies by every band.
    if (tn.tensor == LLM_TENSOR_OUTPUT && tn.bid == -1 && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 &&
            ne.size() == 2 && !(flags & TENSOR_SKIP) && ml.get_tensor_meta("output.band0.weight") != nullptr) {
        if (!model->output_bands.empty()) {
            return model->output_bands[0];
        }
        static const char * band_suffix[] = {
            "band0.weight",  "band1.weight",  "band2.weight",  "band3.weight",  "band4.weight",  "band5.weight",
            "band6.weight",  "band7.weight",  "band8.weight",  "band9.weight",  "band10.weight", "band11.weight",
            "band12.weight", "band13.weight", "band14.weight", "band15.weight", "band16.weight", "band17.weight",
            "band18.weight", "band19.weight", "band20.weight", "band21.weight", "band22.weight", "band23.weight",
            "band24.weight", "band25.weight", "band26.weight", "band27.weight", "band28.weight", "band29.weight",
            "band30.weight", "band31.weight",
        };
        const int64_t n_embd_head = ne.begin()[0];
        const int64_t n_vocab_head = ne.begin()[1];
        int64_t rows = 0;
        for (const char * suf : band_suffix) {
            const std::string name = std::string("output.") + suf;
            const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
            if (meta == nullptr) {
                break;
            }
            if (meta->ne[0] != n_embd_head || meta->ne[2] != 1 || meta->ne[3] != 1) {
                throw std::runtime_error(format("%s: wrong shape for a band of the output head", name.c_str()));
            }
            model->output_bands.push_back(create_tensor(ml, this->tn(LLM_TENSOR_OUTPUT, suf), {n_embd_head, meta->ne[1]}, 0));
            rows += meta->ne[1];
        }
        if (ml.get_tensor_meta("output.band32.weight") != nullptr) {
            throw std::runtime_error("the output head has more than 32 bands");
        }
        if (rows != n_vocab_head) {
            throw std::runtime_error(format("the output head's bands hold %lld rows, the vocabulary has %lld",
                    (long long) rows, (long long) n_vocab_head));
        }
        model->output_band_pos = create_tensor(ml, this->tn(LLM_TENSOR_OUTPUT, "band_pos"), {n_vocab_head}, 0);
        LLAMA_LOG_INFO("%s: output head in %zu bands (bits by word)\n", __func__, model->output_bands.size());
        return model->output_bands[0];
    }
    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        // blocks that are not model layers (e.g. the blocks of a head) go with the output
        buft_list_layer = (size_t) tn.bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(tn.bid).buft_list : pimpl->dev_output.buft_list;
    }
    // a coded weight is read only by the trellis ops that build_lora_mm and build_inp_embd emit, with the sides
    // created below; any other use would reach a plain op that no backend runs on a coded type
    const ggml_tensor * meta = ml.get_tensor_meta(tn.str().c_str());
    if (meta != nullptr && ggml_is_trellis_type(meta->type) && !(flags & TENSOR_SKIP)) {
        if (flags & TENSOR_DUPLICATED) {
            throw std::runtime_error(format("trellis: %s is coded and also used as another tensor (a tied embedding); "
                    "coded tensors cannot be shared", tn.str().c_str()));
        }
        ggml_op op = GGML_OP_NONE;
        try {
            op = llm_tensor_info_for(tn.tensor).op;
        } catch (const std::out_of_range &) {
            // ml.create_tensor reports the missing mapping
        }
        // Lamplight 0139: and the experts (mul_mat_id, ggml_trellis_mul_mat_id)
        if (op != GGML_OP_NONE && op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID &&
                !(op == GGML_OP_GET_ROWS && tn.tensor == LLM_TENSOR_TOKEN_EMBD)) {
            throw std::runtime_error(format("trellis: %s is coded, but only linear weights, experts and the token embedding can be "
                    "(this tensor is used by %s)", tn.str().c_str(), ggml_op_name(op)));
        }
    }
    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags);
    if (t != nullptr && ggml_is_trellis_type(t->type)) {
        create_trellis_sides(ml, tn, t);
    }
    return t;
}

// the trellis ops assert their inputs' types; a file with other types is refused here, naming the tensor
static void check_trellis_type(const ggml_tensor * t, ggml_type type) {
    if (t != nullptr && t->type != type) {
        throw std::runtime_error(format("trellis: %s is %s, expected %s", ggml_get_name(t), ggml_type_name(t->type),
                ggml_type_name(type)));
    }
}

// trellis fork: the side tensors are named after the weight, its suffix's trailing "weight" replaced by trellis_<side>
// (blk.0.attn_qkv.weight -> blk.0.attn_qkv.trellis_pre), and created with the weight's tensor info, so they land on its
// device and buffer type
void llama_model_base::create_trellis_sides(llama_model_loader & ml, const LLM_TN_IMPL & tn, ggml_tensor * w) {
    std::string base = tn.suffix != nullptr ? tn.suffix : "";
    if (base == "weight") {
        base.clear();
    } else if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
        base.resize(base.size() - 7);
    } else {
        throw std::runtime_error(format("trellis: coded tensor %s does not end in weight", tn.str().c_str()));
    }
    auto side = [&](const char * what, const std::initializer_list<int64_t> & ne, int flags) {
        const std::string suffix = base.empty() ? std::string(what) : base + "." + what;
        const LLM_TN_IMPL stn(tn.arch, tn.tensor, suffix.c_str(), tn.bid, tn.xid);
        return create_tensor(ml, stn, ne, flags);
    };
    const int64_t K = w->ne[0], N = w->ne[1], E = w->ne[2];
    llama_trellis_weight tw;
    bool experts = false;
    try {
        experts = llm_tensor_info_for(tn.tensor).op == GGML_OP_MUL_MAT_ID;
    } catch (const std::out_of_range &) {
    }
    if (experts) {  // Lamplight 0139: one side per expert, no gathers
        if (w->ne[3] != 1) {
            throw std::runtime_error(format("trellis: coded experts %s must be [K, N, n_expert]", tn.str().c_str()));
        }
        tw.s16  = side("trellis_s16",  {K / 16, E}, 0);
        tw.pre  = side("trellis_pre",  {K, E},      0);
        tw.post = side("trellis_post", {N, E},      0);
        trellis.experts = true;
    } else {
        tw.s16  = side("trellis_s16",  {K / 16}, 0);
        tw.pre  = side("trellis_pre",  {K},      0);
        tw.post = side("trellis_post", {N},      0);
        tw.pin  = side("trellis_pin",  {K},      TENSOR_NOT_REQUIRED);
        tw.pout = side("trellis_pout", {N},      TENSOR_NOT_REQUIRED);
    }
    check_trellis_type(tw.s16,  GGML_TYPE_F16);
    check_trellis_type(tw.pre,  GGML_TYPE_F32);
    check_trellis_type(tw.post, GGML_TYPE_F32);
    check_trellis_type(tw.pin,  GGML_TYPE_I32);
    check_trellis_type(tw.pout, GGML_TYPE_I32);
    const std::string name = tn.str();
    const std::string key = "trellis.desc." + name.substr(0, name.size() - 7);
    ml.get_arr(key, tw.desc, true);
    if (!ggml_trellis_desc_supported(K, N, tw.desc.data(), (int) tw.desc.size())) {
        throw std::runtime_error(format("trellis: %s is not a valid side description", key.c_str()));
    }
    trellis.weights[w] = std::move(tw);
}

// a coded matrix in frequency bands, if the file has `key`: the bands <tensor>.bandNN.weight in order and the row
// gather <tensor>.vocab_gather; what names the matrix in messages
bool llama_model_base::create_trellis_banded(const char * key, llm_tensor tensor, const char * what, int64_t n_embd,
        int64_t n_vocab, std::vector<ggml_tensor *> & bands, ggml_tensor *& gather) {
    uint32_t n_bands = 0;
    if (!ml->get_key(key, n_bands, false) || n_bands == 0) {
        return false;
    }
    int64_t rows = 0;
    for (uint32_t b = 0; b < n_bands; ++b) {
        const std::string suffix = format("band%02u.weight", b);
        const LLM_TN_IMPL btn = tn(tensor, suffix.c_str());
        const ggml_tensor * meta = ml->get_tensor_meta(btn.str().c_str());
        if (meta == nullptr) {
            throw std::runtime_error(format("trellis: %s band %s missing", what, btn.str().c_str()));
        }
        bands.push_back(create_tensor(btn, {n_embd, meta->ne[1]}, 0));
        rows += meta->ne[1];
    }
    if (rows != n_vocab) {
        throw std::runtime_error(format("trellis: the %s bands hold %lld rows, the vocabulary %lld", what, (long long) rows, (long long) n_vocab));
    }
    gather = create_tensor(tn(tensor, "vocab_gather"), {n_vocab}, 0);
    check_trellis_type(gather, GGML_TYPE_I32);
    LLAMA_LOG_INFO("%s: trellis %s in %u coded bands\n", __func__, what, n_bands);
    return true;
}

bool llama_model_base::create_trellis_bands(int64_t n_embd, int64_t n_vocab) {
    return create_trellis_banded("trellis.lm_head_bands", LLM_TENSOR_OUTPUT, "lm_head", n_embd, n_vocab,
            trellis.bands, trellis.vocab_gather);
}

bool llama_model_base::create_trellis_embed_bands(int64_t n_embd, int64_t n_vocab) {
    if (!create_trellis_banded("trellis.embed_bands", LLM_TENSOR_TOKEN_EMBD, "embedding", n_embd, n_vocab,
            trellis.embed_bands, trellis.embed_gather)) {
        return false;
    }
    // build_inp_embd reads the bands only with the coded row lookup
    for (const ggml_tensor * w : trellis.embed_bands) {
        if (trellis_weight(w) == nullptr) {
            throw std::runtime_error(format("trellis: embedding band %s is not coded", ggml_get_name(w)));
        }
    }
    return true;
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : n_layer_physical() + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

bool llama_model::no_alloc() const {
    return params.no_alloc;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (no_alloc()) {
            GGML_ASSERT(bufs.size() == 1);
            llama_memory_bufs::add_breakdown(ret, ctx.get(), bufs[0].get(), /*no_alloc =*/ true);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                llama_memory_bufs::add_breakdown(ret, ctx.get(), buf.get(), /*no_alloc =*/ false);
            }
        }
    }
    return ret;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, no_alloc());

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        LLAMA_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: non_causal_type       = %d\n",     __func__, hparams.non_causal_type);
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_expert_layer(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert_used         = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_expert_used(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        if (arch == LLM_ARCH_GRANITE &&
            std::any_of(hparams.deepstack_mapping_arr.begin(),
                        hparams.deepstack_mapping_arr.end(),
                        [](const auto & entry) { return entry >= 0; })) {
            LLAMA_LOG_INFO("%s: deepstack_mapping_arr = %s\n", __func__,
                           print_f([&](uint32_t il) { return hparams.deepstack_mapping_arr[il]; },
                           hparams.n_layer_all).c_str());
        }
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            LLAMA_LOG_INFO("%s: rope section order    = %s\n", __func__, llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                arch == LLM_ARCH_QWEN35 ||
                arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_CLOVER_MOE ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR ||
                arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA ||
                arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_MISTRAL4 ||
                arch == LLM_ARCH_MISTRAL_LARGE4 || arch == LLM_ARCH_HY_V4 ||
                arch == LLM_ARCH_HY_V4_FLASH) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MELLUM ||
                arch == LLM_ARCH_COHERE2MOE ||
                arch == LLM_ARCH_QWEN3MOE ||
                arch == LLM_ARCH_OPENAI_MOE ||
                arch == LLM_ARCH_QWEN3VLMOE ||
                arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_GRANITE_SWITCH ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_BAILINGMOE3) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: n_layer_nextn         = %d\n",     __func__, hparams.n_layer_nextn);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    vocab.print_info();
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(layer_physical(il)).dev;
}

// Lamplight 0171: the weights of layer il (names "blk.<il>.")
static std::vector<ggml_tensor *> llama_model_layer_tensors(const llama_model & model, int il) {
    const std::string pre = "blk." + std::to_string(il) + ".";
    std::vector<ggml_tensor *> out;
    for (const auto & [name, t] : model.tensors_by_name) {
        if (name.compare(0, pre.size(), pre) == 0) {
            out.push_back(t);
        }
    }
    return out;
}

size_t llama_model::layer_host_bytes(int il) const {
    size_t n = 0;
    for (ggml_tensor * t : llama_model_layer_tensors(*this, il)) {
        if (t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer)) {
            n += ggml_nbytes(t);
        }
    }
    return n;
}

ggml_backend_dev_t llama_model::layer_moved_to(int il) const {
    const auto it = pimpl->live_dev_home.find(il);
    return it == pimpl->live_dev_home.end() ? nullptr : pimpl->dev_layer.at(il).dev;
}

int64_t llama_model::layer_place(int il, ggml_backend_dev_t dev, std::string & err) {
    if (il < 0 || il >= (int) pimpl->dev_layer.size()) {
        err = "layer " + std::to_string(il) + " is not in this brain";
        return -1;
    }
    if (dev == nullptr) {
        // home: every moved weight points at the bytes it was loaded into again, and the card copy is freed
        const auto it = pimpl->live_moved.find(il);
        if (it == pimpl->live_moved.end()) {
            return 0;
        }
        int64_t n = 0;
        for (const auto & h : it->second) {
            h.t->buffer = h.buf;
            h.t->data   = h.data;
            h.t->extra  = h.extra;
            n += (int64_t) ggml_nbytes(h.t);
        }
        pimpl->live_moved.erase(it);
        pimpl->live_bufs.erase(il);
        pimpl->dev_layer[il] = pimpl->live_dev_home.at(il);
        pimpl->live_dev_home.erase(il);
        return n;
    }
    if (pimpl->live_moved.count(il)) {
        if (pimpl->dev_layer[il].dev == dev) {
            return 0;
        }
        err = "layer " + std::to_string(il) + " is on another card already: send it home first";
        return -1;
    }
    const auto it_list = pimpl->gpu_buft_list.find(dev);
    if (it_list == pimpl->gpu_buft_list.end()) {
        err = std::string("this brain does not use ") + ggml_backend_dev_name(dev);
        return -1;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    // only weights in plain host memory move: repacked processor weights (is_host false) have their own layout
    std::vector<ggml_tensor *> todo;
    for (ggml_tensor * t : llama_model_layer_tensors(*this, il)) {
        if (t->buffer == nullptr || t->data == nullptr || t->view_src != nullptr) {
            continue;
        }
        if (ggml_backend_buffer_is_host(t->buffer)) {
            todo.push_back(t);
        } else if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == nullptr ||
                   ggml_backend_dev_type(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer))) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            err = "layer " + std::to_string(il) + " has repacked processor weights (" + ggml_backend_buffer_name(t->buffer) +
                  "), which can't be moved: start the brain with --no-repack";
            return -1;
        }
    }
    if (todo.empty()) {
        return 0;
    }
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t size = 0;
    for (ggml_tensor * t : todo) {
        size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
    if (buf == nullptr) {
        err = "not enough room on " + std::string(ggml_backend_dev_name(dev)) + " for layer " + std::to_string(il) +
              format(" (%.0f MiB)", size / 1048576.0);
        return -1;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<impl::live_home> homes;
    char * base = (char *) ggml_backend_buffer_get_base(buf);
    size_t offs = 0;
    for (ggml_tensor * t : todo) {
        homes.push_back({ t, t->buffer, t->data, t->extra });
        void * src = t->data;
        t->buffer = nullptr;
        t->data   = nullptr;
        t->extra  = nullptr;
        if (ggml_backend_tensor_alloc(buf, t, base + offs) != GGML_STATUS_SUCCESS) {
            for (const auto & h : homes) { // put back what was done so far
                h.t->buffer = h.buf;
                h.t->data   = h.data;
                h.t->extra  = h.extra;
            }
            ggml_backend_buffer_free(buf);
            err = "could not lay out layer " + std::to_string(il) + " on " + ggml_backend_dev_name(dev);
            return -1;
        }
        ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t));
        offs += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    pimpl->live_moved[il]    = std::move(homes);
    pimpl->live_bufs[il]     = ggml_backend_buffer_ptr(buf);
    pimpl->live_dev_home[il] = pimpl->dev_layer[il];
    pimpl->dev_layer[il]     = { dev, &it_list->second }; // the layer's KV and small steps follow it in the next context
    return (int64_t) size;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(layer_physical(il)).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

llama_rope_params llama_model::get_rope_params(const llama_cparams & cparams, int il) const {
    llama_rope_params res;

    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.n_offs      = hparams.n_lora_kv > 0 ? hparams.n_embd_head_k(il) - hparams.n_rot(il) : 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = get_rope_freq_base (cparams, il);
    res.freq_scale  = get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = get_rope_factors(cparams, il);

    return res;
}

llama_rope_params llama_model::get_rope_params_indexer(const llama_cparams & cparams, int il) const {
    llama_rope_params res = get_rope_params(cparams, il);

    res.n_offs     = 0;
    res.type       = LLAMA_ROPE_TYPE_NEOX;
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;
    res.factors    = nullptr;

    return res;
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    llama_memory_i * res;

    // the non-causal LFM2 and LFM3 decision graphs read the whole prompt in one batch, nothing is kept
    if (arch == LLM_ARCH_LFM2 && !hparams.causal_attn && hparams.n_layer_decision > 0) {
        return nullptr;
    }
    if (arch == LLM_ARCH_LFM3 && !hparams.causal_attn) {
        return nullptr;
    }

    switch (arch) {
        // Models that need specific instantiation should be handled in the
        // switch statement
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_CLEF:
            {
                res = nullptr;
            } break;
        case LLM_ARCH_MINIMAX_M3:
            {
                // only sparse (MSA) layers carry an indexer key cache
                llama_kv_cache::layer_filter_cb filter_idx =
                    [&](int32_t il) { return (uint32_t) il < hparams.n_layer() && hparams.is_indexer_full(il); };

                res = new llama_kv_cache_msa(
                        *this,
                        params.no_alloc,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        filter_idx,
                        nullptr);
            } break;
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DEEPSEEK32:
            {
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    // The NextN/MTP draft head runs dense MLA (no DSA indexer), so the
                    // MTP context uses a plain attention KV cache holding only the
                    // nextn layer(s) - same pattern as the hybrid Qwen3.5 MTP context.
                    llama_kv_cache::layer_filter_cb filter =
                        [&](uint32_t il) { return il >= hparams.n_layer(); };

                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter,
                            nullptr,
                            nullptr);
                } else {
                    // Main context: DSA cache for the trunk layers only - the nextn
                    // layer(s) are never attended by the trunk graph.
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && (arch != LLM_ARCH_GLM_DSA || hparams.is_indexer_full(il)); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_MISTRAL_LARGE4:
            {
                // only "full" layers own an indexer, so the shared layers need no indexer cache
                llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return hparams.is_indexer_full(il); };

                // layers without own KV read the MLA cache of their source layer
                llama_kv_cache::layer_reuse_cb reuse = [&](int32_t il) -> int32_t {
                    return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
                };

                res = new llama_kv_cache_dsa(
                        *this,
                        params.no_alloc,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        filter_lid,
                        reuse);
            } break;
        case LLM_ARCH_GLM5_NEXT:
            {
                // KDA layers are recurrent, the DSA layers use a K-only MLA cache plus an indexer cache.
                // tThe Nextn block is never attended by the trunk graph
                llama_memory_hybrid_idx::layer_filter_cb filter_attn = [&](uint32_t il) {
                    return il < hparams.n_layer() && !hparams.is_recr(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_idx = [&](uint32_t il) {
                    return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_recr = [&](uint32_t il) {
                    return il < hparams.n_layer() && hparams.is_recr(il);
                };

                // the draft head is a single DSA layer
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                    if (hparams.n_layer_nextn == 0) {
                        throw std::runtime_error("GLM5-Next MTP requires the NextN block, convert without --no-mtp");
                    }
                    filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    filter_idx  = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    filter_recr = [&](uint32_t)    { return false; };
                }

                res = new llama_memory_hybrid_idx(
                    /* model             */ *this,
                    /* no_alloc          */ params.no_alloc,
                    /* attn_type_k       */ params.type_k,
                    /* attn_type_v       */ params.type_v,
                    /* attn_v_trans      */ !cparams.flash_attn,
                    /* attn_kv_size      */ cparams.n_ctx_seq,
                    /* attn_n_swa        */ hparams.n_swa,
                    /* attn_swa_type     */ hparams.swa_type,
                    /* recurrent_type_r  */ GGML_TYPE_F32,
                    /* recurrent_type_s  */ GGML_TYPE_F32,
                    /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                    /* n_seq_max         */ cparams.n_seq_max,
                    /* n_rs_seq          */ cparams.n_rs_seq,
                    /* rs_replay         */ cparams.rs_replay,
                    /* offload           */ cparams.offload_kqv,
                    /* unified           */ cparams.kv_unified,
                    /* filter_attn       */ std::move(filter_attn),
                    /* filter_recr       */ std::move(filter_recr),
                    /* filter_idx        */ std::move(filter_idx));
            } break;
        case LLM_ARCH_HY_V4:
            {
                if (hparams.indexer_top_k == 0) {
                    // full-attention checkpoint: no indexer, so no indexer key cache
                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr);
                } else {
                    // only "full" layers own an indexer, so the shared layers need no indexer cache
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_HY_V4_FLASH:
            {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    // MTP draft context: plain attention KV cache holding only the nextn layer
                    llama_kv_cache::layer_filter_cb filter =
                        [&](uint32_t il) { return il >= hparams.n_layer(); };

                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter,
                            nullptr,
                            nullptr);
                } else {
                    // main context: DSA cache for the trunk full-attention layers plus a window-sized SWA cache
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_DEEPSEEK4:
            {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                    const llama_memory_i::layer_filter_cb filter_mtp = [&](int32_t il) {
                        return il >= (int32_t) hparams.n_layer();
                    };

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            nullptr,
                            filter_mtp,
                            nullptr,
                            nullptr);
                } else {
                    res = new llama_kv_cache_dsv4(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            cparams.n_rs_seq,
                            nullptr,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DFLASH:
            {
                // DSV4 and ML4 DSpark stages store a single MLA-style K per position (window = the draft ring)
                if (hparams.dsv4_hc_mult > 0 || hparams.n_lora_kv > 0) {
                    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr);
                    break;
                }
            }
            [[fallthrough]];
        // Models that need standard caching should rely on recurrent/hybrid
        // checks
        default:
            {
                // Dense MTP heads use a plain attention KV cache instead of the hybrid wrapper.
                const bool mtp_on_hybrid_qwen =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE ||
                     arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_RAON1_NANO);

                const bool mtp_on_hybrid_nemotron =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && arch == LLM_ARCH_NEMOTRON_H_MOE;

                if (llm_arch_is_recurrent(arch)) {
                    res = new llama_memory_recurrent(
                            *this,
                            params.no_alloc,
                            GGML_TYPE_F32,
                            GGML_TYPE_F32,
                            cparams.offload_kqv,
                            std::max((uint32_t) 1, cparams.n_seq_max),
                            cparams.n_seq_max,
                            cparams.n_rs_seq,
                            false,
                            nullptr);
                } else if (llm_arch_is_hybrid(arch) && !mtp_on_hybrid_qwen && !mtp_on_hybrid_nemotron) {
                    // The main difference between hybrid architectures is the
                    // layer filters, so pick the right one here
                    llama_memory_hybrid::layer_filter_cb filter_attn = nullptr;
                    llama_memory_hybrid::layer_filter_cb filter_recr = nullptr;
                    // only the sparse-attention architectures use llama_memory_hybrid_idx
                    // a null filter_idx means the GGUF has no indexer tensors
                    llama_memory_hybrid::layer_filter_cb filter_idx  = nullptr;
                    const bool needs_mem_idx = (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_KIMI_K31 || arch == LLM_ARCH_NEMOCHONK);
                    if (arch == LLM_ARCH_KIMI_K31) {
                        // DSA layers keep a K-only MLA cache plus a per-token indexer key cache,
                        // the KDA layers stay recurrent
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il);
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il);
                        };
                        filter_idx = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il);
                        };
                    } else if (arch == LLM_ARCH_FALCON_H1 || arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
                        filter_attn = [&](uint32_t) { return true; };
                        filter_recr = [&](uint32_t) { return true; };
                    } else if (arch == LLM_ARCH_QUARK) {
                        // the local layers keep a SWA KV cache and a conv state, the global layers a full KV cache
                        filter_attn = [&](uint32_t)    { return true; };
                        filter_recr = [&](uint32_t il) { return hparams.is_recr(il); };
                    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE || arch == LLM_ARCH_DORY2) {
                        filter_attn = [&](uint32_t il) {
                            if (arch == LLM_ARCH_DORY2 && static_cast<const llama_model_dory2 &>(*this).cache_layer[il] != (int) il) {
                                return false;
                            }
                            return !hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                        filter_recr = [&](uint32_t il) {
                            return hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                    } else if (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_MINIMAX_01 ||
                               arch == LLM_ARCH_RAON1_NANO || arch == LLM_ARCH_NEMOCHONK) {
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il);
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il);
                        };

                        if (needs_mem_idx && hparams.indexer_head_size > 0) {
                            filter_idx = filter_attn;
                        }

                        // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
                        if (needs_mem_idx && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            filter_recr = [&](uint32_t)    { return false; };
                            if (filter_idx) {
                                filter_idx = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            }
                        }
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        // Use hybrid-iswa for hybrid models with SWA
                        res = new llama_memory_hybrid_iswa(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_swa_full     */ params.swa_full,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_ubatch     */ cparams.n_ubatch,
                            /* recurrent_type_r  */ GGML_TYPE_F32,
                            /* recurrent_type_s  */ GGML_TYPE_F32,
                            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr));
                    } else if (needs_mem_idx) {
                        // sparse attention over a per-token indexer cache, in its own memory type
                        res = new llama_memory_hybrid_idx(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ GGML_TYPE_F32,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* rs_replay         */ cparams.rs_replay,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* filter_idx        */ std::move(filter_idx));
                    } else {
                        res = new llama_memory_hybrid(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ GGML_TYPE_F32,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* rs_replay         */ cparams.rs_replay,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr));
                    }
                } else {
                    llama_kv_cache::layer_filter_cb filter = nullptr;
                    llama_memory_i::layer_reuse_cb reuse = nullptr;
                    llama_kv_cache::layer_share_cb share = nullptr;

                    if (arch == LLM_ARCH_DORY) {
                        filter = [&](uint32_t il) {
                            const auto & dory = static_cast<const llama_model_dory &>(*this);
                            return hparams.n_head_kv(il) > 0 && dory.cache_layer[il] == (int) il;
                        };
                    }

                    if (arch == LLM_ARCH_GEMMA3N || arch == LLM_ARCH_GEMMA4) {
                        reuse = [&](int32_t il) -> int32_t {
                            return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
                        };
                    }

                    if (mtp_on_hybrid_qwen || mtp_on_hybrid_nemotron) {
                        filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    }

                    // don't filter when n_layer_nextn is repurposed for a router layer the trunk attends
                    // or when a model is entirely n_layer_nextn layers and has no trunk
                    if (hparams.n_layer_nextn > 0 && hparams.n_layer() > 0 && hparams.router_layer < 0) {
                        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                        } else {
                            filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
                        }
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        GGML_ASSERT(hparams.is_swa_any());

                        if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                            llama_memory_t mem_other = llama_get_memory(cparams.ctx_other);

                            share = [&](int32_t il) {
                                const llama_model * model_other = llama_get_model(cparams.ctx_other);

                                if (hparams.is_swa(il)) {
                                    return llama_model_n_layer(model_other) - 2;
                                }

                                return llama_model_n_layer(model_other) - 1;
                            };

                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.no_alloc,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    mem_other,
                                    filter,
                                    reuse,
                                    share);
                        } else {
                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.no_alloc,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    nullptr,
                                    filter,
                                    reuse,
                                    share);
                        }
                    } else {
                        GGML_ASSERT(!hparams.is_swa_any());

                        // Lamplight 0266 drafter-rings: the drafter's memory a sliding ring (sized as the iswa SWA cache)
                        uint32_t        kv_size  = cparams.n_ctx_seq;
                        uint32_t        n_swa    = hparams.n_swa;
                        llama_swa_type  swa_type = hparams.swa_type;
                        if (cparams.draft_window > 0 && cparams.draft_window < cparams.n_ctx_seq) {
                            n_swa    = cparams.draft_window;
                            swa_type = LLAMA_SWA_TYPE_STANDARD;
                            kv_size  = GGML_PAD(std::min(cparams.n_ctx_seq,
                                        n_swa*(cparams.kv_unified ? cparams.n_seq_max : 1) + cparams.n_ubatch), 256);
                            LLAMA_LOG_INFO("%s: drafter memory: a ring of %u cells, reads the last %u positions (LLAMA_DRAFT_WINDOW)\n",
                                    __func__, kv_size, n_swa);
                        }

                        res = new llama_kv_cache(
                                *this,
                                params.no_alloc,
                                hparams,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                cparams.kv_unified,
                                kv_size,
                                cparams.n_seq_max,
                                n_swa,
                                swa_type,
                                nullptr,
                                filter,
                                nullptr,
                                nullptr);
                    }
                }
            }
    }

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    // add on pooling layer
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    // add the LM head (if the context outputs logits)
    llm->build_logits();

    // add backend sampling layers (if any)
    llm->build_sampling();

    // if the gguf model was converted with --sentence-transformers-dense-modules
    // there will be two additional dense projection layers
    // dense linear projections are applied after pooling
    // TODO: move reranking logic here and generalize
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    const int n_nodes_before = ggml_graph_n_nodes(llm->res->get_gf());

    llm->build_layer_inp_dev();

    // Lamplight 0568 dflash-rows-early (LLAMA_DFLASH_ROWS_EARLY=1): the rows kept for a DFlash guesser are copied right after
    // the layer that makes them. At the end of the graph every tapped layer's rows live until there, and the brain's working
    // memory grows past what was reserved and planned (331 MiB for Muse Glimmer 1.5 30B at step 2048)
    if (params.cparams.embeddings_layer_inp_dev && llama_dflash_rows_early()) {
        llm->res->rows_early(n_nodes_before, [this](int il) {
            return il < (int) hparams.n_layer() && dev_layer(il) == dev_output();
        });
    }

    llm->build_h_nextn_dev();

    llm->res->set_outputs(params);

    llm->res->place_trace_nodes(); // Lamplight 0551
    if (params.cparams.input_sums != nullptr) {
        llm->res->place_input_sums(*params.cparams.input_sums); // Lamplight 0625
    }

    return llm->res->get_gf();
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ LLAMA_LOAD_MODE_AUTO,
        /*.lazy_mode                   =*/ LLAMA_LAZY_MODE_AUTO,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.load_mtp                    =*/ false,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_physical(const llama_model * model) {
    return model->n_layer_physical() - model->hparams.n_layer_nextn;
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

int32_t llama_model_n_expert_used(const llama_model * model) {
    return model->hparams.n_expert_used_max();
}

// Lamplight 0171
int64_t llama_model_layer_place(llama_model * model, int32_t il, ggml_backend_dev_t dev, char * err, size_t err_len) {
    std::string e;
    const int64_t n = model->layer_place(il, dev, e);
    if (n < 0 && err != nullptr && err_len > 0) {
        snprintf(err, err_len, "%s", e.c_str());
    }
    return n;
}

ggml_backend_dev_t llama_model_layer_moved_to(const llama_model * model, int32_t il) {
    return il < 0 || (uint32_t) il >= model->hparams.n_layer_all ? nullptr : model->layer_moved_to(il);
}

size_t llama_model_layer_host_bytes(const llama_model * model, int32_t il) {
    return il < 0 || (uint32_t) il >= model->hparams.n_layer_all ? 0 : model->layer_host_bytes(il);
}

int32_t llama_model_n_expert_used_layer(const llama_model * model, int32_t il) {
    if (il < 0 || (uint32_t) il >= model->hparams.n_layer_all) {
        return -1;
    }
    return model->hparams.n_expert_used(il);
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

int32_t llama_model_n_embd_inp_enc(const llama_model * model) {
    return model->hparams.n_embd_inp_enc();
}

int32_t llama_model_n_embd_layer_inp(const llama_model * model) {
    return model->hparams.n_embd_layer_inp();
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_swa_window_all(const llama_model * model) {
    const auto & hparams = model->hparams;
    if (hparams.swa_type != LLAMA_SWA_TYPE_STANDARD || llama_model_n_swa(model) <= 0) {
        return 0;
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_swa(il)) {
            return 0;
        }
    }
    return hparams.n_swa;
}

int32_t llama_model_n_swa(const llama_model * model) {
    // dsv4 kv-cache has SWA but it cannot be used as a rollback because of
    // other compression ratios, so we return 0 here
    if (model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
        return 0;
    }
    return model->hparams.n_swa;
}


uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

const char * llama_model_decision_label(const struct llama_model * model, uint32_t i) {
    if (i < model->decision_labels.size()) {
        return model->decision_labels[i].c_str();
    }

    return nullptr;
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_DORY2:
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1:
        case LLM_ARCH_RAON1_NANO:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_MUSE_GLIMMER:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_SWITCH:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLY:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_POCKETTTS:
        case LLM_ARCH_LIMITE:
        case LLM_ARCH_ERGO:
            return LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_BAILINGMOE3:
            // VL files carry mrope sections; text-only files keep NORM rope
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        // HY_V4 rotates consecutive pairs, matching the reference implementation
        case LLM_ARCH_HY_V4:
            return LLAMA_ROPE_TYPE_NORM;
        // HY_V4_FLASH keeps the interleaved rope rows and reorders them in the graph for M-RoPE (see src/models/hy-v4-flash.cpp)
        case LLM_ARCH_HY_V4_FLASH:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_IMROPE : LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_DORY:
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_AION:
        case LLM_ARCH_VLLM_DECISION2:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_RICURSIVE:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LFM3:
        case LLM_ARCH_QUARK:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_SPARK2_5:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_HRM_TEXT:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_DOMYN_EDGE:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            // DSV4 and ML4 DSpark drafters use normal RoPE; legacy DFlash backbones are NeoX
            return model->hparams.dsv4_hc_mult > 0 || model->hparams.n_lora_kv > 0 ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_SENSENOVA_U1:
        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_QWEN3TTS:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:    return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        case LLM_ARCH_DFLY:      return false; // Lamplight 0492: runs only through llama_dfly_draft
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

// Lamplight 0201: see llama.h
void llama_host_ram_mib(double * resident_mib, double * avail_mib, double * commit_mib) {
    const llama_host_mem m = llama_host_mem_now();
    if (resident_mib) { *resident_mib = m.known ? m.ws_mib : -1.0; }
    if (avail_mib)    { *avail_mib    = m.avail_mib > 0 ? m.avail_mib : -1.0; }
    if (commit_mib)   { *commit_mib   = m.known ? m.commit_mib : -1.0; }
}

llama_ram_trim llama_model_trim_ram(const llama_model * model, bool experts_only) {
    llama_ram_trim r{};
    const llama_host_mem before = llama_host_mem_now();
    r.resident_mib_before = r.resident_mib_after = before.ws_mib;
    r.avail_mib_before    = r.avail_mib_after    = before.avail_mib;
    r.commit_mib = before.commit_mib;
    auto why = [&](const char * w) { snprintf(r.why, sizeof(r.why), "%s", w); };
    if (model == nullptr) {
        why("no brain");
        return r;
    }
#ifdef _WIN32
    // on Windows dropping pages from the working set also unlocks locked ones: never with --mlock or the warm tier
    if (!model->pimpl->mlock_mmaps.empty() || llama_expert_tiers_warm_pinned()) {
        why("pages are pinned (--mlock or warm experts): nothing dropped");
        return r;
    }
#endif
    if (model->pimpl->mappings.empty()) {
        why("the brain is not mapped (--load-mode none or dio): its RAM weights are its own memory");
        return r;
    }
    size_t asked = 0;
    bool   ok    = true;
    for (const auto & [name, t] : model->tensors_by_name) {
        if (t == nullptr || t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
            continue;
        }
        if (experts_only && name.find("_exps") == std::string::npos) {
            continue;
        }
        const uint8_t * p = (const uint8_t *) t->data;
        const size_t    n = ggml_nbytes(t);
        for (const auto & m : model->pimpl->mappings) {
            const uint8_t * a = (const uint8_t *) m->addr();
            if (a != nullptr && p >= a && p + n <= a + m->size()) {
                ok = llama_trim_pages(const_cast<uint8_t *>(p), n) && ok;
                asked += n;
                break;
            }
        }
    }
    if (asked == 0) {
        why(experts_only ? "no expert tables are read from the mapping (all on the card, or not an MoE brain)" : "no weights are read from the mapping");
    }
    const llama_host_mem after = llama_host_mem_now();
    r.ok = ok;
    r.asked_mib = (int64_t) (asked >> 20);
    r.resident_mib_after = after.ws_mib;
    r.avail_mib_after    = after.avail_mib;
    r.commit_mib         = after.commit_mib;
    LLAMA_LOG_INFO("%s: dropped %lld MiB of mapped %s from the working set: resident %.0f -> %.0f MiB, free RAM %.0f -> %.0f MiB%s\n",
        __func__, (long long) r.asked_mib, experts_only ? "expert tables" : "weights", r.resident_mib_before, r.resident_mib_after,
        r.avail_mib_before, r.avail_mib_after, ok ? "" : " (the system refused part of it)");
    return r;
}

// Lamplight 0423: see llama-model.h
llama_model::pin_state_t llama_model::pin_state() const {
    std::lock_guard<std::mutex> lock(pimpl->pin_mtx);
    pin_state_t st;
    st.on = !pimpl->pins.empty();
    st.n  = (int32_t) pimpl->pins.size();
    for (const auto & p : pimpl->pins) {
        const size_t n = ggml_nbytes(p.t);
        if (p.own != nullptr) {
            st.home += n;
            if (p.offs != SIZE_MAX) {
                st.movable += n;
            }
        } else {
            st.mapped += n;
            st.n_mapped++;
        }
    }
    st.copying = !pimpl->pin_job.pieces.empty();
    return st;
}

// the tensors that view a moved table follow it
void llama_model::pin_views_follow(impl & m, ggml_tensor * t) {
    for (auto & [ctx, bufs] : m.ctxs_bufs) {
        for (ggml_tensor * v = ggml_get_first_tensor(ctx.get()); v != nullptr; v = ggml_get_next_tensor(ctx.get(), v)) {
            if (v->view_src == t) {
                v->data   = (char *) t->data + v->view_offs;
                v->buffer = t->buffer;
            }
        }
    }
}

// a buffer of the brain's goes: its owner lets go of it
void llama_model::pin_free_own(impl & m, ggml_backend_buffer_t b) {
    for (auto & [ctx, bufs] : m.ctxs_bufs) {
        for (auto it = bufs.begin(); it != bufs.end(); ++it) {
            if (it->get() == b) {
                bufs.erase(it);
                return;
            }
        }
    }
    ggml_backend_buffer_free(b); // not found: ours alone
}

// Lamplight 0423/0622: one table onto the brain's file map; its own buffer goes. Returns the bytes moved; *stop: the
// map or the CPU device failed, so no other table can move either. The caller holds pin_mtx
size_t llama_model::pin_move_to_map(impl & m, size_t k, std::string & why, bool * stop) {
    auto & p = k == SIZE_MAX ? m.embd : m.pins[k];
    if (p.own == nullptr || p.offs == SIZE_MAX || p.idx >= m.pin_paths.size()) {
        why = "the table can't move (no own buffer or no place in the file)";
        return 0;
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        why = "no CPU device to read the map";
        if (stop) { *stop = true; }
        return 0;
    }
    if (m.pin_maps.size() < m.pin_paths.size()) {
        m.pin_maps.resize(m.pin_paths.size(), nullptr);
        m.pin_files.resize(m.pin_paths.size());
    }
    if (m.pin_maps[p.idx] == nullptr) {
        try {
            m.pin_files[p.idx] = std::make_unique<llama_file>(m.pin_paths[p.idx].c_str(), "rb");
            auto map = std::make_unique<llama_mmap>(m.pin_files[p.idx].get(), /*prefetch*/ 0, /*numa*/ false);
            m.pin_maps[p.idx] = map.get();
            m.mappings.emplace_back(std::move(map)); // 0387's trim drops its pages too
        } catch (const std::exception & e) {
            why = std::string("the brain's file could not be mapped: ") + e.what();
            if (stop) { *stop = true; }
            return 0;
        }
    }
    const size_t n = ggml_nbytes(p.t);
    uint8_t * at = (uint8_t *) m.pin_maps[p.idx]->addr() + p.offs;
    if (p.offs + n > m.pin_maps[p.idx]->size() || ((uintptr_t) at % 32) != 0) {
        p.offs = SIZE_MAX;
        why = "a table lies past the file's end or off its alignment on the map: it stays";
        return 0;
    }
    // the same bytes as the file (nothing changed them at load): the first and last pages
    const size_t probe = std::min<size_t>(n, 4096);
    if (memcmp(p.t->data, at, probe) != 0 || memcmp((const uint8_t *) p.t->data + n - probe, at + n - probe, probe) != 0) {
        p.offs = SIZE_MAX;
        why = "a table in RAM differs from the file (changed at load): it stays";
        return 0;
    }
    ggml_backend_buffer_t mb = ggml_backend_dev_buffer_from_host_ptr(cpu, at, n, n);
    if (mb == nullptr) {
        why = "the CPU device can't wrap the map";
        if (stop) { *stop = true; }
        return 0;
    }
    ggml_backend_buffer_set_usage(mb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t old = p.own;
    p.t->data   = at;
    p.t->buffer = mb;
    p.map_buf.reset(mb);
    p.own = nullptr;
    pin_views_follow(m, p.t);
    pin_free_own(m, old);
    return n;
}

size_t llama_model::pin_to_map(size_t bytes, std::string & why) {
    std::lock_guard<std::mutex> lock(pimpl->pin_mtx);
    auto & m = *pimpl;
    if (m.pins.empty()) {
        why = "the brain was not loaded in pieces (LLAMA_PINNED_PIECES=1 with --load-mode none)";
        return 0;
    }
    // a table being copied back stays where it is: the copy is dropped
    m.pin_job.drop();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        why = "no CPU device to read the map";
        return 0;
    }
    size_t moved = 0;
    for (size_t k = m.pins.size(); k-- > 0 && moved < bytes; ) { // the last layers first
        auto & p = m.pins[k];
        if (p.own == nullptr || p.offs == SIZE_MAX || p.idx >= m.pin_paths.size()) {
            continue;
        }
        bool stop = false;
        moved += pin_move_to_map(m, k, why, &stop);
        if (stop) {
            break;
        }
    }
    if (moved == 0 && why.empty()) {
        why = "every table that can move is on the map already";
    }
    return moved;
}

bool llama_model::pin_swap_ready() const {
    return pimpl->pin_job.done.load();
}

size_t llama_model::pin_take_back(size_t bytes, bool may_swap, std::string & why) {
    std::lock_guard<std::mutex> lock(pimpl->pin_mtx);
    auto & m = *pimpl;
    size_t back = 0;
    // the copied tables go in place (the caller synchronized)
    if (may_swap && !m.pin_job.pieces.empty() && m.pin_job.done.load()) {
        m.pin_job.join();
        for (size_t j = 0; j < m.pin_job.pieces.size(); ++j) {
            auto & p = m.pins[m.pin_job.pieces[j]];
            ggml_backend_buffer_t b = m.pin_job.bufs[j];
            if (b != nullptr && p.own == nullptr) {
                ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                p.t->data   = ggml_backend_buffer_get_base(b);
                p.t->buffer = b;
                p.own = b;
                m.ctxs_bufs.front().second.emplace_back(b); // the brain owns it again
                pin_views_follow(m, p.t);
                p.map_buf.reset();
                back += ggml_nbytes(p.t);
            } else if (b != nullptr) {
                ggml_backend_buffer_free(b);
            }
        }
        m.pin_job.bufs.clear();
        m.pin_job.pieces.clear();
        m.pin_job.done = false;
    }
    if (back >= bytes || !m.pin_job.pieces.empty()) {
        return back;
    }
    // the tables on the map, the first layers first, up to what is asked (at least one), are copied back in a worker,
    // each into a buffer of its own
    struct copy_t { const void * src; size_t n; std::string path; size_t offs; };
    std::vector<copy_t> work;
    size_t want = 0;
    for (size_t k = 0; k < m.pins.size(); ++k) {
        const auto & p = m.pins[k];
        if (p.own != nullptr) {
            continue;
        }
        if (want > 0 && want + ggml_nbytes(p.t) > bytes - back) {
            break;
        }
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(p.buft, ggml_backend_buft_get_alloc_size(p.buft, p.t));
        if (b == nullptr) {
            why = "no room for a table's own buffer";
            break;
        }
        m.pin_job.pieces.push_back((int32_t) k);
        m.pin_job.bufs.push_back(b);
        work.push_back({ p.t->data, ggml_nbytes(p.t), p.idx < m.pin_paths.size() ? m.pin_paths[p.idx] : std::string(), p.offs });
        want += ggml_nbytes(p.t);
    }
    if (work.empty()) {
        if (back == 0 && why.empty()) {
            why = "every table is home";
        }
        return back;
    }
    std::vector<void *> dst;
    for (auto b : m.pin_job.bufs) {
        dst.push_back(ggml_backend_buffer_get_base(b));
    }
    m.pin_job.done = false;
    LLAMA_LOG_INFO("%s: %zu expert tables (%.0f MiB) are read back from the brain's file\n", __func__, work.size(), want/1048576.0);
    // Lamplight 0498: plain file reads in 4 threads, not page faults through the map (pin3 on npc: the trimmed map's
    // pages came back from the drive 4 KiB at a time, and 6.5 GB had not come home 30 s later); the map is the fallback
    m.pin_job.th = std::thread([&m, work, dst] {
        const int64_t t0 = ggml_time_us();
        std::atomic<size_t> next{0};
        std::atomic<int> by_map{0};
        auto run = [&] {
            std::unique_ptr<llama_file> f;
            std::string fpath;
            for (size_t j; (j = next.fetch_add(1)) < work.size(); ) {
                const copy_t & w = work[j];
                bool ok = false;
                if (!w.path.empty() && w.offs != SIZE_MAX) {
                    try {
                        if (fpath != w.path) {
                            f = std::make_unique<llama_file>(w.path.c_str(), "rb");
                            fpath = w.path;
                        }
                        f->seek(w.offs, SEEK_SET);
                        f->read_raw(dst[j], w.n);
                        ok = true;
                    } catch (const std::exception &) {
                        f.reset();
                        fpath.clear();
                    }
                }
                if (!ok) {
                    memcpy(dst[j], w.src, w.n);
                    by_map++;
                }
            }
        };
        std::vector<std::thread> ths;
        for (int i = 1; i < 4; ++i) {
            ths.emplace_back(run);
        }
        run();
        for (auto & t : ths) {
            t.join();
        }
        size_t n = 0;
        for (const auto & w : work) {
            n += w.n;
        }
        LLAMA_LOG_INFO("llama_model::pin_take_back: %.0f MiB read back in %.2f s (%d tables through the map)\n", n/1048576.0, (ggml_time_us() - t0)/1e6, by_map.load());
        if (const char * e = getenv("LLAMA_PIN_TEST_READ_MS"); e && atoi(e) > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(atoi(e))); // tests only (0501): a slow read
        }
        m.pin_job.done = true;
    });
    return back;
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

void llama_model_set_attn_rot(struct llama_model * model, bool value) {
    model->attn_rot = value;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL),
    TENSOR_ALLOW_RESHAPE  (llama_model_loader::TENSOR_ALLOW_RESHAPE),
    TENSOR_READ_LAZY      (llama_model_loader::TENSOR_READ_LAZY) {}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,    "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        return;
    }

    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias",   bid), {n_embd_qkv},          skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", bid), {n_embd_, n_embd_q_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", bid), {n_embd_, n_embd_k_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", bid), {n_embd_, n_embd_v_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   bid), {n_embd_q_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   bid), {n_embd_k_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   bid), {n_embd_v_},           skip);
        return;
    }

    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
        if (!layer.wqkv_b) {
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
        }
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

llama_model_base::nextn_flags_t llama_model_base::nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe) const {
    int trunk = 0;
    int mtp   = 0;

    // a file without the first trunk layer is MTP-only, a file without the first NextN layer is trunk-only
    if (hparams.n_layer_nextn > 0) {
        if (ml.get_weight(tn(trunk_probe, "weight", 0).str().c_str()) == nullptr) {
            trunk = TENSOR_NOT_REQUIRED;
        }
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", hparams.n_layer()).str().c_str()) == nullptr) {
            mtp = TENSOR_NOT_REQUIRED;
        }
    }

    if (!ml.load_mtp) {
        mtp |= TENSOR_SKIP;
    }

    return { trunk, mtp };
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    if (ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, false)) {
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

// read rows [row0, row0 + n_rows) of a 2D tensor as F32
static void llama_tensor_rows_to_f32(const ggml_tensor * tensor, int64_t row0, int64_t n_rows, float * out) {
    const size_t   nelements = (size_t) n_rows * tensor->ne[0];
    const size_t   offset    = (size_t) row0 * tensor->nb[1];
    const size_t   nbytes    = ggml_row_size(tensor->type, tensor->ne[0]) * n_rows;

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, offset, nbytes);
        return;
    }

    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(tensor, buf.data(), offset, nbytes);

    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) buf.data(), out, nelements);
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) buf.data(), out, nelements);
    } else if (ggml_is_quantized(tensor->type) && traits->to_float != nullptr) {
        traits->to_float(buf.data(), out, nelements);
    } else {
        GGML_ABORT("unsupported tensor type for dequantization: %s", ggml_type_name(tensor->type));
    }
}

uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    const size_t nelements = ggml_nelements(tensor);
    GGML_ASSERT(nelements <= UINT32_MAX); // for the return type

    if (out == nullptr) {
        return (uint32_t) nelements;
    }

    llama_tensor_rows_to_f32(tensor, 0, tensor->ne[1], out);

    return (uint32_t) nelements;
}

uint32_t llama_model_n_tokens_delay(const struct llama_model * model) {
    return model->hparams.n_tokens_delay;
}

bool llama_model_classifier_free_guidance(const struct llama_model * model) {
    return model->hparams.classifier_free_guidance;
}

uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr || tokens == nullptr || out == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= tensor->ne[1]) {
            return 0;
        }
        llama_tensor_rows_to_f32(tensor, tokens[i], 1, out + (size_t) i * tensor->ne[0]);
    }

    return n_tokens * (uint32_t) tensor->ne[0];
}

// Lamplight 0225: the 1-bit copy of the head that drafts score every token with (FLYX's two-stage draft head,
// github.com/enwove/flyx draft_head.cu, Apache-2.0: signs with one scale of mean |w| a group). Made once, in row
// chunks (the head as float32 would be several GB), in the head's own buffer type.
// Lamplight 0478: split from make_output_sign, so a measuring load (no_alloc) can count the copy
bool llama_model::can_output_sign() const {
    const ggml_tensor * w = output;
    if (w == nullptr || w->buffer == nullptr || !output_bands.empty() || output_s != nullptr || ggml_n_dims(w) != 2) {
        return false;
    }
    const int64_t K = w->ne[0];
    const auto * tt = ggml_get_type_traits(w->type);
    if (K % ggml_blck_size(GGML_TYPE_Q1_0) != 0 || (w->type != GGML_TYPE_F32 && tt->to_float == nullptr) || !ggml_is_contiguous(w)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
    const std::string bname = ggml_backend_buft_name(buft);
    if (bname.find("REPACK") != std::string::npos || bname.find("AMX") != std::string::npos || bname.find("KLEIDI") != std::string::npos ||
        bname.find("FLYX") != std::string::npos) {
        return false; // repacked weights can't be read back (FLYX packs its own layout)
    }
    return true;
}

size_t llama_model::output_sign_size() const {
    if (output_sign) {
        return ggml_nbytes(output_sign);
    }
    return can_output_sign() ? ggml_row_size(GGML_TYPE_Q1_0, output->ne[0])*output->ne[1] : 0;
}

bool llama_model::make_output_sign() const {
    if (output_sign) {
        return true;
    }
    if (!can_output_sign() || output->data == nullptr) {
        return false;
    }
    ggml_tensor * w = output;
    const int64_t K = w->ne[0], N = w->ne[1];
    const auto * tt = ggml_get_type_traits(w->type);
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
    const std::string bname = ggml_backend_buft_name(buft);
    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return false;
    }
    std::shared_ptr<void> ctx_owned(ctx, [](void * c) { ggml_free((ggml_context *) c); });
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, K, N);
    ggml_set_name(t, "output_sign");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) {
        return false;
    }
    std::shared_ptr<void> buf_owned(buf, [](void * b) { ggml_backend_buffer_free((ggml_backend_buffer_t) b); });
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const int64_t chunk = std::max<int64_t>(1, (int64_t) (64u << 20) / (K * (int64_t) sizeof(float)));
    const size_t  rs_w  = ggml_row_size(w->type, K), rs_q = ggml_row_size(GGML_TYPE_Q1_0, K);
    std::vector<uint8_t> raw(rs_w * chunk), q(rs_q * chunk);
    std::vector<float> f((size_t) (K * chunk));
    for (int64_t r0 = 0; r0 < N; r0 += chunk) {
        const int64_t n = std::min(chunk, N - r0);
        ggml_backend_tensor_get(w, raw.data(), r0 * rs_w, n * rs_w);
        if (w->type == GGML_TYPE_F32) {
            memcpy(f.data(), raw.data(), n * rs_w);
        } else {
            tt->to_float(raw.data(), f.data(), n * K);
        }
        ggml_quantize_chunk(GGML_TYPE_Q1_0, f.data(), q.data(), 0, n, K, nullptr);
        ggml_backend_tensor_set(t, q.data(), r0 * rs_q, n * rs_q);
    }
    output_sign_owned = { ctx_owned, buf_owned };
    output_sign = t;
    LLAMA_LOG_INFO("%s: 1-bit draft head copy made, %.1f MiB in %s (LLAMA_DRAFT_HEAD=sign)\n", __func__,
                   ggml_nbytes(t) / 1048576.0, bname.c_str());
    return true;
}
