#pragma once

// Lamplight 0344 prompt-prefetch: the word table's rows (qwen4exp per_layer_token_embd, read lazily from the mapped
// file) for a whole prompt are read into memory by background threads as soon as the prompt is known, so the reading
// steps find them in RAM instead of faulting them in from the drive a step at a time. Off unless LLAMA_PROMPT_PREFETCH=1.
// It only reads pages; the words never change.

#include "llama.h"

#include <atomic>
#include <cstdint>
#include <thread>
#include <memory>
#include <vector>

struct llama_model;

struct llama_prompt_prefetch {
    std::atomic<bool> stop{false};
    std::thread       thread;

    ~llama_prompt_prefetch() {
        stop.store(true);
        if (thread.joinable()) {
            thread.join();
        }
    }
};

// start reading the rows for tokens[i0, n) (tokens[0, i0) are already in the chat memory); stops an earlier run first
void llama_prompt_prefetch_start(std::unique_ptr<llama_prompt_prefetch> & pp, const llama_model & model,
                                 const llama_token * tokens, int32_t n, int32_t i0);
// stop and wait (the context calls this before it is freed)
void llama_prompt_prefetch_stop(std::unique_ptr<llama_prompt_prefetch> & pp);

// the rows the qwen4exp first head reads for tokens[i0, n), in prompt order, each row once; same hash as the graph input
// (llm_graph_input_qwen4exp_ple::set_input). Empty when the model has no such table.
void llama_prompt_prefetch_rows(const llama_model & model, const llama_token * tokens, int32_t n, int32_t i0,
                                std::vector<int32_t> & rows);
