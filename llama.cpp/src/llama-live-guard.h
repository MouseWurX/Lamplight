#pragma once

// Lamplight 0175 (LLAMA_LIVE_GUARD=1, off unless set): GUPPI's live part, in the engine. See llama-live-guard.cpp.

#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_live_guard_state;

struct llama_live_guard {
    static bool enabled();

    // gpus: the cards this context runs on; n_ubatch: its step as made
    llama_live_guard(std::vector<ggml_backend_dev_t> gpus, uint32_t n_ubatch);

    // the step to read this decode at: want (the step the context would use) or smaller. n_tokens: the decode's size.
    uint32_t step(uint32_t want, uint32_t n_tokens);

    // the lowest free memory over this context's cards in MiB, as the guard reads it (-1: nothing readable)
    int64_t free_mib();

    // the context's memory was made again in place (0634): the edge cap was for the old one
    void remade() { cap = 0; last_used = 0; }

    void state(llama_live_guard_state * out) const;

    uint32_t chat_step() const { return chat; }
    uint32_t margin_mib() const { return margin; }

private:
    void read_heat(int64_t now_ms);
    void check_edge(uint32_t want);

    std::vector<ggml_backend_dev_t> gpus;
    std::vector<std::string>        pci;   // each card's PCI bus id, for NVML ('' = unknown)

    uint32_t n_ubatch;
    uint32_t chat;          // the chat step: the step taken while the card is slowed, and the floor of the edge cap
    uint32_t margin;        // MiB kept free on every card
    int64_t  every_ms;      // heat read at most this often
    int64_t  clear_ms;      // clear of heat for this long before carrying on
    int64_t  spill_limit;   // MiB of this program's shared (system) memory use that counts as a spill

    bool        hot = false;
    int64_t     hot_since   = 0;
    int64_t     clear_since = 0;
    int64_t     heat_at     = -1;
    uint32_t    mask        = 0;
    bool        heat_read   = false; // a throttle reading was ever had
    std::string why;

    uint32_t cap       = 0;   // edge cap on the step (0 = none)
    int64_t  min_free  = -1;  // the last free figure read before a big step
    int64_t  shared0   = -1;  // this program's shared memory use when the guard started (Windows), MiB
    int64_t  spill     = -1;  // this program's shared memory use at the last read (Windows), MiB; -1 = no reading
    int64_t  spill_at  = 0;   // when it was read, ms
    uint32_t n_hot     = 0;   // decodes taken at the chat step for heat
    uint32_t n_edge    = 0;   // times the edge lowered the cap
    uint32_t last_used = 0;
};
