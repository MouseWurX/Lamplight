#pragma once

struct llama_model;

// Lamplight 0020 (expert tiers, the warm tier): pin the busiest experts that sit in RAM, so the operating system
// never drops them back to the disk when a brain is bigger than the RAM. Off unless LLAMA_EXPERT_WARM_MIB is set.
// Runs once per brain; later calls for the same brain do nothing.
void llama_expert_tiers_pin_warm(const llama_model & model);

// Lamplight 0201: true once the warm tier has pinned (or tried to pin) experts in this process
bool llama_expert_tiers_warm_pinned();

// Lamplight 0286: the brain is going: unpin its warm experts and forget them (called from ~llama_model)
void llama_expert_tiers_forget(const llama_model & model);
