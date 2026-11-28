#pragma once
// Lamplight 0141: the brain file's pages read once after load (see llama-page-warm.cpp)

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct llama_page_warm;

// starts a helper thread that reads one byte of every page in ranges; nullptr when there is nothing to do
llama_page_warm * llama_page_warm_start(std::vector<std::pair<const uint8_t *, size_t>> ranges);
// stops the helper (if it is still reading) and waits for it; call before the ranges are unmapped
void llama_page_warm_stop(llama_page_warm * w);
// Lamplight 0141: the decision, kept apart so it can be told plainly: 0 = warm, else the reason it is skipped
const char * llama_page_warm_refuse(double need_mib, double avail_mib, double floor_mib);
// free RAM in MiB (-1 when not known)
double llama_page_warm_avail_mib();
