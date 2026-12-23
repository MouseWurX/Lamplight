#pragma once

#include <cstddef>

// Lamplight 0068: Windows only (see wddm-budget.cu). WDDM's video memory budget for this program and what it uses
// now, for the card with this LUID; false when there is none (TCC mode, no DXGI) or on any failure.
bool ggml_cuda_wddm_budget(const char luid[8], size_t * budget, size_t * used);
