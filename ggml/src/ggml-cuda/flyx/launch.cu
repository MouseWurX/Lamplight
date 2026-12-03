// Lamplight 0232: the host side of FLYX's launches that its rounds on GGML block weights use, from
// backends/cuda/kernels/common/launch.cu and gemm.cu (enwove/flyx f9098de, Copyright 2026 The flyx Authors,
// Apache-2.0), cut down to those functions.
#include "launch.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gemm_tables.inc"

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

namespace flyx::cuda {

const KernelOptions& opts(const Launch& L) {
  static const KernelOptions defaults;
  return L.opt ? *L.opt : defaults;
}

const Scratch& scratch(const Launch& L) {
  if (!L.scratch) {
    std::fprintf(stderr, "flyx-cuda: a GEMM input was to be staged without scratch\n");
    std::abort();
  }
  return *L.scratch;
}

void check_fits(size_t n, size_t cap, const char* what) {
  if (n <= cap) return;
  std::fprintf(stderr, "flyx-cuda: %s needs %zu elements of scratch, has %zu\n", what, n, cap);
  std::abort();
}

namespace {
__global__ void k_compiled_for() {}
}  // namespace

int compiled_arch() {
  static const int arch = [] {
    cudaFuncAttributes a{};
    const bool ok = cudaFuncGetAttributes(&a, k_compiled_for) == cudaSuccess;
    cudaGetLastError();  // clear the error a missing kernel image leaves behind
    return ok ? a.ptxVersion : 0;
  }();
  return arch;
}

bool sm90_or_newer() {
  static const bool yes = [&] {
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    return major >= 9 && compiled_arch() >= 90;
  }();
  return yes;
}

int device_sm_count() {
  static const int sms = [] {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n > 0 ? n : 1;
  }();
  return sms;
}

size_t device_max_smem_optin() {
  static const size_t limit = [] {
    int dev = 0, bytes = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return bytes > 0 ? size_t(bytes) : size_t(48 * 1024);
  }();
  return limit;
}

// ---- tuning tables (gemm.cu) ----------------------------------------------------------------------------------
namespace {
int gemm_tuning_for(const char* device_name, int cc, bool* by_arch) {
  int sku = -1;
  for (int s = 0; s < tables::kSkuCount; ++s)
    for (int d = 0; d < tables::kSkus[s].n_devices; ++d)
      if (std::strcmp(tables::kSkus[s].devices[d], device_name) == 0) sku = s;
  if (by_arch) *by_arch = false;
  for (int i = 0; sku < 0 && i < tables::kArchTableCount; ++i)
    if (tables::kArchTables[i].cc == cc) {
      sku = tables::kArchTables[i].sku;
      if (by_arch) *by_arch = true;
    }
  return sku;
}

bool gemm_tuning_compiled_for(int tuning, int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)tuning, (void)cc;
  return true;
#else
  if (tuning < 0 || tuning >= tables::kSkuCount) return true;
  const int sa = tables::kSkuArch[tuning];
  return sa == 0 || sa == cc || (cc == 80 && (sa == 86 || sa == 89));
#endif
}
}  // namespace

const char* gemm_tuning_name(int tuning) { return tuning >= 0 ? tables::kSkus[tuning].name : nullptr; }

bool gemm_tuning_pdl(int tuning) { return tuning >= 0 && tuning < tables::kSkuCount && tables::kSkus[tuning].pdl; }

int gemm_tuning_auto(const char* device_name, int device_cc, int code_cc) {
  bool by_arch = false;
  int tuning = gemm_tuning_for(device_name, device_cc, &by_arch);
  // A table whose kernels the loaded code was not compiled for (a release build, an architecture list without the
  // device's) gives way to the loaded code's architecture's table, and that one to the defaults.
  if (tuning >= 0 && !gemm_tuning_compiled_for(tuning, code_cc)) {
    tuning = gemm_tuning_for("", code_cc, &by_arch);
    if (tuning >= 0 && !gemm_tuning_compiled_for(tuning, code_cc)) tuning = -1;
  }
  return tuning;
}

}  // namespace flyx::cuda
