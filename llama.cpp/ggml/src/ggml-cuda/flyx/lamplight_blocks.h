// Lamplight 0232 flyx-rounds: what ggml-cuda.cu calls of FLYX's rounds on GGML block weights (this folder).
// Host-only header: no FLYX or CUDA device types.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lamplight_flyx {

// FLYX's dtype number of a ggml type; -1 where the FLYX kernels take no such type.
int dtype_of(int ggml_type);

// Whether the kernels take a [N, K] weight of this ggml type (K a whole number of blocks, the type known).
bool supported(int ggml_type, int64_t K);

// A packed weight of n_blocks blocks: its payload plane, then (from scales_offset) its plane of binary16 scales.
size_t scales_offset(int ggml_type, size_t n_blocks);
size_t packed_bytes(int ggml_type, size_t n_blocks);
// The bytes per block in ggml's own layout, and the weights per block.
int file_block_bytes(int ggml_type);
int block_values(int ggml_type);
// A block's bytes in the payload plane and in the scales plane.
int payload_bytes(int ggml_type);
int scale_bytes(int ggml_type);

// Host: ggml's blocks to FLYX's planes and back (n_blocks whole blocks; payload and scales point into one buffer
// laid out as above, or anywhere).
void pack(int ggml_type, const void * file, size_t n_blocks, void * payload, void * scales);
void unpack(int ggml_type, const void * payload, const void * scales, size_t n_blocks, void * file);

// Device: FLYX's planes back to ggml's blocks (for the passes of more than 16 rows, which run ggml's own kernels).
void unpack_device(int ggml_type, const void * payload, const void * scales, size_t n_blocks, void * file,
                   cudaStream_t st);

// Once per device, before any graph capture: the decoders' tables and the device's tuning table.
struct DeviceInfo {
    int tuning = -1;        // FLYX's tuning table (variants/<arch>/tables/<sku>.toml), -1: the defaults
    bool pdl = false;       // programmatic dependent launch, as the table says
    int code_arch = 0;      // the architecture the loaded code was built for (80, 86, 89, 120, ...)
    const char * table = nullptr;  // the table's name (null: the defaults)
};
DeviceInfo init_device(const char * device_name, int cc);

// Device scratch of a round: the rows in 8 bits (q8 bytes [rows][K], scales [rows][K/32], sums [rows][K/16]) and the
// split kernel's sums and counters (persistent, zero between launches: the kernel sets its counters back itself).
size_t round_q8_bytes(int rows, int64_t K);
// The three parts of such scratch (Lamplight 0234: a producer that stages rows itself writes them there).
void round_q8_planes(void * q8, int rows, int64_t K, int8_t ** q, float ** d, float ** sums);
size_t split_parts_floats();
size_t split_count_ints();

struct RoundArgs {
    int ggml_type = 0;
    const void * payload = nullptr;
    const void * scales = nullptr;
    int N = 0;                 // output columns (the weight's rows)
    int K = 0;
    const float * x = nullptr; // [rows][ldx] float32
    int64_t ldx = 0;
    int rows = 0;              // 1..16
    float * y = nullptr;       // [rows][ldy] float32
    int64_t ldy = 0;
    void * q8 = nullptr;       // round_q8_bytes(rows, K) bytes of device memory
    float * split_parts = nullptr;
    int * split_count = nullptr;
    int tuning = -1;
    bool pdl = false;
    cudaStream_t st = nullptr;
};
// y = x W^T: the rows staged in 8 bits, then the round's kernel by the tuning table's rules.
void round(const RoundArgs & a);
// The two halves of round(): the rows in 8 bits into a.q8 (x, ldx, rows, K), and the round's kernel on them (the rest).
// A staged a.q8 serves every round on the same rows (Lamplight 0233 flyx-stage-once).
void round_stage(const RoundArgs & a);
void round_gemm(const RoundArgs & a);

}  // namespace lamplight_flyx
