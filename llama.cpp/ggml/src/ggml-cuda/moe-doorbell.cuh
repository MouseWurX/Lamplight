#include "common.cuh"

// Lamplight 0042: the MoE doorbell on the card (see ggml_moe_doorbell_ring and ggml_moe_doorbell_join in ggml.h)
void ggml_cuda_op_moe_doorbell(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the card can ring the doorbell itself: NVIDIA, Volta or newer (it sleeps while it waits)
bool ggml_cuda_moe_doorbell_supported(int device, const ggml_tensor * op);

// mapped pinned memory for the doorbell: the host pointer, and in *dev the card's pointer to the same bytes
void * ggml_cuda_moe_doorbell_alloc(size_t size, void ** dev);
void   ggml_cuda_moe_doorbell_free(void * host);
