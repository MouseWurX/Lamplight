#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    10
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    0

#ifdef  __cplusplus
// Lamplight 0042 added GGML_OP_MOE_DOORBELL, which is never sent (steps go by their wire number, see bob_wire_ops)
// Lamplight 0139 added GGML_OP_TRELLIS and GGML_OP_TRELLIS_GET_ROWS (wire numbers 103 and 104)
// Lamplight 0403 added GGML_OP_FLASH_ATTN_EXT_BACK (wire number 105)
// Lamplight 0406 added GGML_OP_MUL_MAT_ID_BACK (wire number 106)
// Lamplight 0400 added GGML_OP_SSM_CONV_BACK, GGML_OP_SSM_SCAN_BACK, GGML_OP_GATED_DELTA_NET_BACK (wire numbers 107-109)
// Lamplight 0625 added GGML_OP_ADD_GRAM (wire number 110)
static_assert(GGML_OP_COUNT == 108, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
