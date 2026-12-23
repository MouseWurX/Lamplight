// Lamplight 0123 (LLAMA_KV_BODY): the SJ-KVaRN codec, built once. sj_kvarn.h is JakeATX's MIT library, unchanged
// (https://github.com/JakeATX/sj-kvarn-codec; its sealed-body method follows Huawei's KVarN, Apache-2.0). It must not be
// built with -ffast-math: its stored bytes rely on exact rounding.
#define SJ_KVARN_IMPLEMENTATION
#include "sj_kvarn.h"
