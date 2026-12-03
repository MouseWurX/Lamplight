// Lamplight stand-in for FLYX's core/hub/sha256.h, on llama.cpp's vendored SHA-256. Not FLYX code.
#pragma once
#include <cstddef>
#include <string>
#include "hash/hash.h"

namespace flyx::hub {

class Sha256 {
 public:
  explicit Sha256(bool = false) {}
  void update(const void * data, size_t n) { buf_.append(static_cast<const char *>(data), n); }
  std::string hex() { return hash_sha256_hex(buf_.data(), buf_.size()); }

 private:
  std::string buf_;
};

}  // namespace flyx::hub
