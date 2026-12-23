// Lamplight stand-in for FLYX's core/vision/image.h. Not FLYX code. Lamplight reads documents as text only
// (Options::vision is always false), so no image is ever decoded; these refuse.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "core/interfaces/chat.h"

namespace flyx::vision {

inline bool decode_image_bytes(const uint8_t *, size_t, interfaces::RgbImage *, std::string * err,
                               interfaces::AlphaBackground = {}) {
  if (err) *err = "images in documents are not read here";
  return false;
}
inline bool image_size(const uint8_t *, size_t, int *, int *, std::string * err) {
  if (err) *err = "images in documents are not read here";
  return false;
}
inline bool make_image_from_bytes(std::vector<uint8_t>, std::string, std::string, interfaces::ImageInput *,
                                  std::string * err) {
  if (err) *err = "images in documents are not read here";
  return false;
}

}  // namespace flyx::vision
