// Lamplight stand-in for FLYX's core/interfaces/chat.h (only what core/document uses). Not FLYX code.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace flyx::interfaces {

struct ImageInput {
  std::vector<uint8_t> bytes;
  std::array<uint8_t, 32> sha256{};
  std::string mime;
  std::string detail;
};

struct RgbImage {
  std::vector<uint8_t> rgb;
  int width = 0;
  int height = 0;
};

struct AlphaBackground {};

struct ContentPart {
  enum Kind { kText = 0, kImage = 1 } kind = kText;
  std::string text;
  std::shared_ptr<const ImageInput> image;

  static ContentPart make_text(std::string s) { return {kText, std::move(s), nullptr}; }
  static ContentPart make_image(std::shared_ptr<const ImageInput> img) { return {kImage, {}, std::move(img)}; }
};

}  // namespace flyx::interfaces
