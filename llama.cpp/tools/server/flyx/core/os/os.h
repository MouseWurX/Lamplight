// Lamplight stand-in for FLYX's core/os/os.h (only now_ms). Not FLYX code.
#pragma once
#include <chrono>

namespace flyx::os {

inline double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace flyx::os
