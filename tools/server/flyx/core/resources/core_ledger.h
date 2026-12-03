// Lamplight stand-in for FLYX's core/resources/core_ledger.h. Not FLYX code. FLYX leases a CPU core to a document
// reader so it does not slow its backend's threads; llama-server has no such ledger, so a lease holds nothing.
#pragma once

namespace flyx::resources {

class CoreLedger {
 public:
  class Lease {
   public:
    Lease() = default;
    void release() {}
  };
  static CoreLedger & process() {
    static CoreLedger l;
    return l;
  }
  Lease lease() { return {}; }
};

}  // namespace flyx::resources
