// Lamplight 0244: per-device Vulkan tuning tables.
//
// Port of FLYX's per-GPU tuning tables (enwove/flyx, Apache-2.0, Copyright 2026 The flyx Authors; see its
// backends/cuda/variants/<arch>/tables/<sku>.toml and `cuda_bench tune`). FLYX measures each kernel choice on the
// card and keeps the winners in a file per card; this does the same for the choices ggml-vulkan makes by guess
// (8-bit activations or not, workgroup size, how many rows still take the vector kernels). lamplight/tools/vk-tune.py
// writes a table from test-backend-ops timings.
//
// GGML_VK_TUNING=<file>. Unset (the default), nothing changes. The file:
//
//   # comment
//   device = Radeon 780M          a section for devices whose name contains this (case-insensitive); "*" = any
//   round_rows = 16               rows (1..16) that still take the matrix-vector kernels (as GGML_VK_ROUND_ROWS)
//   mmvq q4_K 1 off               8-bit activations for type q4_K at 1 row: on | off  (rows: N or A-B; type * = any)
//   mmvq * 2-16 on
//   dmmv_wg q6_K large            matrix-vector workgroup: large | subgroup   (type * = any)
//
// Rules before the first "device =" line apply to every device. Later rules win over earlier ones.
// GGML_VK_ROUND_ROWS, GGML_VK_FORCE_MMVQ / GGML_VK_DISABLE_MMVQ and exact rounds (0243) still take precedence.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"

struct vk_tuning_rule {
    int type;          // ggml_type, -1 = any
    uint32_t rows_lo;  // 1..16
    uint32_t rows_hi;
    int value;         // mmvq: 1 on, 0 off; dmmv_wg: 1 large, 0 subgroup
};

struct vk_tuning {
    uint32_t round_rows = 0;  // 0 = not set
    std::vector<vk_tuning_rule> mmvq;
    std::vector<vk_tuning_rule> dmmv_wg;
    bool loaded = false;

    // -1 = no rule
    static int find(const std::vector<vk_tuning_rule> & rules, ggml_type type, uint32_t rows) {
        int v = -1;
        for (const auto & r : rules) {
            if ((r.type == -1 || r.type == (int) type) && rows >= r.rows_lo && rows <= r.rows_hi) {
                v = r.value;
            }
        }
        return v;
    }
    int mmvq_for(ggml_type type, uint32_t rows) const { return find(mmvq, type, rows); }
    int dmmv_wg_for(ggml_type type) const { return find(dmmv_wg, type, 1); }
};

static inline std::string vk_tuning_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

static inline std::string vk_tuning_trim(const std::string & s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) {
        return "";
    }
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static inline int vk_tuning_type(const std::string & name) {
    if (name == "*") {
        return -1;
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n != nullptr && vk_tuning_lower(n) == vk_tuning_lower(name)) {
            return t;
        }
    }
    return -2;
}

static inline bool vk_tuning_rows(const std::string & s, uint32_t & lo, uint32_t & hi) {
    const size_t dash = s.find('-');
    lo = (uint32_t) atoi(s.substr(0, dash).c_str());
    hi = dash == std::string::npos ? lo : (uint32_t) atoi(s.substr(dash + 1).c_str());
    return lo >= 1 && hi >= lo && hi <= 16;
}

// The rules of `path` that apply to device `device_name`. Bad lines are reported and skipped.
static inline vk_tuning vk_tuning_load(const char * path, const std::string & device_name) {
    vk_tuning t;
    if (path == nullptr || *path == '\0') {
        return t;
    }
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ggml_vulkan: GGML_VK_TUNING: cannot read " << path << std::endl;
        return t;
    }
    const std::string dev = vk_tuning_lower(device_name);
    bool applies = true;
    bool any_section_matched = false;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) {
            line = line.substr(0, hash);
        }
        line = vk_tuning_trim(line);
        if (line.empty()) {
            continue;
        }
        auto bad = [&](const char * why) {
            std::cerr << "ggml_vulkan: GGML_VK_TUNING " << path << ":" << lineno << ": " << why << ", skipped" << std::endl;
        };
        const size_t eq = line.find('=');
        if (eq != std::string::npos) {
            const std::string key = vk_tuning_lower(vk_tuning_trim(line.substr(0, eq)));
            const std::string val = vk_tuning_trim(line.substr(eq + 1));
            if (key == "device") {
                applies = val == "*" || dev.find(vk_tuning_lower(val)) != std::string::npos;
                any_section_matched = any_section_matched || applies;
            } else if (key == "round_rows") {
                const int n = atoi(val.c_str());
                if (n < 1 || n > 16) {
                    bad("round_rows must be 1..16");
                } else if (applies) {
                    t.round_rows = (uint32_t) n;
                }
            } else {
                bad("unknown key");
            }
            continue;
        }
        std::istringstream ss(line);
        std::string kind, type_name, a, b;
        ss >> kind >> type_name >> a >> b;
        kind = vk_tuning_lower(kind);
        if (kind != "mmvq" && kind != "dmmv_wg") {
            bad("unknown rule");
            continue;
        }
        const int type = vk_tuning_type(type_name);
        if (type == -2) {
            bad("unknown type");
            continue;
        }
        if (kind == "mmvq") {
            vk_tuning_rule r { type, 1, 16, 0 };
            if (!vk_tuning_rows(a, r.rows_lo, r.rows_hi) || (b != "on" && b != "off")) {
                bad("expected: mmvq <type> <rows> on|off");
                continue;
            }
            r.value = b == "on";
            if (applies) t.mmvq.push_back(r);
        } else if (kind == "dmmv_wg") {
            if (a != "large" && a != "subgroup") {
                bad("expected: dmmv_wg <type> large|subgroup");
                continue;
            }
            if (applies) t.dmmv_wg.push_back({ type, 1, 16, a == "large" });
        }
    }
    t.loaded = true;
    if (!any_section_matched && (t.mmvq.empty() && t.dmmv_wg.empty() && t.round_rows == 0)) {
        std::cerr << "ggml_vulkan: GGML_VK_TUNING " << path << ": no rules for " << device_name << std::endl;
    }
    return t;
}
