#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "gguf.h"
#ifdef _WIN32
#  define NOMINMAX
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
#else
#  include <unistd.h>
#endif
#include <algorithm>
#include <clocale>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <regex>
#include <stdio.h>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif


// NOTE: this is copied from common.cpp to avoid linking with libcommon
static std::string common_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

// NOTE: this is copied from common.cpp to avoid linking with libcommon
#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

// NOTE: this is copied from common.cpp to avoid linking with libcommon
static std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

// NOTE: this is copied from common.h to avoid linking with libcommon
static bool common_create_directories(const std::filesystem::path & path, std::error_code & ec) {
#if defined(__linux__)
    return std::filesystem::create_directories(path / "", ec);
#else
    return std::filesystem::create_directories(path, ec);
#endif
}

struct rpc_server_params {
    std::string              host        = "127.0.0.1";
    int                      port        = 50052;
    bool                     use_cache   = false;
    int                      n_threads   = std::max(1U, std::thread::hardware_concurrency()/2);
    std::vector<std::string> devices;
    std::vector<std::string> seeds; // Lamplight: brain files to fill the cache from, then exit
};

static void print_usage(int /*argc*/, char ** argv, rpc_server_params params) {
    fprintf(stderr, "Usage: %s [options]\n\n", argv[0]);
    fprintf(stderr, "options:\n");
    fprintf(stderr, "  -h, --help                       show this help message and exit\n");
    fprintf(stderr, "  -t, --threads N                  number of threads for the CPU device (default: %d)\n", params.n_threads);
    fprintf(stderr, "  -d, --device <dev1,dev2,...>     comma-separated list of devices\n");
    fprintf(stderr, "  -H, --host HOST                  host to bind to (default: %s)\n", params.host.c_str());
    fprintf(stderr, "  -p, --port PORT                  port to bind to (default: %d)\n", params.port);
    fprintf(stderr, "  -c, --cache                      enable local file cache\n");
    fprintf(stderr, "  --seed FILE.gguf                 fill the local file cache from a brain file on this machine, then exit (may be repeated)\n");
    fprintf(stderr, "\n");
}

static bool rpc_server_params_parse(int argc, char ** argv, rpc_server_params & params) {
    std::string arg;
    for (int i = 1; i < argc; i++) {
        arg = argv[i];
        if (arg == "-H" || arg == "--host") {
            if (++i >= argc) {
                return false;
            }
            params.host = argv[i];
        } else if (arg == "-t" || arg == "--threads") {
            if (++i >= argc) {
                return false;
            }
            params.n_threads = std::stoi(argv[i]);
            if (params.n_threads <= 0) {
                fprintf(stderr, "error: invalid number of threads: %d\n", params.n_threads);
                return false;
            }
        } else if (arg == "-d" || arg == "--device") {
            if (++i >= argc) {
                return false;
            }
            const std::regex regex{ R"([,/]+)" };
            std::string dev_str = argv[i];
            std::sregex_token_iterator iter(dev_str.begin(), dev_str.end(), regex, -1);
            std::sregex_token_iterator end;
            for ( ; iter != end; ++iter) {
                try {
                    params.devices.push_back(*iter);
                } catch (const std::exception & ) {
                    fprintf(stderr, "error: invalid device: %s\n", iter->str().c_str());
                    return false;
                }
            }
        } else if (arg == "-p" || arg == "--port") {
            if (++i >= argc) {
                return false;
            }
            params.port = std::stoi(argv[i]);
            if (params.port <= 0 || params.port > 65535) {
                return false;
            }
        } else if (arg == "-c" || arg == "--cache") {
            params.use_cache = true;
        } else if (arg == "--seed") {
            if (++i >= argc) {
                return false;
            }
            params.seeds.push_back(argv[i]);
            params.use_cache = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argc, argv, params);
            exit(0);
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            print_usage(argc, argv, params);
            exit(0);
        }
    }
    return true;
}

static std::vector<ggml_backend_dev_t> get_devices(const rpc_server_params & params) {
    std::vector<ggml_backend_dev_t> devices;
    if (!params.devices.empty()) {
        for (auto device : params.devices) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(device.c_str());
            if (dev) {
                devices.push_back(dev);
            } else {
                fprintf(stderr, "error: unknown device: %s\n", device.c_str());
                fprintf(stderr, "available devices:\n");
                for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                    auto * dev = ggml_backend_dev_get(i);
                    size_t free, total;
                    ggml_backend_dev_memory(dev, &free, &total);
                    printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
                }
                return {};
            }
        }
    }

    // Try non-CPU devices first
    if (devices.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            enum ggml_backend_dev_type dev_type = ggml_backend_dev_type(dev);
            if (dev_type != GGML_BACKEND_DEVICE_TYPE_CPU && dev_type != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                devices.push_back(dev);
            }
        }
    }

    // If there are no accelerators, fallback to CPU device
    if (devices.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (dev) {
            devices.push_back(dev);
        }
    }

    return devices;
}

// Lamplight: --seed. A client sends a hash before any weight above the threshold (ggml-rpc.cpp
// rpc_hash_threshold) and skips sending it when the cache holds a file of that name. The weights in a gguf file are
// the exact bytes the client hashes, so the cache can be filled from a copy of the brain on this machine instead of
// over the network. Same hash (64-bit FNV-1a), same threshold (GGML_RPC_HASH_MIN), same names (16 hex digits).
// Files are written as NAME.part and renamed when whole, so a stopped seed never leaves a short file behind.
// Prints "seed: <done>/<total> <path>" lines; exit code 0 when every file was seeded.
static size_t seed_threshold() {
    const char * env = std::getenv("GGML_RPC_HASH_MIN");
    if (env && *env) {
        char * end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        if (end && *end == '\0') {
            return (size_t) v;
        }
    }
    return (size_t) 1024 * 1024;
}

static uint64_t seed_fnv(const uint8_t * data, size_t len, uint64_t hash = 0xcbf29ce484222325ULL) {
    const uint64_t prime = 0x100000001b3ULL;
    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= prime;
    }
    return hash;
}

static bool seed_one(const std::string & fname, const std::filesystem::path & dir) {
    struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * g = gguf_init_from_file(fname.c_str(), gp);
    if (!g) {
        fprintf(stderr, "seed: can't read %s\n", fname.c_str());
        return false;
    }
    FILE * f = ggml_fopen(fname.c_str(), "rb"); // the same way gguf_init_from_file opens it
    if (!f) {
        gguf_free(g);
        fprintf(stderr, "seed: can't open %s\n", fname.c_str());
        return false;
    }
    const size_t  min   = seed_threshold();
    const size_t  base  = gguf_get_data_offset(g);
    const int64_t n     = gguf_get_n_tensors(g);
    int64_t total = 0, done = 0, wrote = 0;
    for (int64_t i = 0; i < n; ++i) {
        total += gguf_get_tensor_size(g, i) > min ? 1 : 0;
    }
    std::vector<uint8_t> buf;
    bool ok = true;
    for (int64_t i = 0; i < n && ok; ++i) {
        const size_t size = gguf_get_tensor_size(g, i);
        if (size <= min) {
            continue;
        }
        const uint64_t at = base + gguf_get_tensor_offset(g, i);
        buf.resize(size);
#ifdef _WIN32
        ok = _fseeki64(f, (long long) at, SEEK_SET) == 0;
#else
        ok = fseeko(f, (off_t) at, SEEK_SET) == 0;
#endif
        ok = ok && fread(buf.data(), 1, size, f) == size;
        if (!ok) {
            fprintf(stderr, "seed: %s is shorter than it says (%s)\n", fname.c_str(), gguf_get_tensor_name(g, i));
            break;
        }
        char name[17];
        snprintf(name, sizeof(name), "%016llx", (unsigned long long) seed_fnv(buf.data(), size));
        const std::filesystem::path file = dir / name;
        std::error_code ec;
        if (!std::filesystem::exists(file, ec)) {
            const std::filesystem::path part = dir / (std::string(name) + ".part");
#ifdef _WIN32
            FILE * o = _wfopen(part.wstring().c_str(), L"wb");
#else
            FILE * o = fopen(part.string().c_str(), "wb");
#endif
            ok = o && fwrite(buf.data(), 1, size, o) == size;
            if (o) {
                ok = fclose(o) == 0 && ok;
            }
            if (ok) {
                std::filesystem::rename(part, file, ec);
                ok = !ec;
            }
            if (!ok) {
                std::filesystem::remove(part, ec);
                fprintf(stderr, "seed: couldn't write %s (is the disk full?)\n", file.string().c_str());
                break;
            }
            wrote++;
        }
        done++;
        fprintf(stdout, "seed: %lld/%lld %s\n", (long long) done, (long long) total, fname.c_str());
        fflush(stdout);
    }
    fclose(f);
    gguf_free(g);
    fprintf(stdout, "seed: %s %s (%lld new of %lld)\n", ok ? "done" : "stopped", fname.c_str(), (long long) wrote, (long long) total);
    fflush(stdout);
    return ok;
}

int main(int argc, char * argv[]) {
    std::setlocale(LC_NUMERIC, "C");

    ggml_backend_load_all();

    rpc_server_params params;
    if (!rpc_server_params_parse(argc, argv, params)) {
        fprintf(stderr, "Invalid parameters\n");
        return 1;
    }

    if (params.host != "127.0.0.1") {
        fprintf(stderr, "\n");
        fprintf(stderr, "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
        fprintf(stderr, "WARNING: Host ('%s') is != '127.0.0.1'\n", params.host.c_str());
        fprintf(stderr, "         Never expose the RPC server to an open network!\n");
        fprintf(stderr, "         This is an experimental feature and is not secure!\n");
        fprintf(stderr, "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
        fprintf(stderr, "\n");
    }

    auto devices = get_devices(params);
    if (devices.empty()) {
        fprintf(stderr, "No devices found\n");
        return 1;
    }
    std::string endpoint = params.host + ":" + std::to_string(params.port);
    const char * cache_dir = nullptr;
    std::string cache_dir_str;
    if (params.use_cache) {
        const std::filesystem::path cache_dir_path = fs_get_cache_directory() / "rpc";
        std::error_code ec;
        common_create_directories(cache_dir_path, ec);
        if (ec) {
            fprintf(stderr, "Failed to create cache directory: %s\n", cache_dir_path.string().c_str());
            return 1;
        }
        cache_dir_str = cache_dir_path.string();
        cache_dir = cache_dir_str.c_str();
        if (!params.seeds.empty()) {
            bool all = true;
            for (const auto & seed : params.seeds) {
                all = seed_one(seed, cache_dir_path) && all;
            }
            return all ? 0 : 1;
        }
    }

    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (!reg) {
        fprintf(stderr, "Failed to find RPC backend\n");
        return 1;
    }

    auto start_server_fn = (decltype(ggml_backend_rpc_start_server)*) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    if (!start_server_fn) {
        fprintf(stderr, "Failed to obtain RPC backend start server function\n");
        return 1;
    }

    start_server_fn(endpoint.c_str(), cache_dir, params.n_threads, devices.size(), devices.data());
    return 0;
}
