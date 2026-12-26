// Lamplight 0572 vk-home-probe: does Windows put new card memory into the PC's RAM when a nearly full card's working memory is
// freed and made again at once? (npc keep1, Dec 26: a piece of 835 or 957 MiB of it sat in shared RAM with 1-2 GB of the
// card free, so reads and writes were slow, and neither Vulkan's nor DXGI's figures showed it.) No model is needed.
//
//   vk-home-probe <device, e.g. Vulkan0> [rounds, 6] [pinned host MiB, 5400]
//
// Build beside a built checkout (<build> = its build folder):
//   g++ -O2 -std=c++17 -I llama.cpp/ggml/include lamplight/tests/vk-home-probe.cpp -L <build>/bin -lggml -lggml-base -Wl,-rpath,<build>/bin -o vk-home-probe
//   cl /O2 /EHsc /std:c++17 /I llama.cpp\ggml\include lamplight\tests\vk-home-probe.cpp /Fe<build>\bin\ /link /LIBPATH:<build>\ggml\src ggml.lib ggml-base.lib
//
// For each amount of card memory left free: fill the card, then again and again free two buffers of the working memory's
// sizes and make two of slightly other sizes, after waiting 0 to 1000 ms. Every buffer's speed on the card is measured;
// one that runs at under a third of the fastest is in RAM. For those: does it come home by itself, or when made again?
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <pdh.h>
#    include <pdhmsg.h>
#endif

static const size_t MiB = 1024*1024;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void wait_ms(int ms) {
    if (ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
}

// what Windows says of this process: MiB on the card ("Dedicated Usage") or in shared RAM ("Shared Usage"); -1 unknown
static double windows_mib(const wchar_t * what) {
#ifdef _WIN32
    static HMODULE dll = LoadLibraryA("pdh.dll");
    if (dll == nullptr) {
        return -1;
    }
    auto open    = (decltype(&PdhOpenQueryW))                (void *) GetProcAddress(dll, "PdhOpenQueryW");
    auto add     = (decltype(&PdhAddEnglishCounterW))        (void *) GetProcAddress(dll, "PdhAddEnglishCounterW");
    auto collect = (decltype(&PdhCollectQueryData))          (void *) GetProcAddress(dll, "PdhCollectQueryData");
    auto values  = (decltype(&PdhGetFormattedCounterArrayW)) (void *) GetProcAddress(dll, "PdhGetFormattedCounterArrayW");
    auto close   = (decltype(&PdhCloseQuery))                (void *) GetProcAddress(dll, "PdhCloseQuery");
    if (!open || !add || !collect || !values || !close) {
        return -1;
    }
    PDH_HQUERY   q = nullptr;
    PDH_HCOUNTER c = nullptr;
    const std::wstring path = L"\\GPU Process Memory(pid_" + std::to_wstring(GetCurrentProcessId()) + L"_*)\\" + what;
    double sum = -1;
    if (open(nullptr, 0, &q) == ERROR_SUCCESS) {
        if (add(q, path.c_str(), 0, &c) == ERROR_SUCCESS && collect(q) == ERROR_SUCCESS) {
            DWORD size = 0, n = 0;
            if (values(c, PDH_FMT_LARGE, &size, &n, nullptr) == (PDH_STATUS) PDH_MORE_DATA && size > 0) {
                std::vector<char> mem(size);
                auto * items = (PDH_FMT_COUNTERVALUE_ITEM_W *) mem.data();
                if (values(c, PDH_FMT_LARGE, &size, &n, items) == ERROR_SUCCESS) {
                    sum = 0;
                    for (DWORD i = 0; i < n; i++) {
                        sum += (double) items[i].FmtValue.largeValue/MiB;
                    }
                }
            }
        }
        close(q);
    }
    return sum;
#else
    (void) what;
    return -1;
#endif
}

struct block {
    ggml_backend_buffer_t buf = nullptr;
    size_t                size = 0;
};

static ggml_backend_t             backend;
static ggml_backend_buffer_type_t buft;

static block make(double mib) {
    block b;
    b.size = (size_t) (mib*MiB)/4096*4096;
    b.buf  = ggml_backend_buft_alloc_buffer(buft, b.size);
    return b;
}
static void drop(block & b) {
    ggml_backend_buffer_free(b.buf);
    b.buf = nullptr;
}

// GB/s of the card reading and writing the whole buffer, the best of n
static double speed(const block & b, int n = 3) {
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t rows = (int64_t) (b.size/sizeof(float)/4096);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, rows);
    ggml_backend_tensor_alloc(b.buf, t, ggml_backend_buffer_get_base(b.buf));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * out = ggml_scale_inplace(ctx, t, 1.0f);
    ggml_backend_view_init(out);
    ggml_build_forward_expand(gf, out);
    double best = 0;
    for (int i = 0; i < n; i++) {
        const double t0 = now_ms();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            printf("a graph failed\n");
            exit(1);
        }
        ggml_backend_synchronize(backend);
        best = std::max(best, 2.0*b.size/1e6/(now_ms() - t0));
    }
    ggml_free(ctx);
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        printf("usage: vk-home-probe <device> [rounds] [pinned host MiB]\n");
        return 1;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int    rounds = argc > 2 ? atoi(argv[2]) : 6;
    const double pinned = argc > 3 ? atof(argv[3]) : 5400;
    const double small  = getenv("PROBE_SCALE") ? atof(getenv("PROBE_SCALE")) : 1.0; // for a try without a card
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(argv[1]);
    if (dev == nullptr || (backend = ggml_backend_dev_init(dev, nullptr)) == nullptr) {
        printf("no device %s\n", argv[1]);
        return 1;
    }
    buft = ggml_backend_dev_buffer_type(dev);
    auto free_mib = [&]() {
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(dev, &fr, &tot);
        return (double) fr/MiB;
    };
    std::vector<ggml_backend_buffer_t> host;
    for (double left = pinned*small; left > 0 && ggml_backend_dev_host_buffer_type(dev) != nullptr; left -= 512) { // as the RAM cache holds
        host.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), (size_t) (std::min(left, 512.0)*MiB)));
    }
    const double a[2] = { 1008.05*small, 681.69*small };
    const double b[2] = { 957.55*small,  835.50*small };
    printf("%s: %.0f MiB free, on the card %.0f, in shared RAM %.0f (Windows)\n", argv[1], free_mib(), windows_mib(L"Dedicated Usage"), windows_mib(L"Shared Usage"));

    for (const double left : { 2000.0, 1500.0, 1000.0, 600.0, 300.0 }) {
        std::vector<block> work = { make(b[0]), make(b[1]) };
        std::vector<block> rest;
        while (small == 1.0 ? free_mib() > left + 64 : rest.size() < 3) {
            rest.push_back(make(small == 1.0 ? std::min(1000.0, free_mib() - left) : 32));
            if (rest.back().buf == nullptr) {
                rest.pop_back();
                break;
            }
            speed(rest.back(), 1);
        }
        double fast = 0;
        for (const block & x : rest) { fast = std::max(fast, speed(x)); }
        for (const block & x : work) { fast = std::max(fast, speed(x)); }
        const double shared0 = windows_mib(L"Shared Usage");
        printf("\n== %.0f MiB left free (engine says %.0f), %zu buffers beside the working memory, fastest %.0f GB/s, on the card %.0f, in shared RAM %.0f\n",
               left, free_mib(), rest.size(), fast, windows_mib(L"Dedicated Usage"), shared0);
        for (const int wait : { 0, 50, 250, 1000 }) {
            int n_work = 0, n_rest = 0, n_self = 0, n_cured = 0;
            for (int r = 0; r < rounds; r++) {
                const double * next = r % 2 ? b : a;
                for (block & x : work) { drop(x); }
                wait_ms(wait);
                for (int i = 0; i < 2; i++) { work[i] = make(next[i]); }
                if (work[0].buf == nullptr || work[1].buf == nullptr) {
                    printf("no memory for the working memory\n");
                    return 1;
                }
                double s[2];
                for (int i = 0; i < 2; i++) { s[i] = speed(work[i]); }
                int slow_rest = 0;
                for (const block & x : rest) { slow_rest += speed(x, 2) < fast/3; }
                const bool slow = s[0] < fast/3 || s[1] < fast/3;
                n_work += slow;
                n_rest += slow_rest > 0;
                printf("   wait %4d ms, round %d: working memory %.0f + %.0f GB/s%s, others in RAM: %d; engine free %.0f, on the card %.0f, in shared RAM %+.0f\n",
                       wait, r, s[0], s[1], slow ? " SLOW" : "", slow_rest, free_mib(), windows_mib(L"Dedicated Usage"), windows_mib(L"Shared Usage") - shared0);
                if (slow) {
                    wait_ms(3000);
                    bool home = true;
                    for (const block & x : work) { home = home && speed(x) >= fast/3; }
                    n_self += home;
                    if (!home) { // only the slow one, with everything at rest
                        for (int i = 0; i < 2; i++) {
                            if (speed(work[i]) < fast/3) {
                                drop(work[i]);
                                wait_ms(500);
                                work[i] = make(next[i]);
                            }
                        }
                        const bool cured = speed(work[0]) >= fast/3 && speed(work[1]) >= fast/3;
                        n_cured += cured;
                        printf("      after 3 s still slow; the slow one made again alone, 500 ms after it was freed: %s\n", cured ? "home" : "still slow");
                    }
                }
            }
            printf("RESULT left %4.0f wait %4d: working memory in RAM %d of %d rounds, others in RAM in %d; came home by itself %d, by making it again %d\n",
                   left, wait, n_work, rounds, n_rest, n_self, n_cured);
        }
        for (block & x : work) { drop(x); }
        for (block & x : rest) { drop(x); }
        wait_ms(1500);
    }
    for (auto h : host) { ggml_backend_buffer_free(h); }
    ggml_backend_free(backend);
    printf("DONE\n");
    return 0;
}
