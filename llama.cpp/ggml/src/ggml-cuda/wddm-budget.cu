// Lamplight 0068: on Windows, the card's free memory as WDDM will let this program use it.
//
// cudaMemGetInfo on a WDDM card doesn't know what Windows has promised other programs (a game, the desktop), and when
// a program goes over its share WDDM doesn't fail: it quietly moves memory to shared system memory over PCIe, and the
// brain gets very slow. DXGI's QueryVideoMemoryInfo gives the budget Windows sets for this program and what it uses
// now, so (budget - used) is what can still be taken without spilling. The card is matched by its LUID; a card with
// no DXGI adapter (TCC mode) or any failure returns false and the caller keeps cudaMemGetInfo's figure.
// dxgi.dll is loaded at run time, so nothing new is linked.

#include "wddm-budget.cuh"

#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <cstring>
#include <cstddef>

bool ggml_cuda_wddm_budget(const char luid[8], size_t * budget, size_t * used) {
    static HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) {
        return false;
    }
    typedef HRESULT (WINAPI * create_factory_t)(REFIID, void **);
    const create_factory_t create = (create_factory_t) (void *) GetProcAddress(dxgi, "CreateDXGIFactory1");
    if (create == nullptr) {
        return false;
    }
    IDXGIFactory1 * factory = nullptr;
    if (FAILED(create(__uuidof(IDXGIFactory1), (void **) &factory)) || factory == nullptr) {
        return false;
    }
    bool found = false;
    IDXGIAdapter1 * adapter = nullptr;
    for (UINT i = 0; !found && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, luid, sizeof(LUID)) == 0) {
            IDXGIAdapter3 * adapter3 = nullptr;
            if (SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), (void **) &adapter3)) && adapter3 != nullptr) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info;
                if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) && info.Budget > 0) {
                    *budget = (size_t) info.Budget;
                    *used   = (size_t) info.CurrentUsage;
                    found   = true;
                }
                adapter3->Release();
            }
        }
        adapter->Release();
        adapter = nullptr;
    }
    factory->Release();
    return found;
}

#endif // defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
