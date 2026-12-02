// Capability probe only: this creates a native D3D12 device, but dispatches no rays.
// Uses the stable Node-API C interface rather than Node/V8 C++ internals.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <node_api.h>
#include <wrl/client.h>
#include <stdexcept>
#include <string>

using Microsoft::WRL::ComPtr;

namespace {
void check(napi_status status) {
    if (status != napi_ok) throw std::runtime_error("Node-API operation failed");
}

napi_value text(napi_env env, const std::string& value) {
    napi_value result;
    check(napi_create_string_utf8(env, value.data(), value.size(), &result));
    return result;
}

napi_value number(napi_env env, double value) {
    napi_value result;
    check(napi_create_double(env, value, &result));
    return result;
}

napi_value boolean(napi_env env, bool value) {
    napi_value result;
    check(napi_get_boolean(env, value, &result));
    return result;
}

void set(napi_env env, napi_value object, const char* key, napi_value value) {
    check(napi_set_named_property(env, object, key, value));
}

std::string utf8(const wchar_t* value) {
    const int size = WideCharToMultiByte(CP_UTF8, 0, value, -1, nullptr, 0, nullptr, nullptr);
    if (!size) throw std::runtime_error("Cannot convert adapter name");
    std::string result(size, '\0');
    WideCharToMultiByte(CP_UTF8, 0, value, -1, result.data(), size, nullptr, nullptr);
    result.pop_back();
    return result;
}

napi_value probe(napi_env env, napi_callback_info) {
    try {
        ComPtr<IDXGIFactory1> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
            throw std::runtime_error("Cannot create DXGI factory");

        napi_value result, adapters;
        check(napi_create_object(env, &result));
        check(napi_create_array(env, &adapters));
        set(env, result, "api", text(env, "Direct3D 12"));
        set(env, result, "probeOnly", boolean(env, true));

        for (UINT index = 0;; ++index) {
            ComPtr<IDXGIAdapter1> adapter;
            const HRESULT enumeration = factory->EnumAdapters1(index, &adapter);
            if (enumeration == DXGI_ERROR_NOT_FOUND) break;
            if (FAILED(enumeration)) throw std::runtime_error("Cannot enumerate DXGI adapters");
            DXGI_ADAPTER_DESC1 description{};
            if (FAILED(adapter->GetDesc1(&description)))
                throw std::runtime_error("Cannot read DXGI adapter description");

            napi_value item;
            check(napi_create_object(env, &item));
            const bool software = (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            set(env, item, "name", text(env, utf8(description.Description)));
            set(env, item, "software", boolean(env, software));
            set(env, item, "dedicatedMemoryMiB", number(env, description.DedicatedVideoMemory / 1048576.0));

            ComPtr<ID3D12Device> device;
            const HRESULT created = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device));
            set(env, item, "deviceCreationHresult", number(env, created));
            bool supportsHardwareRT = false;
            bool supportsInlineRayQueries = false;
            if (SUCCEEDED(created)) {
                D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
                const HRESULT queried = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options));
                set(env, item, "featureQueryHresult", number(env, queried));
                if (SUCCEEDED(queried)) {
                    supportsHardwareRT = !software && options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_0;
                    supportsInlineRayQueries = !software && options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
                    const char* tier = options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1 ? "1.1"
                        : options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_0 ? "1.0" : "unsupported";
                    set(env, item, "raytracingTier", text(env, tier));
                }
            }
            set(env, item, "supportsHardwareRT", boolean(env, supportsHardwareRT));
            set(env, item, "supportsInlineRayQueries", boolean(env, supportsInlineRayQueries));
            check(napi_set_element(env, adapters, index, item));
        }
        set(env, result, "adapters", adapters);
        return result;
    } catch (const std::exception& error) {
        napi_throw_error(env, nullptr, error.what());
        return nullptr;
    }
}

napi_value init(napi_env env, napi_value exports) {
    const napi_property_descriptor properties[] = {
        {"probe", nullptr, probe, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    if (napi_define_properties(env, exports, 1, properties) != napi_ok) return nullptr;
    return exports;
}
} // namespace

NAPI_MODULE(native_rt_probe, init)
