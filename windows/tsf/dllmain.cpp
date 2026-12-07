/*
 * dllmain.cpp — COM server exports & Windows TSF profile registration for soh_tsf.dll.
 */
#include <windows.h>
#include <msctf.h>
#include <objbase.h>
#include <olectl.h>

#include <atomic>
#include <new>
#include <string>

#include "../common/soh_win_guids.h"
#include "soh_tsf_service.h"

HINSTANCE g_soh_dll_instance = nullptr;
static std::atomic<LONG> g_dll_ref_count{0};

void SohDllAddRef() { g_dll_ref_count.fetch_add(1, std::memory_order_relaxed); }
void SohDllRelease() { g_dll_ref_count.fetch_sub(1, std::memory_order_acq_rel); }

namespace {

/* Explicit official Microsoft TSF category GUIDs for Windows 8/10/11
 * AppContainer / Immersive / SysTray compatibility across all SDK versions. */
static const GUID kGuidTfcatImmersiveSupport = {
    0x13a016df, 0x560b, 0x46cd, {0x94, 0x7a, 0x4c, 0x3a, 0xf1, 0xe0, 0xe3, 0x5d}
};
static const GUID kGuidTfcatSystraySupport = {
    0x25504fb4, 0x7bab, 0x4bc1, {0x9c, 0x69, 0xcf, 0x81, 0x89, 0x0f, 0x0e, 0xf5}
};

static const GUID *const kRegisteredCategories[] = {
    &GUID_TFCAT_TIP_KEYBOARD,
    &GUID_TFCAT_TIPCAP_SECUREMODE,
    &GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
    &GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    &kGuidTfcatImmersiveSupport,
    &kGuidTfcatSystraySupport,
};

class SohClassFactory final : public IClassFactory {
public:
    STDMETHODIMP QueryInterface(REFIID riid, void **ppv) override {
        if (!ppv) return E_INVALIDARG;
        *ppv = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_IClassFactory)) {
            *ppv = static_cast<IClassFactory *>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override {
        SohDllAddRef();
        return 2;
    }
    STDMETHODIMP_(ULONG) Release() override {
        SohDllRelease();
        return 1;
    }
    STDMETHODIMP CreateInstance(IUnknown *pUnkOuter, REFIID riid, void **ppv) override {
        if (!ppv) return E_INVALIDARG;
        *ppv = nullptr;
        if (pUnkOuter) return CLASS_E_NOAGGREGATION;
        auto *svc = new (std::nothrow) soh::win::SohTextService();
        if (!svc) return E_OUTOFMEMORY;
        HRESULT hr = svc->QueryInterface(riid, ppv);
        svc->Release();
        return hr;
    }
    STDMETHODIMP LockServer(BOOL fLock) override {
        if (fLock) {
            SohDllAddRef();
        } else {
            SohDllRelease();
        }
        return S_OK;
    }
};

SohClassFactory g_class_factory;

bool GetDllPath(std::wstring *out) {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(g_soh_dll_instance, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return false;
    out->assign(buf, n);
    return true;
}

HRESULT RegisterComClsid(const std::wstring &dll_path) {
    const std::wstring clsid_key = std::wstring(L"CLSID\\") + SOH_CLSID_TEXT_SERVICE_STR;
    HKEY hk = nullptr;
    LONG rc = RegCreateKeyExW(HKEY_CLASSES_ROOT, clsid_key.c_str(), 0, nullptr,
                              REG_OPTION_NON_VOLATILE, KEY_WRITE, nullptr, &hk, nullptr);
    if (rc != ERROR_SUCCESS) return HRESULT_FROM_WIN32(rc);
    const wchar_t desc[] = L"Soh Japanese IME";
    RegSetValueExW(hk, nullptr, 0, REG_SZ, reinterpret_cast<const BYTE *>(desc),
                   sizeof(desc));

    HKEY inproc = nullptr;
    rc = RegCreateKeyExW(hk, L"InprocServer32", 0, nullptr, REG_OPTION_NON_VOLATILE,
                         KEY_WRITE, nullptr, &inproc, nullptr);
    if (rc == ERROR_SUCCESS) {
        RegSetValueExW(inproc, nullptr, 0, REG_SZ,
                       reinterpret_cast<const BYTE *>(dll_path.c_str()),
                       static_cast<DWORD>((dll_path.size() + 1) * sizeof(wchar_t)));
        const wchar_t model[] = L"Apartment";
        RegSetValueExW(inproc, L"ThreadingModel", 0, REG_SZ,
                       reinterpret_cast<const BYTE *>(model), sizeof(model));
        RegCloseKey(inproc);
    }
    RegCloseKey(hk);
    return (rc == ERROR_SUCCESS) ? S_OK : HRESULT_FROM_WIN32(rc);
}

void UnregisterComClsid() {
    const std::wstring clsid_key = std::wstring(L"CLSID\\") + SOH_CLSID_TEXT_SERVICE_STR;
    RegDeleteTreeW(HKEY_CLASSES_ROOT, clsid_key.c_str());
}

} /* namespace */

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_soh_dll_instance = instance;
        DisableThreadLibraryCalls(instance);
    }
    return TRUE;
}

STDAPI DllCanUnloadNow() {
    return (g_dll_ref_count.load(std::memory_order_acquire) == 0) ? S_OK : S_FALSE;
}

STDAPI DllGetClassObject(REFCLSID rclsid, REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = nullptr;
    if (!IsEqualCLSID(rclsid, CLSID_SohTextService)) {
        return CLASS_E_CLASSNOTAVAILABLE;
    }
    return g_class_factory.QueryInterface(riid, ppv);
}

STDAPI DllRegisterServer() {
    std::wstring dll_path;
    if (!GetDllPath(&dll_path)) return E_FAIL;

    HRESULT hr = RegisterComClsid(dll_path);
    if (FAILED(hr)) return hr;

    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const bool need_uninit = SUCCEEDED(co_hr);

    /* Register base TSF TIP CLSID and Japanese (0x0411) profile with embedded Soh icon (index 0). */
    ITfInputProcessorProfiles *profiles = nullptr;
    hr = CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                          IID_ITfInputProcessorProfiles, reinterpret_cast<void **>(&profiles));
    if (SUCCEEDED(hr) && profiles) {
        hr = profiles->Register(CLSID_SohTextService);
        profiles->Release();
    }

    if (SUCCEEDED(hr)) {
        ITfInputProcessorProfileMgr *mgr = nullptr;
        hr = CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                              IID_ITfInputProcessorProfileMgr, reinterpret_cast<void **>(&mgr));
        if (SUCCEEDED(hr) && mgr) {
            const wchar_t name[] = L"Soh";
            hr = mgr->RegisterProfile(
                CLSID_SohTextService,
                SOH_LANGID_JAPANESE,
                GUID_SohProfile,
                name,
                static_cast<ULONG>(wcslen(name)),
                dll_path.c_str(),
                static_cast<ULONG>(dll_path.size()),
                0u,       /* icon index 0 -> IDI_SOH_ICON */
                nullptr,  /* default keyboard layout */
                0u,
                TRUE,     /* enable by default */
                0u);
            mgr->Release();
        }
    }

    if (SUCCEEDED(hr)) {
        ITfCategoryMgr *cat = nullptr;
        hr = CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                              IID_ITfCategoryMgr, reinterpret_cast<void **>(&cat));
        if (SUCCEEDED(hr) && cat) {
            for (const GUID *g : kRegisteredCategories) {
                HRESULT chr = cat->RegisterCategory(CLSID_SohTextService, *g, CLSID_SohTextService);
                if (FAILED(chr)) hr = chr;
            }
            cat->Release();
        }
    }

    if (need_uninit) CoUninitialize();
    return hr;
}

STDAPI DllUnregisterServer() {
    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const bool need_uninit = SUCCEEDED(co_hr);

    ITfCategoryMgr *cat = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfCategoryMgr, reinterpret_cast<void **>(&cat))) &&
        cat) {
        for (const GUID *g : kRegisteredCategories) {
            cat->UnregisterCategory(CLSID_SohTextService, *g, CLSID_SohTextService);
        }
        cat->Release();
    }

    ITfInputProcessorProfileMgr *mgr = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfInputProcessorProfileMgr,
                                   reinterpret_cast<void **>(&mgr))) &&
        mgr) {
        mgr->UnregisterProfile(CLSID_SohTextService, SOH_LANGID_JAPANESE, GUID_SohProfile, 0u);
        mgr->Release();
    }

    ITfInputProcessorProfiles *profiles = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfInputProcessorProfiles,
                                   reinterpret_cast<void **>(&profiles))) &&
        profiles) {
        profiles->Unregister(CLSID_SohTextService);
        profiles->Release();
    }

    if (need_uninit) CoUninitialize();
    UnregisterComClsid();
    return S_OK;
}

/* Invoked by Inno Setup Finish page ("rundll32.exe soh_tsf.dll,ActivateSohImeW")
 * in the interactive user's session so Soh becomes the active Japanese IME
 * immediately after installation without requiring manual Win+Space setup. */
extern "C" void CALLBACK ActivateSohImeW(HWND hwnd, HINSTANCE hinst, LPWSTR cmd_line, int cmd_show) {
    (void)hwnd;
    (void)hinst;
    (void)cmd_line;
    (void)cmd_show;

    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const bool need_uninit = SUCCEEDED(co_hr);

    ITfInputProcessorProfiles *profiles = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfInputProcessorProfiles,
                                   reinterpret_cast<void **>(&profiles))) &&
        profiles) {
        profiles->EnableLanguageProfile(CLSID_SohTextService, SOH_LANGID_JAPANESE, GUID_SohProfile, TRUE);
        profiles->EnableLanguageProfileByDefault(CLSID_SohTextService, SOH_LANGID_JAPANESE, GUID_SohProfile, TRUE);
        profiles->ChangeCurrentLanguage(SOH_LANGID_JAPANESE);
        profiles->Release();
    }

    ITfInputProcessorProfileMgr *mgr = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfInputProcessorProfileMgr,
                                   reinterpret_cast<void **>(&mgr))) &&
        mgr) {
        mgr->ActivateProfile(
            TF_PROFILETYPE_INPUTPROCESSOR,
            SOH_LANGID_JAPANESE,
            CLSID_SohTextService,
            GUID_SohProfile,
            nullptr,
            TF_IPPMF_FORSESSION | TF_IPPMF_ENABLEPROFILE);
        mgr->Release();
    }

    if (need_uninit) CoUninitialize();
}
