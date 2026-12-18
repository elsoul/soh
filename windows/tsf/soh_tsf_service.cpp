/*
 * soh_tsf_service.cpp — COM IUnknown, ITfTextInputProcessorEx activation,
 *                       ITfThreadMgrEventSink focus lifecycle, LangBar,
 *                       notify message window, and ITfDisplayAttributeProvider.
 */
#include <windows.h>
#include <msctf.h>
#include <objbase.h>

#include "soh_tsf_service.h"

#include <new>

#include "../common/soh_win_guids.h"
#include "soh_tsf_display_attr.h"

extern HINSTANCE g_soh_dll_instance;
extern void SohDllAddRef();
extern void SohDllRelease();

namespace soh::win {

namespace {

std::atomic<uint64_t> g_next_session_seq{1u};

uint64_t AllocateSessionId() {
    uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
    uint64_t seq = g_next_session_seq.fetch_add(1u, std::memory_order_relaxed);
    return (pid << 32) | (seq & 0xFFFFFFFFu);
}

} /* namespace */

SohTextService::SohTextService() : session_id_(AllocateSessionId()) {
    SohDllAddRef();
}

SohTextService::~SohTextService() {
    set_composition(nullptr);
    UninitNotifyWindow();
    UninitLangBar();
    if (thread_mgr_) {
        thread_mgr_->Release();
        thread_mgr_ = nullptr;
    }
}

STDMETHODIMP SohTextService::QueryInterface(REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) ||
        IsEqualIID(riid, IID_ITfTextInputProcessor) ||
        IsEqualIID(riid, IID_ITfTextInputProcessorEx)) {
        *ppv = static_cast<ITfTextInputProcessorEx *>(this);
    } else if (IsEqualIID(riid, IID_ITfThreadMgrEventSink)) {
        *ppv = static_cast<ITfThreadMgrEventSink *>(this);
    } else if (IsEqualIID(riid, IID_ITfKeyEventSink)) {
        *ppv = static_cast<ITfKeyEventSink *>(this);
    } else if (IsEqualIID(riid, IID_ITfCompositionSink)) {
        *ppv = static_cast<ITfCompositionSink *>(this);
    } else if (IsEqualIID(riid, IID_ITfDisplayAttributeProvider)) {
        *ppv = static_cast<ITfDisplayAttributeProvider *>(this);
    } else {
        return E_NOINTERFACE;
    }
    AddRef();
    return S_OK;
}

STDMETHODIMP_(ULONG) SohTextService::AddRef() {
    return static_cast<ULONG>(ref_.fetch_add(1, std::memory_order_relaxed) + 1);
}

STDMETHODIMP_(ULONG) SohTextService::Release() {
    LONG r = ref_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 0) {
        delete this;
        SohDllRelease();
    }
    return static_cast<ULONG>(r);
}

STDMETHODIMP SohTextService::Activate(ITfThreadMgr *ptim, TfClientId tid) {
    return ActivateEx(ptim, tid, 0u);
}

STDMETHODIMP SohTextService::ActivateEx(ITfThreadMgr *ptim, TfClientId tid, DWORD dwFlags) {
    if (!ptim) return E_INVALIDARG;
    thread_mgr_ = ptim;
    thread_mgr_->AddRef();
    client_id_ = tid;
    activate_flags_ = dwFlags;

    ITfSource *src = nullptr;
    if (SUCCEEDED(thread_mgr_->QueryInterface(IID_ITfSource, reinterpret_cast<void **>(&src))) &&
        src) {
        src->AdviseSink(IID_ITfThreadMgrEventSink,
                        static_cast<ITfThreadMgrEventSink *>(this),
                        &thread_mgr_sink_cookie_);
        src->Release();
    }

    ITfKeystrokeMgr *km = nullptr;
    if (SUCCEEDED(thread_mgr_->QueryInterface(IID_ITfKeystrokeMgr,
                                              reinterpret_cast<void **>(&km))) &&
        km) {
        km->AdviseKeyEventSink(client_id_, static_cast<ITfKeyEventSink *>(this), TRUE);
        km->Release();
    }

    InitDisplayAttributeAtoms();
    InitNotifyWindow();
    InitLangBar();
    /* Non-blocking warm-up of per-user soh-server.exe (skipped in AppContainer
     * and secure-mode desktop) so the first keystroke never absorbs startup. */
    if ((dwFlags & TF_TMAE_SECUREMODE) == 0u) {
        pipe_.WarmUpServer();
    }
    return S_OK;
}

STDMETHODIMP SohTextService::Deactivate() {
    if (thread_mgr_) {
        ITfDocumentMgr *focus_doc = nullptr;
        if (SUCCEEDED(thread_mgr_->GetFocus(&focus_doc)) && focus_doc) {
            CommitActiveContext(focus_doc);
            focus_doc->Release();
        }
    }

    if (pipe_.is_connected()) {
        IpcRequest close_req{};
        close_req.op = IpcOp::CloseSession;
        close_req.session_id = session_id_;
        IpcResponse close_resp{};
        pipe_.Call(close_req, &close_resp, 50u, /*allow_launch=*/false);
    }
    pipe_.Close();

    set_composition(nullptr);
    UninitLangBar();
    UninitNotifyWindow();

    if (thread_mgr_) {
        ITfKeystrokeMgr *km = nullptr;
        if (SUCCEEDED(thread_mgr_->QueryInterface(IID_ITfKeystrokeMgr,
                                                  reinterpret_cast<void **>(&km))) &&
            km) {
            km->UnadviseKeyEventSink(client_id_);
            km->Release();
        }
        if (thread_mgr_sink_cookie_ != TF_INVALID_COOKIE) {
            ITfSource *src = nullptr;
            if (SUCCEEDED(thread_mgr_->QueryInterface(IID_ITfSource,
                                                      reinterpret_cast<void **>(&src))) &&
                src) {
                src->UnadviseSink(thread_mgr_sink_cookie_);
                src->Release();
            }
            thread_mgr_sink_cookie_ = TF_INVALID_COOKIE;
        }
        thread_mgr_->Release();
        thread_mgr_ = nullptr;
    }

    client_id_ = TF_CLIENTID_NULL;
    cached_state_ = SOH_STATE_IDLE;
    cached_candidates_visible_ = false;
    cached_secure_ = false;
    return S_OK;
}

void SohTextService::InitDisplayAttributeAtoms() {
    ITfCategoryMgr *cat = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_ITfCategoryMgr, reinterpret_cast<void **>(&cat))) &&
        cat) {
        cat->RegisterGUID(GUID_SohDisplayAttrInput, &atom_input_);
        cat->RegisterGUID(GUID_SohDisplayAttrTargetConverted, &atom_target_converted_);
        cat->RegisterGUID(GUID_SohDisplayAttrConverted, &atom_converted_);
        cat->Release();
    }
}

void SohTextService::InitLangBar() {
    if (!thread_mgr_) return;
    ITfLangBarItemMgr *mgr = nullptr;
    if (SUCCEEDED(thread_mgr_->QueryInterface(IID_ITfLangBarItemMgr,
                                              reinterpret_cast<void **>(&mgr))) &&
        mgr) {
        langbar_item_ = new (std::nothrow) SohLangBarItem([this]() { ToggleModeFromUi(); });
        if (langbar_item_) {
            if (FAILED(mgr->AddItem(langbar_item_))) {
                langbar_item_->Release();
                langbar_item_ = nullptr;
            }
        }
        mgr->Release();
    }
}

void SohTextService::UninitLangBar() {
    if (!langbar_item_) return;
    langbar_item_->Detach();
    if (thread_mgr_) {
        ITfLangBarItemMgr *mgr = nullptr;
        if (SUCCEEDED(thread_mgr_->QueryInterface(IID_ITfLangBarItemMgr,
                                                  reinterpret_cast<void **>(&mgr))) &&
            mgr) {
            mgr->RemoveItem(langbar_item_);
            mgr->Release();
        }
    }
    langbar_item_->Release();
    langbar_item_ = nullptr;
}

void SohTextService::InitNotifyWindow() {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = &SohTextService::NotifyWndProc;
    wc.hInstance = g_soh_dll_instance;
    wc.lpszClassName = L"SohTsfNotifyMessageWindow";
    RegisterClassExW(&wc);

    notify_hwnd_ = CreateWindowExW(
        0, wc.lpszClassName, L"", 0, 0, 0, 0, 0,
        HWND_MESSAGE, nullptr, g_soh_dll_instance, this);
    if (notify_hwnd_) {
        ChangeWindowMessageFilterEx(notify_hwnd_, kWmSohCandidateClick, MSGFLT_ALLOW, nullptr);
    }
}

void SohTextService::UninitNotifyWindow() {
    if (notify_hwnd_) {
        DestroyWindow(notify_hwnd_);
        notify_hwnd_ = nullptr;
    }
}

LRESULT CALLBACK SohTextService::NotifyWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    SohTextService *self = nullptr;
    if (msg == WM_NCCREATE) {
        auto *cs = reinterpret_cast<CREATESTRUCTW *>(lParam);
        self = static_cast<SohTextService *>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<SohTextService *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self && msg == kWmSohCandidateClick) {
        self->HandleCandidateClick(static_cast<uint32_t>(wParam),
                                   static_cast<uint64_t>(lParam));
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

STDMETHODIMP SohTextService::OnInitDocumentMgr(ITfDocumentMgr *) { return S_OK; }
STDMETHODIMP SohTextService::OnUninitDocumentMgr(ITfDocumentMgr *) { return S_OK; }
STDMETHODIMP SohTextService::OnPushContext(ITfContext *) { return S_OK; }
STDMETHODIMP SohTextService::OnPopContext(ITfContext *) { return S_OK; }

STDMETHODIMP SohTextService::OnSetFocus(ITfDocumentMgr *pdimFocus,
                                        ITfDocumentMgr *pdimPrevFocus) {
    if (pdimPrevFocus) {
        CommitActiveContext(pdimPrevFocus);
    }
    ++scope_counter_;
    bool sec = false;
    bool know_secure = false;
    if (pdimFocus) {
        ITfContext *ctx = nullptr;
        if (SUCCEEDED(pdimFocus->GetTop(&ctx)) && ctx) {
            sec = IsSecureField(DetectSecureFlags(ctx));
            know_secure = true;
            ctx->Release();
        }
    } else if (cached_secure_) {
        /* Focus left to null document manager: clear secure state if previously secure. */
        sec = false;
        know_secure = true;
    }

    if (pipe_.is_connected() || (know_secure && sec != cached_secure_)) {
        IpcRequest req{};
        req.op = IpcOp::FocusChanged;
        req.session_id = session_id_;
        req.scope_id = scope_counter_;
        req.notify_hwnd = reinterpret_cast<uintptr_t>(notify_hwnd_);
        if (know_secure) {
            req.has_secure = true;
            req.secure = sec;
        }
        IpcResponse resp{};
        if (pipe_.Call(req, &resp, 50u, /*allow_launch=*/false)) {
            if (know_secure) {
                cached_secure_ = sec;
            }
            cached_state_ = resp.state;
            cached_mode_ = resp.input_mode;
            cached_candidates_visible_ = false;
        }
    }
    return S_OK;
}

STDMETHODIMP SohTextService::EnumDisplayAttributeInfo(IEnumTfDisplayAttributeInfo **ppEnum) {
    if (!ppEnum) return E_INVALIDARG;
    *ppEnum = new (std::nothrow) SohEnumDisplayAttributeInfo();
    return *ppEnum ? S_OK : E_OUTOFMEMORY;
}

STDMETHODIMP SohTextService::GetDisplayAttributeInfo(REFGUID guid,
                                                     ITfDisplayAttributeInfo **ppInfo) {
    if (!ppInfo) return E_INVALIDARG;
    *ppInfo = nullptr;
    if (IsEqualGUID(guid, GUID_SohDisplayAttrInput)) {
        *ppInfo = new (std::nothrow) SohDisplayAttributeInfo(
            GUID_SohDisplayAttrInput, L"Soh Composing",
            SohDisplayAttributeInfo::InputAttr());
    } else if (IsEqualGUID(guid, GUID_SohDisplayAttrTargetConverted)) {
        *ppInfo = new (std::nothrow) SohDisplayAttributeInfo(
            GUID_SohDisplayAttrTargetConverted, L"Soh Focused Segment",
            SohDisplayAttributeInfo::TargetConvertedAttr());
    } else if (IsEqualGUID(guid, GUID_SohDisplayAttrConverted)) {
        *ppInfo = new (std::nothrow) SohDisplayAttributeInfo(
            GUID_SohDisplayAttrConverted, L"Soh Segment",
            SohDisplayAttributeInfo::ConvertedAttr());
    } else {
        return E_INVALIDARG;
    }
    return *ppInfo ? S_OK : E_OUTOFMEMORY;
}

} /* namespace soh::win */
