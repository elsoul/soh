/*
 * soh_tsf_langbar.cpp — Taskbar IME indicator (`あ` / `A`) with official Soh icon.
 */
#include "soh_tsf_langbar.h"

#include <oleauto.h>
#include <olectl.h>

#include "../common/soh_win_guids.h"

extern HINSTANCE g_soh_dll_instance;
extern void SohDllAddRef();
extern void SohDllRelease();

namespace soh::win {

namespace {
constexpr DWORD kLangBarSinkCookie = 0x534F4831u;
}

SohLangBarItem::SohLangBarItem(std::function<void()> on_toggle)
    : on_toggle_(std::move(on_toggle)) {
    SohDllAddRef();
}

SohLangBarItem::~SohLangBarItem() {
    if (sink_) {
        sink_->Release();
        sink_ = nullptr;
    }
}

void SohLangBarItem::Detach() {
    on_toggle_ = nullptr;
    if (sink_) {
        sink_->Release();
        sink_ = nullptr;
    }
}

void SohLangBarItem::UpdateMode(uint32_t input_mode) {
    if (input_mode_ == input_mode) return;
    input_mode_ = input_mode;
    if (sink_) {
        sink_->OnUpdate(TF_LBI_TEXT | TF_LBI_ICON | TF_LBI_TOOLTIP);
    }
}

STDMETHODIMP SohLangBarItem::QueryInterface(REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfLangBarItem) ||
        IsEqualIID(riid, IID_ITfLangBarItemButton)) {
        *ppv = static_cast<ITfLangBarItemButton *>(this);
        AddRef();
        return S_OK;
    }
    if (IsEqualIID(riid, IID_ITfSource)) {
        *ppv = static_cast<ITfSource *>(this);
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDMETHODIMP_(ULONG) SohLangBarItem::AddRef() {
    return static_cast<ULONG>(ref_.fetch_add(1, std::memory_order_relaxed) + 1);
}

STDMETHODIMP_(ULONG) SohLangBarItem::Release() {
    LONG r = ref_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 0) {
        delete this;
        SohDllRelease();
    }
    return static_cast<ULONG>(r);
}

STDMETHODIMP SohLangBarItem::GetInfo(TF_LANGBARITEMINFO *pInfo) {
    if (!pInfo) return E_INVALIDARG;
    ZeroMemory(pInfo, sizeof(*pInfo));
    pInfo->clsidService = CLSID_SohTextService;
    pInfo->guidItem = GUID_SohLangBarItem;
    pInfo->dwStyle = TF_LBI_STYLE_BTN_BUTTON | TF_LBI_STYLE_SHOWNINTRAY;
    pInfo->ulSort = 0;
    lstrcpynW(pInfo->szDescription, L"Soh Input Mode", ARRAYSIZE(pInfo->szDescription));
    return S_OK;
}

STDMETHODIMP SohLangBarItem::GetStatus(DWORD *pdwStatus) {
    if (!pdwStatus) return E_INVALIDARG;
    *pdwStatus = status_;
    return S_OK;
}

STDMETHODIMP SohLangBarItem::Show(BOOL fShow) {
    if (fShow) {
        status_ &= ~TF_LBI_STATUS_HIDDEN;
    } else {
        status_ |= TF_LBI_STATUS_HIDDEN;
    }
    if (sink_) sink_->OnUpdate(TF_LBI_STATUS);
    return S_OK;
}

STDMETHODIMP SohLangBarItem::GetTooltipString(BSTR *pbstrToolTip) {
    if (!pbstrToolTip) return E_INVALIDARG;
    const wchar_t *tip = (input_mode_ == SOH_INPUT_MODE_HIRAGANA)
                             ? L"Soh — ひらがな (クリックで英数切替)"
                             : L"Soh — 直接入力 (クリックでひらがな切替)";
    *pbstrToolTip = SysAllocString(tip);
    return *pbstrToolTip ? S_OK : E_OUTOFMEMORY;
}

STDMETHODIMP SohLangBarItem::OnClick(TfLBIClick click, POINT, const RECT *) {
    if (click == TF_LBI_CLK_LEFT && on_toggle_) {
        on_toggle_();
    }
    return S_OK;
}

STDMETHODIMP SohLangBarItem::InitMenu(ITfMenu *) { return S_OK; }
STDMETHODIMP SohLangBarItem::OnMenuSelect(UINT) { return S_OK; }

STDMETHODIMP SohLangBarItem::GetIcon(HICON *phIcon) {
    if (!phIcon) return E_INVALIDARG;
    *phIcon = static_cast<HICON>(LoadImageW(
        g_soh_dll_instance, MAKEINTRESOURCEW(1), IMAGE_ICON, 16, 16, LR_DEFAULTCOLOR));
    return *phIcon ? S_OK : E_FAIL;
}

STDMETHODIMP SohLangBarItem::GetText(BSTR *pbstrText) {
    if (!pbstrText) return E_INVALIDARG;
    const wchar_t *label = (input_mode_ == SOH_INPUT_MODE_HIRAGANA) ? L"あ" : L"A";
    *pbstrText = SysAllocString(label);
    return *pbstrText ? S_OK : E_OUTOFMEMORY;
}

STDMETHODIMP SohLangBarItem::AdviseSink(REFIID riid, IUnknown *punk, DWORD *pdwCookie) {
    if (!punk || !pdwCookie) return E_INVALIDARG;
    if (!IsEqualIID(riid, IID_ITfLangBarItemSink)) return CONNECT_E_CANNOTCONNECT;
    if (sink_) return CONNECT_E_ADVISELIMIT;
    if (FAILED(punk->QueryInterface(IID_ITfLangBarItemSink, reinterpret_cast<void **>(&sink_)))) {
        return E_NOINTERFACE;
    }
    *pdwCookie = kLangBarSinkCookie;
    return S_OK;
}

STDMETHODIMP SohLangBarItem::UnadviseSink(DWORD dwCookie) {
    if (dwCookie != kLangBarSinkCookie || !sink_) return CONNECT_E_NOCONNECTION;
    sink_->Release();
    sink_ = nullptr;
    return S_OK;
}

} /* namespace soh::win */
