/*
 * soh_tsf_display_attr.cpp — Composition and conversion underline styles for Soh TSF.
 */
#include "soh_tsf_display_attr.h"

#include <oleauto.h>

#include <new>

#include "../common/soh_win_guids.h"

extern void SohDllAddRef();
extern void SohDllRelease();

namespace soh::win {

TF_DISPLAYATTRIBUTE SohDisplayAttributeInfo::InputAttr() {
    TF_DISPLAYATTRIBUTE da{};
    da.crText.type = TF_CT_NONE;
    da.crBk.type = TF_CT_NONE;
    da.lsStyle = TF_LS_DOT;
    da.fBoldLine = FALSE;
    da.crLine.type = TF_CT_NONE;
    da.bAttr = TF_ATTR_INPUT;
    return da;
}

TF_DISPLAYATTRIBUTE SohDisplayAttributeInfo::TargetConvertedAttr() {
    TF_DISPLAYATTRIBUTE da{};
    da.crText.type = TF_CT_NONE;
    da.crBk.type = TF_CT_NONE;
    da.lsStyle = TF_LS_SOLID;
    da.fBoldLine = TRUE;
    da.crLine.type = TF_CT_NONE;
    da.bAttr = TF_ATTR_TARGET_CONVERTED;
    return da;
}

TF_DISPLAYATTRIBUTE SohDisplayAttributeInfo::ConvertedAttr() {
    TF_DISPLAYATTRIBUTE da{};
    da.crText.type = TF_CT_NONE;
    da.crBk.type = TF_CT_NONE;
    da.lsStyle = TF_LS_SOLID;
    da.fBoldLine = FALSE;
    da.crLine.type = TF_CT_NONE;
    da.bAttr = TF_ATTR_CONVERTED;
    return da;
}

SohDisplayAttributeInfo::SohDisplayAttributeInfo(const GUID &guid,
                                                 const wchar_t *desc,
                                                 const TF_DISPLAYATTRIBUTE &attr)
    : guid_(guid), desc_(desc), default_attr_(attr), current_attr_(attr) {
    SohDllAddRef();
}

STDMETHODIMP SohDisplayAttributeInfo::QueryInterface(REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfDisplayAttributeInfo)) {
        *ppv = static_cast<ITfDisplayAttributeInfo *>(this);
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDMETHODIMP_(ULONG) SohDisplayAttributeInfo::AddRef() {
    return static_cast<ULONG>(ref_.fetch_add(1, std::memory_order_relaxed) + 1);
}

STDMETHODIMP_(ULONG) SohDisplayAttributeInfo::Release() {
    LONG r = ref_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 0) {
        delete this;
        SohDllRelease();
    }
    return static_cast<ULONG>(r);
}

STDMETHODIMP SohDisplayAttributeInfo::GetGUID(GUID *pguid) {
    if (!pguid) return E_INVALIDARG;
    *pguid = guid_;
    return S_OK;
}

STDMETHODIMP SohDisplayAttributeInfo::GetDescription(BSTR *pbstrDesc) {
    if (!pbstrDesc) return E_INVALIDARG;
    *pbstrDesc = SysAllocString(desc_);
    return *pbstrDesc ? S_OK : E_OUTOFMEMORY;
}

STDMETHODIMP SohDisplayAttributeInfo::GetAttributeInfo(TF_DISPLAYATTRIBUTE *pda) {
    if (!pda) return E_INVALIDARG;
    *pda = current_attr_;
    return S_OK;
}

STDMETHODIMP SohDisplayAttributeInfo::SetAttributeInfo(const TF_DISPLAYATTRIBUTE *pda) {
    if (!pda) return E_INVALIDARG;
    current_attr_ = *pda;
    return S_OK;
}

STDMETHODIMP SohDisplayAttributeInfo::Reset() {
    current_attr_ = default_attr_;
    return S_OK;
}

SohEnumDisplayAttributeInfo::SohEnumDisplayAttributeInfo() { SohDllAddRef(); }

STDMETHODIMP SohEnumDisplayAttributeInfo::QueryInterface(REFIID riid, void **ppv) {
    if (!ppv) return E_INVALIDARG;
    *ppv = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_IEnumTfDisplayAttributeInfo)) {
        *ppv = static_cast<IEnumTfDisplayAttributeInfo *>(this);
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDMETHODIMP_(ULONG) SohEnumDisplayAttributeInfo::AddRef() {
    return static_cast<ULONG>(ref_.fetch_add(1, std::memory_order_relaxed) + 1);
}

STDMETHODIMP_(ULONG) SohEnumDisplayAttributeInfo::Release() {
    LONG r = ref_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 0) {
        delete this;
        SohDllRelease();
    }
    return static_cast<ULONG>(r);
}

STDMETHODIMP SohEnumDisplayAttributeInfo::Clone(IEnumTfDisplayAttributeInfo **ppEnum) {
    if (!ppEnum) return E_INVALIDARG;
    auto *clone = new (std::nothrow) SohEnumDisplayAttributeInfo();
    if (!clone) return E_OUTOFMEMORY;
    clone->index_ = index_;
    *ppEnum = clone;
    return S_OK;
}

STDMETHODIMP SohEnumDisplayAttributeInfo::Next(ULONG ulCount,
                                               ITfDisplayAttributeInfo **rgInfo,
                                               ULONG *pcFetched) {
    if (pcFetched) *pcFetched = 0;
    if (ulCount == 0) return S_OK;
    if (!rgInfo) return E_INVALIDARG;

    ULONG fetched = 0;
    while (fetched < ulCount && index_ < 3u) {
        ITfDisplayAttributeInfo *item = nullptr;
        switch (index_) {
            case 0u:
                item = new (std::nothrow) SohDisplayAttributeInfo(
                    GUID_SohDisplayAttrInput, L"Soh Composing",
                    SohDisplayAttributeInfo::InputAttr());
                break;
            case 1u:
                item = new (std::nothrow) SohDisplayAttributeInfo(
                    GUID_SohDisplayAttrTargetConverted, L"Soh Focused Segment",
                    SohDisplayAttributeInfo::TargetConvertedAttr());
                break;
            case 2u:
                item = new (std::nothrow) SohDisplayAttributeInfo(
                    GUID_SohDisplayAttrConverted, L"Soh Segment",
                    SohDisplayAttributeInfo::ConvertedAttr());
                break;
            default:
                break;
        }
        if (!item) return E_OUTOFMEMORY;
        rgInfo[fetched++] = item;
        ++index_;
    }
    if (pcFetched) *pcFetched = fetched;
    return (fetched == ulCount) ? S_OK : S_FALSE;
}

STDMETHODIMP SohEnumDisplayAttributeInfo::Reset() {
    index_ = 0u;
    return S_OK;
}

STDMETHODIMP SohEnumDisplayAttributeInfo::Skip(ULONG ulCount) {
    index_ = (index_ + ulCount > 3u) ? 3u : (index_ + ulCount);
    return (index_ < 3u) ? S_OK : S_FALSE;
}

} /* namespace soh::win */
