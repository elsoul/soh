/*
 * soh_tsf_display_attr.h — TSF display attributes (composition underlines).
 */
#ifndef SOH_TSF_DISPLAY_ATTR_H
#define SOH_TSF_DISPLAY_ATTR_H

#include <windows.h>
#include <msctf.h>

#include <atomic>

namespace soh::win {

class SohDisplayAttributeInfo final : public ITfDisplayAttributeInfo {
public:
    SohDisplayAttributeInfo(const GUID &guid,
                            const wchar_t *desc,
                            const TF_DISPLAYATTRIBUTE &attr);

    /* IUnknown */
    STDMETHODIMP QueryInterface(REFIID riid, void **ppv) override;
    STDMETHODIMP_(ULONG) AddRef() override;
    STDMETHODIMP_(ULONG) Release() override;

    /* ITfDisplayAttributeInfo */
    STDMETHODIMP GetGUID(GUID *pguid) override;
    STDMETHODIMP GetDescription(BSTR *pbstrDesc) override;
    STDMETHODIMP GetAttributeInfo(TF_DISPLAYATTRIBUTE *pda) override;
    STDMETHODIMP SetAttributeInfo(const TF_DISPLAYATTRIBUTE *pda) override;
    STDMETHODIMP Reset() override;

    static TF_DISPLAYATTRIBUTE InputAttr();
    static TF_DISPLAYATTRIBUTE TargetConvertedAttr();
    static TF_DISPLAYATTRIBUTE ConvertedAttr();

private:
    ~SohDisplayAttributeInfo() = default;

    std::atomic<LONG> ref_{1};
    GUID guid_;
    const wchar_t *desc_;
    TF_DISPLAYATTRIBUTE default_attr_;
    TF_DISPLAYATTRIBUTE current_attr_;
};

class SohEnumDisplayAttributeInfo final : public IEnumTfDisplayAttributeInfo {
public:
    SohEnumDisplayAttributeInfo();

    /* IUnknown */
    STDMETHODIMP QueryInterface(REFIID riid, void **ppv) override;
    STDMETHODIMP_(ULONG) AddRef() override;
    STDMETHODIMP_(ULONG) Release() override;

    /* IEnumTfDisplayAttributeInfo */
    STDMETHODIMP Clone(IEnumTfDisplayAttributeInfo **ppEnum) override;
    STDMETHODIMP Next(ULONG ulCount, ITfDisplayAttributeInfo **rgInfo, ULONG *pcFetched) override;
    STDMETHODIMP Reset() override;
    STDMETHODIMP Skip(ULONG ulCount) override;

private:
    ~SohEnumDisplayAttributeInfo() = default;

    std::atomic<LONG> ref_{1};
    ULONG index_ = 0u;
};

} /* namespace soh::win */

#endif /* SOH_TSF_DISPLAY_ATTR_H */
