/*
 * soh_tsf_langbar.h — Taskbar / Language Bar mode indicator (`あ` / `A`) for Soh TSF.
 */
#ifndef SOH_TSF_LANGBAR_H
#define SOH_TSF_LANGBAR_H

#include <windows.h>
#include <ctfutb.h>
#include <msctf.h>

#include <atomic>
#include <cstdint>
#include <functional>

#include "soh_core.h"

namespace soh::win {

class SohLangBarItem final : public ITfLangBarItemButton, public ITfSource {
public:
    explicit SohLangBarItem(std::function<void()> on_toggle);

    /* IUnknown */
    STDMETHODIMP QueryInterface(REFIID riid, void **ppv) override;
    STDMETHODIMP_(ULONG) AddRef() override;
    STDMETHODIMP_(ULONG) Release() override;

    /* ITfLangBarItem */
    STDMETHODIMP GetInfo(TF_LANGBARITEMINFO *pInfo) override;
    STDMETHODIMP GetStatus(DWORD *pdwStatus) override;
    STDMETHODIMP Show(BOOL fShow) override;
    STDMETHODIMP GetTooltipString(BSTR *pbstrToolTip) override;

    /* ITfLangBarItemButton */
    STDMETHODIMP OnClick(TfLBIClick click, POINT pt, const RECT *prcArea) override;
    STDMETHODIMP InitMenu(ITfMenu *pMenu) override;
    STDMETHODIMP OnMenuSelect(UINT wID) override;
    STDMETHODIMP GetIcon(HICON *phIcon) override;
    STDMETHODIMP GetText(BSTR *pbstrText) override;

    /* ITfSource */
    STDMETHODIMP AdviseSink(REFIID riid, IUnknown *punk, DWORD *pdwCookie) override;
    STDMETHODIMP UnadviseSink(DWORD dwCookie) override;

    void UpdateMode(uint32_t input_mode);
    void Detach();

private:
    ~SohLangBarItem();

    std::atomic<LONG> ref_{1};
    std::function<void()> on_toggle_;
    ITfLangBarItemSink *sink_ = nullptr;
    uint32_t input_mode_ = SOH_INPUT_MODE_HIRAGANA;
    DWORD status_ = 0u;
};

} /* namespace soh::win */

#endif /* SOH_TSF_LANGBAR_H */
