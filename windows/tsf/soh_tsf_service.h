/*
 * soh_tsf_service.h — Thin in-process Windows TSF Text Input Processor (TIP).
 *
 * Implements ITfTextInputProcessorEx, ITfThreadMgrEventSink, ITfKeyEventSink,
 * ITfCompositionSink, and ITfDisplayAttributeProvider, delegating all conversion
 * and LM scoring to per-user `soh-server.exe` over Named Pipe IPC.
 */
#pragma once
#ifndef SOH_TSF_SERVICE_H
#define SOH_TSF_SERVICE_H

#include <windows.h>
#include <msctf.h>

#include <atomic>
#include <cstdint>
#include <string>

#include "soh_core.h"
#include "../common/soh_win_ipc.h"
#include "../common/soh_win_logic.h"
#include "soh_tsf_langbar.h"

namespace soh::win {

/* Shared CRTP COM boilerplate for synchronous/asynchronous ITfEditSession helpers
 * across `soh_tsf_composition.cpp` and `soh_tsf_context.cpp`. Preserves the exact
 * 4-entry `ITfEditSession` COM vtable layout (`QueryInterface`, `AddRef`, `Release`,
 * `DoEditSession`) with zero extra virtual slots. */
template <typename Derived>
class TfEditSessionBase : public ITfEditSession {
public:
    STDMETHODIMP QueryInterface(REFIID riid, void **ppv) override {
        if (!ppv) return E_INVALIDARG;
        *ppv = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfEditSession)) {
            *ppv = static_cast<ITfEditSession *>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override {
        return static_cast<ULONG>(ref_.fetch_add(1, std::memory_order_relaxed) + 1);
    }
    STDMETHODIMP_(ULONG) Release() override {
        LONG r = ref_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (r == 0) delete static_cast<Derived *>(this);
        return static_cast<ULONG>(r);
    }

protected:
    ~TfEditSessionBase() = default;

private:
    std::atomic<LONG> ref_{1};
};

class SohTextService final : public ITfTextInputProcessorEx,
                             public ITfThreadMgrEventSink,
                             public ITfKeyEventSink,
                             public ITfCompositionSink,
                             public ITfDisplayAttributeProvider {
public:
    SohTextService();

    /* IUnknown */
    STDMETHODIMP QueryInterface(REFIID riid, void **ppv) override;
    STDMETHODIMP_(ULONG) AddRef() override;
    STDMETHODIMP_(ULONG) Release() override;

    /* ITfTextInputProcessor */
    STDMETHODIMP Activate(ITfThreadMgr *ptim, TfClientId tid) override;
    STDMETHODIMP Deactivate() override;

    /* ITfTextInputProcessorEx */
    STDMETHODIMP ActivateEx(ITfThreadMgr *ptim, TfClientId tid, DWORD dwFlags) override;

    /* ITfThreadMgrEventSink */
    STDMETHODIMP OnInitDocumentMgr(ITfDocumentMgr *pdim) override;
    STDMETHODIMP OnUninitDocumentMgr(ITfDocumentMgr *pdim) override;
    STDMETHODIMP OnSetFocus(ITfDocumentMgr *pdimFocus, ITfDocumentMgr *pdimPrevFocus) override;
    STDMETHODIMP OnPushContext(ITfContext *pic) override;
    STDMETHODIMP OnPopContext(ITfContext *pic) override;

    /* ITfKeyEventSink (soh_tsf_keyevent.cpp) */
    STDMETHODIMP OnSetFocus(BOOL fForeground) override;
    STDMETHODIMP OnTestKeyDown(ITfContext *pic, WPARAM wParam, LPARAM lParam, BOOL *pfEaten) override;
    STDMETHODIMP OnTestKeyUp(ITfContext *pic, WPARAM wParam, LPARAM lParam, BOOL *pfEaten) override;
    STDMETHODIMP OnKeyDown(ITfContext *pic, WPARAM wParam, LPARAM lParam, BOOL *pfEaten) override;
    STDMETHODIMP OnKeyUp(ITfContext *pic, WPARAM wParam, LPARAM lParam, BOOL *pfEaten) override;
    STDMETHODIMP OnPreservedKey(ITfContext *pic, REFGUID rguid, BOOL *pfEaten) override;

    /* ITfCompositionSink (soh_tsf_composition.cpp) */
    STDMETHODIMP OnCompositionTerminated(TfEditCookie ecWrite, ITfComposition *pComposition) override;

    /* ITfDisplayAttributeProvider */
    STDMETHODIMP EnumDisplayAttributeInfo(IEnumTfDisplayAttributeInfo **ppEnum) override;
    STDMETHODIMP GetDisplayAttributeInfo(REFGUID guid, ITfDisplayAttributeInfo **ppInfo) override;

    /* Internal helpers used by synchronous ITfEditSession implementations. */
    ITfComposition *composition() const { return composition_; }
    void set_composition(ITfComposition *comp);
    TfGuidAtom atom_input() const { return atom_input_; }
    TfGuidAtom atom_target_converted() const { return atom_target_converted_; }
    TfGuidAtom atom_converted() const { return atom_converted_; }

private:
    ~SohTextService();

    void InitDisplayAttributeAtoms();
    void InitLangBar();
    void UninitLangBar();
    void InitNotifyWindow();
    void UninitNotifyWindow();
    void ToggleModeFromUi();
    void HandleCandidateClick(uint32_t abs_index, uint64_t list_id);

    uint32_t DetectSecureFlags(ITfContext *pic) const;
    bool DecodeKeyEvent(WPARAM wParam, LPARAM lParam, uint32_t *out_mods, uint32_t *out_scalar) const;
    bool ReadContextAndCaret(ITfContext *pic, bool read_context, std::string *out_ctx, IpcRect *out_rect, bool *has_rect);
    void ApplyResponse(ITfContext *pic, const IpcResponse &resp);
    void FinalizeComposition(ITfContext *pic);
    void CommitActiveContext(ITfDocumentMgr *doc_mgr);

    static LRESULT CALLBACK NotifyWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

    std::atomic<LONG> ref_{1};
    ITfThreadMgr *thread_mgr_ = nullptr;
    TfClientId client_id_ = TF_CLIENTID_NULL;
    DWORD activate_flags_ = 0u;
    DWORD thread_mgr_sink_cookie_ = TF_INVALID_COOKIE;

    ITfComposition *composition_ = nullptr;
    SohLangBarItem *langbar_item_ = nullptr;
    HWND notify_hwnd_ = nullptr;

    TfGuidAtom atom_input_ = TF_INVALID_GUIDATOM;
    TfGuidAtom atom_target_converted_ = TF_INVALID_GUIDATOM;
    TfGuidAtom atom_converted_ = TF_INVALID_GUIDATOM;

    uint64_t session_id_ = 0u;
    uint64_t scope_counter_ = 1u;
    PipeClient pipe_;

    uint32_t cached_state_ = SOH_STATE_IDLE;
    uint32_t cached_mode_ = SOH_INPUT_MODE_HIRAGANA;
    bool cached_candidates_visible_ = false;
    bool cached_secure_ = false;
};

} /* namespace soh::win */

#endif /* SOH_TSF_SERVICE_H */
