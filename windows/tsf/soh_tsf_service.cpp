/*
 * soh_tsf_service.cpp — Core Windows TSF TIP implementation for Soh.
 */
#include "soh_tsf_service.h"

#include <objbase.h>
#include <oleauto.h>
#include <inputscope.h>

#include <algorithm>
#include <cwchar>
#include <new>
#include <vector>

#include "../common/soh_win_guids.h"
#include "soh_tsf_display_attr.h"

extern HINSTANCE g_soh_dll_instance;
extern void SohDllAddRef();
extern void SohDllRelease();

namespace soh::win {

namespace {

/* Official Microsoft TSF InputScope property GUID & ITfInputScope IID defined
 * locally so soh_tsf.dll links cleanly across Windows SDK versions without
 * depending on optional uuid.lib exports. */
static const GUID kGuidPropInputScope = {
    0x1713dd5a, 0x68e7, 0x4a5b, {0x9a, 0xf6, 0x59, 0x2a, 0x59, 0x5c, 0x77, 0x8d}
};
static const IID kIidITfInputScope = {
    0xfde1eaee, 0x6924, 0x4cdf, {0x91, 0xe7, 0xda, 0x38, 0xcf, 0xf5, 0x55, 0x9d}
};

std::atomic<uint64_t> g_next_session_seq{1u};

uint64_t AllocateSessionId() {
    uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
    uint64_t seq = g_next_session_seq.fetch_add(1u, std::memory_order_relaxed);
    return (pid << 32) | (seq & 0xFFFFFFFFu);
}

/* Synchronous read-only edit session: queries GUID_PROP_INPUTSCOPE on the
 * active range and classifies password / PIN / private input scopes. */
class ReadInputScopeSession final : public ITfEditSession {
public:
    explicit ReadInputScopeSession(ITfContext *ctx)
        : ctx_(ctx) {
        ctx_->AddRef();
    }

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
        if (r == 0) delete this;
        return static_cast<ULONG>(r);
    }

    STDMETHODIMP DoEditSession(TfEditCookie ec) override {
        ITfReadOnlyProperty *prop = nullptr;
        if (FAILED(ctx_->GetAppProperty(kGuidPropInputScope, &prop)) || !prop) {
            return S_OK;
        }
        ITfRange *range = nullptr;
        TF_SELECTION sel{};
        ULONG fetched = 0;
        if (SUCCEEDED(ctx_->GetSelection(ec, TF_DEFAULT_SELECTION, 1, &sel, &fetched)) &&
            fetched == 1 && sel.range) {
            range = sel.range;
        }
        if (!range) {
            ctx_->GetStart(ec, &range);
        }
        if (range) {
            VARIANT var;
            VariantInit(&var);
            if (SUCCEEDED(prop->GetValue(ec, range, &var)) &&
                var.vt == VT_UNKNOWN && var.punkVal != nullptr) {
                ITfInputScope *input_scope = nullptr;
                if (SUCCEEDED(var.punkVal->QueryInterface(
                        kIidITfInputScope, reinterpret_cast<void **>(&input_scope))) &&
                    input_scope) {
                    InputScope *scopes = nullptr;
                    UINT count = 0u;
                    if (SUCCEEDED(input_scope->GetInputScopes(&scopes, &count)) && scopes) {
                        if (count > 0u) {
                            uint32_t stack_buf[16];
                            if (count <= ARRAYSIZE(stack_buf)) {
                                for (UINT i = 0u; i < count; ++i) {
                                    stack_buf[i] = static_cast<uint32_t>(scopes[i]);
                                }
                                flags_ |= ClassifyInputScopes(stack_buf, count);
                            } else {
                                std::vector<uint32_t> heap_buf;
                                heap_buf.reserve(count);
                                for (UINT i = 0u; i < count; ++i) {
                                    heap_buf.push_back(static_cast<uint32_t>(scopes[i]));
                                }
                                flags_ |= ClassifyInputScopes(heap_buf.data(), heap_buf.size());
                            }
                        }
                        CoTaskMemFree(scopes);
                    }
                    input_scope->Release();
                }
            }
            VariantClear(&var);
            range->Release();
        }
        prop->Release();
        return S_OK;
    }

    uint32_t flags() const { return flags_; }

private:
    ~ReadInputScopeSession() {
        if (ctx_) ctx_->Release();
    }

    std::atomic<LONG> ref_{1};
    ITfContext *ctx_;
    uint32_t flags_ = 0u;
};

/* Synchronous read-write edit session: cleanly finalizes a snapshotted TSF
 * composition (clearing underlines, placing caret at end, calling EndComposition)
 * when IPC fails open so the composition is never orphaned. */
class EndCompositionSession final : public ITfEditSession {
public:
    EndCompositionSession(SohTextService *svc, ITfContext *ctx, ITfComposition *target_comp)
        : svc_(svc), ctx_(ctx), target_comp_(target_comp) {
        svc_->AddRef();
        ctx_->AddRef();
        if (target_comp_) target_comp_->AddRef();
    }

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
        if (r == 0) delete this;
        return static_cast<ULONG>(r);
    }

    STDMETHODIMP DoEditSession(TfEditCookie ec) override {
        ITfComposition *comp = target_comp_;
        if (!comp || svc_->composition() != comp) return S_OK;

        ITfProperty *attr_prop = nullptr;
        ctx_->GetProperty(GUID_PROP_ATTRIBUTE, &attr_prop);
        ITfRange *comp_range = nullptr;
        if (SUCCEEDED(comp->GetRange(&comp_range)) && comp_range) {
            if (attr_prop) attr_prop->Clear(ec, comp_range);
            ITfRange *end_r = nullptr;
            if (SUCCEEDED(comp_range->Clone(&end_r)) && end_r) {
                end_r->Collapse(ec, TF_ANCHOR_END);
                TF_SELECTION sel{};
                sel.range = end_r;
                sel.style.ase = TF_AE_NONE;
                sel.style.fInterimChar = FALSE;
                ctx_->SetSelection(ec, 1, &sel);
                end_r->Release();
            }
            comp_range->Release();
        }
        comp->EndComposition(ec);
        if (svc_->composition() == comp) {
            svc_->set_composition(nullptr);
        }
        if (attr_prop) attr_prop->Release();
        return S_OK;
    }

private:
    ~EndCompositionSession() {
        if (target_comp_) target_comp_->Release();
        if (ctx_) ctx_->Release();
        if (svc_) svc_->Release();
    }

    std::atomic<LONG> ref_{1};
    SohTextService *svc_;
    ITfContext *ctx_;
    ITfComposition *target_comp_;
};

/* Synchronous read-only edit session: reads up to 256 UTF-16 units strictly
 * left of composition/caret (when `read_context` is true) and caret screen rect. */
class ReadContextAndCaretSession final : public ITfEditSession {
public:
    ReadContextAndCaretSession(SohTextService *svc,
                               ITfContext *ctx,
                               bool read_context)
        : svc_(svc), ctx_(ctx), read_context_(read_context) {
        svc_->AddRef();
        ctx_->AddRef();
    }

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
        if (r == 0) delete this;
        return static_cast<ULONG>(r);
    }

    STDMETHODIMP DoEditSession(TfEditCookie ec) override {
        ITfRange *anchor = nullptr;
        if (svc_->composition()) {
            svc_->composition()->GetRange(&anchor);
        }
        if (!anchor) {
            TF_SELECTION sel{};
            ULONG fetched = 0;
            if (SUCCEEDED(ctx_->GetSelection(ec, TF_DEFAULT_SELECTION, 1, &sel, &fetched)) &&
                fetched == 1 && sel.range) {
                anchor = sel.range;
            }
        }
        if (!anchor) return S_OK;

        /* 1. Caret / composition screen rectangle for candidate popup placement. */
        ITfContextView *view = nullptr;
        if (SUCCEEDED(ctx_->GetActiveView(&view)) && view) {
            RECT rc{};
            BOOL clipped = FALSE;
            if (SUCCEEDED(view->GetTextExt(ec, anchor, &rc, &clipped))) {
                rect_ = {rc.left, rc.top, rc.right, rc.bottom};
                has_rect_ = true;
            }
            view->Release();
        }

        /* 2. Bounded <= 256 UTF-16 surrounding text strictly before composition start. */
        if (read_context_) {
            ITfRange *left = nullptr;
            if (SUCCEEDED(anchor->Clone(&left)) && left) {
                left->Collapse(ec, TF_ANCHOR_START);
                LONG shifted = 0;
                if (SUCCEEDED(left->ShiftStart(ec, -static_cast<LONG>(kMaxSurroundingUtf16),
                                               &shifted, nullptr)) &&
                    shifted < 0) {
                    wchar_t buf[kMaxSurroundingUtf16 + 1] = {};
                    ULONG got = 0;
                    if (SUCCEEDED(left->GetText(ec, 0, buf, kMaxSurroundingUtf16, &got)) &&
                        got > 0) {
                        std::u16string u16(reinterpret_cast<const char16_t *>(buf), got);
                        context_utf8_ = BoundLeftContextUtf16ToUtf8(u16);
                    }
                }
                left->Release();
            }
        }

        anchor->Release();
        return S_OK;
    }

    const std::string &context_utf8() const { return context_utf8_; }
    const IpcRect &rect() const { return rect_; }
    bool has_rect() const { return has_rect_; }

private:
    ~ReadContextAndCaretSession() {
        if (ctx_) ctx_->Release();
        if (svc_) svc_->Release();
    }

    std::atomic<LONG> ref_{1};
    SohTextService *svc_;
    ITfContext *ctx_;
    bool read_context_;
    std::string context_utf8_;
    IpcRect rect_{};
    bool has_rect_ = false;
};

/* Synchronous read-write edit session: applies SohResponse commit, preedit,
 * display-attribute underlines, caret position, and refreshes focused segment rect. */
class ApplyResponseSession final : public ITfEditSession {
public:
    ApplyResponseSession(SohTextService *svc, ITfContext *ctx, const IpcResponse &resp)
        : svc_(svc), ctx_(ctx), resp_(resp) {
        svc_->AddRef();
        ctx_->AddRef();
    }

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
        if (r == 0) delete this;
        return static_cast<ULONG>(r);
    }

    STDMETHODIMP DoEditSession(TfEditCookie ec) override {
        ITfProperty *attr_prop = nullptr;
        ctx_->GetProperty(GUID_PROP_ATTRIBUTE, &attr_prop);

        auto clear_attr = [&](ITfRange *r) {
            if (attr_prop && r) attr_prop->Clear(ec, r);
        };

        auto set_attr_atom = [&](ITfRange *r, TfGuidAtom atom) {
            if (!attr_prop || !r || atom == TF_INVALID_GUIDATOM) return;
            VARIANT var;
            VariantInit(&var);
            var.vt = VT_I4;
            var.lVal = static_cast<LONG>(atom);
            attr_prop->SetValue(ec, r, &var);
        };

        auto set_caret_at_end = [&](ITfRange *r) {
            ITfRange *end_r = nullptr;
            if (SUCCEEDED(r->Clone(&end_r)) && end_r) {
                end_r->Collapse(ec, TF_ANCHOR_END);
                TF_SELECTION sel{};
                sel.range = end_r;
                sel.style.ase = TF_AE_NONE;
                sel.style.fInterimChar = FALSE;
                ctx_->SetSelection(ec, 1, &sel);
                end_r->Release();
            }
        };

        /* 1. Apply committed text first (per soh_core.h contract). */
        if (!resp_.commit_utf8.empty()) {
            std::u16string commit_u16 = Utf8ToUtf16(resp_.commit_utf8);
            const auto *w = reinterpret_cast<const wchar_t *>(commit_u16.c_str());
            const LONG wlen = static_cast<LONG>(commit_u16.size());

            if (svc_->composition()) {
                ITfRange *comp_range = nullptr;
                if (SUCCEEDED(svc_->composition()->GetRange(&comp_range)) && comp_range) {
                    clear_attr(comp_range);
                    comp_range->SetText(ec, 0, w, wlen);
                    set_caret_at_end(comp_range);
                    comp_range->Release();
                }
                svc_->composition()->EndComposition(ec);
                svc_->set_composition(nullptr);
            } else {
                ITfInsertAtSelection *ins = nullptr;
                if (SUCCEEDED(ctx_->QueryInterface(IID_ITfInsertAtSelection,
                                                   reinterpret_cast<void **>(&ins))) &&
                    ins) {
                    ITfRange *inserted = nullptr;
                    if (SUCCEEDED(ins->InsertTextAtSelection(ec, 0, w, wlen, &inserted)) &&
                        inserted) {
                        set_caret_at_end(inserted);
                        inserted->Release();
                    }
                    ins->Release();
                }
            }
        }

        /* 2. Apply preedit text & segment underlines (or clear composition if empty). */
        if (!resp_.preedit_utf8.empty()) {
            std::u16string pre_u16 = Utf8ToUtf16(resp_.preedit_utf8);
            const auto *w = reinterpret_cast<const wchar_t *>(pre_u16.c_str());
            const LONG wlen = static_cast<LONG>(pre_u16.size());

            if (!svc_->composition()) {
                ITfInsertAtSelection *ins = nullptr;
                ITfContextComposition *ctx_comp = nullptr;
                if (SUCCEEDED(ctx_->QueryInterface(IID_ITfInsertAtSelection,
                                                   reinterpret_cast<void **>(&ins))) &&
                    SUCCEEDED(ctx_->QueryInterface(IID_ITfContextComposition,
                                                   reinterpret_cast<void **>(&ctx_comp))) &&
                    ins && ctx_comp) {
                    ITfRange *start_range = nullptr;
                    if (SUCCEEDED(ins->InsertTextAtSelection(
                            ec, TF_IAS_QUERYONLY, nullptr, 0, &start_range)) &&
                        start_range) {
                        ITfComposition *comp = nullptr;
                        if (SUCCEEDED(ctx_comp->StartComposition(ec, start_range, svc_, &comp)) &&
                            comp) {
                            svc_->set_composition(comp);
                            comp->Release();
                        }
                        start_range->Release();
                    }
                }
                if (ctx_comp) ctx_comp->Release();
                if (ins) ins->Release();
            }

            if (svc_->composition()) {
                ITfRange *comp_range = nullptr;
                if (SUCCEEDED(svc_->composition()->GetRange(&comp_range)) && comp_range) {
                    comp_range->SetText(ec, 0, w, wlen);
                    clear_attr(comp_range);

                    ITfRange *focus_range = nullptr;
                    if (resp_.state == SOH_STATE_CONVERTING && !resp_.segments.empty()) {
                        for (size_t i = 0; i < resp_.segments.size(); ++i) {
                            const auto &seg = resp_.segments[i];
                            ITfRange *seg_r = nullptr;
                            if (SUCCEEDED(comp_range->Clone(&seg_r)) && seg_r) {
                                seg_r->Collapse(ec, TF_ANCHOR_START);
                                LONG sh = 0;
                                seg_r->ShiftEnd(ec, static_cast<LONG>(seg.start_utf16 + seg.len_utf16), &sh, nullptr);
                                seg_r->ShiftStart(ec, static_cast<LONG>(seg.start_utf16), &sh, nullptr);
                                const bool focused = (i == resp_.focused_segment);
                                set_attr_atom(seg_r, focused ? svc_->atom_target_converted()
                                                             : svc_->atom_converted());
                                if (focused && !focus_range) {
                                    seg_r->Clone(&focus_range);
                                }
                                seg_r->Release();
                            }
                        }
                    } else {
                        set_attr_atom(comp_range, svc_->atom_input());
                    }

                    /* Position caret inside preedit at `resp_.caret_utf16`. */
                    ITfRange *caret_r = nullptr;
                    if (SUCCEEDED(comp_range->Clone(&caret_r)) && caret_r) {
                        caret_r->Collapse(ec, TF_ANCHOR_START);
                        LONG sh = 0;
                        const LONG offset = std::min<LONG>(static_cast<LONG>(resp_.caret_utf16), wlen);
                        if (offset > 0) {
                            caret_r->ShiftEnd(ec, offset, &sh, nullptr);
                            caret_r->ShiftStart(ec, offset, &sh, nullptr);
                        }
                        TF_SELECTION sel{};
                        sel.range = caret_r;
                        sel.style.ase = TF_AE_NONE;
                        sel.style.fInterimChar = FALSE;
                        ctx_->SetSelection(ec, 1, &sel);
                        caret_r->Release();
                    }

                    /* Measure focused segment (or whole composition) screen rect. */
                    ITfContextView *view = nullptr;
                    if (SUCCEEDED(ctx_->GetActiveView(&view)) && view) {
                        RECT rc{};
                        BOOL clipped = FALSE;
                        ITfRange *target_r = focus_range ? focus_range : comp_range;
                        if (SUCCEEDED(view->GetTextExt(ec, target_r, &rc, &clipped))) {
                            caret_rect_ = {rc.left, rc.top, rc.right, rc.bottom};
                            has_caret_rect_ = true;
                        }
                        view->Release();
                    }
                    if (focus_range) focus_range->Release();
                    comp_range->Release();
                }
            }
        } else if (svc_->composition()) {
            /* Composition cleared (e.g. Escape or Backspace to empty). */
            ITfRange *comp_range = nullptr;
            if (SUCCEEDED(svc_->composition()->GetRange(&comp_range)) && comp_range) {
                clear_attr(comp_range);
                comp_range->SetText(ec, 0, L"", 0);
                set_caret_at_end(comp_range);
                comp_range->Release();
            }
            svc_->composition()->EndComposition(ec);
            svc_->set_composition(nullptr);
        }

        if (attr_prop) attr_prop->Release();
        return S_OK;
    }

    bool has_caret_rect() const { return has_caret_rect_; }
    const IpcRect &caret_rect() const { return caret_rect_; }

private:
    ~ApplyResponseSession() {
        if (ctx_) ctx_->Release();
        if (svc_) svc_->Release();
    }

    std::atomic<LONG> ref_{1};
    SohTextService *svc_;
    ITfContext *ctx_;
    IpcResponse resp_;
    IpcRect caret_rect_{};
    bool has_caret_rect_ = false;
};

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

void SohTextService::set_composition(ITfComposition *comp) {
    if (comp) comp->AddRef();
    if (composition_) composition_->Release();
    composition_ = comp;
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

void SohTextService::ToggleModeFromUi() {
    if (!thread_mgr_) return;
    ITfDocumentMgr *doc = nullptr;
    ITfContext *ctx = nullptr;
    if (SUCCEEDED(thread_mgr_->GetFocus(&doc)) && doc) {
        doc->GetTop(&ctx);
        doc->Release();
    }
    IpcRequest req{};
    req.op = IpcOp::ToggleMode;
    req.session_id = session_id_;
    req.notify_hwnd = reinterpret_cast<uintptr_t>(notify_hwnd_);
    bool sec = false;
    if (ctx) {
        sec = IsSecureField(DetectSecureFlags(ctx));
        req.has_secure = true;
        req.secure = sec;
    }
    IpcResponse resp{};
    if (pipe_.Call(req, &resp)) {
        if (ctx) {
            cached_secure_ = sec;
            ApplyResponse(ctx, resp);
        }
        cached_state_ = resp.state;
        cached_mode_ = resp.input_mode;
        cached_candidates_visible_ =
            (resp.state == SOH_STATE_CONVERTING) &&
            ((resp.flags & SOH_RESPONSE_SHOW_CANDIDATES) != 0u);
        if (langbar_item_) langbar_item_->UpdateMode(cached_mode_);
    }
    if (ctx) ctx->Release();
}

void SohTextService::HandleCandidateClick(uint32_t abs_index, uint64_t list_id) {
    if (!thread_mgr_ || cached_state_ != SOH_STATE_CONVERTING || list_id == 0u) return;
    ITfDocumentMgr *doc = nullptr;
    ITfContext *ctx = nullptr;
    if (SUCCEEDED(thread_mgr_->GetFocus(&doc)) && doc) {
        doc->GetTop(&ctx);
        doc->Release();
    }
    if (!ctx) return;

    IpcRequest req{};
    req.op = IpcOp::ChooseCandidate;
    req.session_id = session_id_;
    req.list_id = list_id;
    req.u32_arg = abs_index;
    req.notify_hwnd = reinterpret_cast<uintptr_t>(notify_hwnd_);
    IpcResponse resp{};
    if (pipe_.Call(req, &resp, 150u, /*allow_launch=*/false)) {
        if (resp.handled != 0u) {
            ApplyResponse(ctx, resp);
        }
        cached_state_ = resp.state;
        cached_mode_ = resp.input_mode;
        cached_candidates_visible_ =
            (resp.state == SOH_STATE_CONVERTING) &&
            ((resp.flags & SOH_RESPONSE_SHOW_CANDIDATES) != 0u);
    }
    ctx->Release();
}

uint32_t SohTextService::DetectSecureFlags(ITfContext *pic) const {
    uint32_t flags = 0u;
    if ((activate_flags_ & TF_TMAE_SECUREMODE) != 0u) {
        flags |= kSecureTfSecureMode;
    }
    if (pic) {
        if (client_id_ != TF_CLIENTID_NULL) {
            auto *es = new (std::nothrow) ReadInputScopeSession(pic);
            if (es) {
                HRESULT hr_sess = S_OK;
                HRESULT hr = pic->RequestEditSession(client_id_, es, TF_ES_SYNC | TF_ES_READ, &hr_sess);
                if (SUCCEEDED(hr) && SUCCEEDED(hr_sess)) {
                    flags |= es->flags();
                }
                es->Release();
            }
        }
        ITfCompartmentMgr *cm = nullptr;
        if (SUCCEEDED(pic->QueryInterface(IID_ITfCompartmentMgr,
                                          reinterpret_cast<void **>(&cm))) &&
            cm) {
            auto check_compartment = [&](REFGUID guid, uint32_t flag_bit) {
                ITfCompartment *comp = nullptr;
                if (SUCCEEDED(cm->GetCompartment(guid, &comp)) && comp) {
                    VARIANT v;
                    VariantInit(&v);
                    if (SUCCEEDED(comp->GetValue(&v)) && v.vt == VT_I4 && v.lVal != 0) {
                        flags |= flag_bit;
                    }
                    VariantClear(&v);
                    comp->Release();
                }
            };
            check_compartment(GUID_COMPARTMENT_KEYBOARD_DISABLED, kSecureKeyboardDisabled);
            check_compartment(GUID_COMPARTMENT_EMPTYCONTEXT, kSecureEmptyContext);
            cm->Release();
        }
        ITfContextView *view = nullptr;
        if (SUCCEEDED(pic->GetActiveView(&view)) && view) {
            HWND hwnd = nullptr;
            if (SUCCEEDED(view->GetWnd(&hwnd)) && hwnd) {
                LONG_PTR style = GetWindowLongPtrW(hwnd, GWL_STYLE);
                if ((style & ES_PASSWORD) != 0) {
                    flags |= kSecureEsPassword;
                }
                wchar_t cls[64] = {};
                int cls_len = GetClassNameW(hwnd, cls, ARRAYSIZE(cls));
                if (cls_len > 0 &&
                    (_wcsicmp(cls, L"Edit") == 0 ||
                     _wcsnicmp(cls, L"RichEdit", 8) == 0 ||
                     _wcsicmp(cls, L"TEdit") == 0)) {
                    DWORD_PTR pw_char = 0;
                    if (SendMessageTimeoutW(hwnd, EM_GETPASSWORDCHAR, 0, 0,
                                            SMTO_ABORTIFHUNG | SMTO_BLOCK, 20u, &pw_char) != 0 &&
                        pw_char != 0) {
                        flags |= kSecureEmPasswordChar;
                    }
                }
            }
            view->Release();
        }
    }
    return flags;
}

bool SohTextService::DecodeKeyEvent(WPARAM wParam,
                                    LPARAM lParam,
                                    uint32_t *out_mods,
                                    uint32_t *out_scalar) const {
    uint32_t mods = 0u;
    if ((GetKeyState(VK_SHIFT) & 0x8000) != 0) mods |= kWinModShift;
    if ((GetKeyState(VK_CONTROL) & 0x8000) != 0) mods |= kWinModCtrl;
    if ((GetKeyState(VK_MENU) & 0x8000) != 0) mods |= kWinModAlt;
    if (((GetKeyState(VK_LWIN) | GetKeyState(VK_RWIN)) & 0x8000) != 0) mods |= kWinModWin;
    if ((GetKeyState(VK_CAPITAL) & 0x0001) != 0) mods |= kWinModCapsLock;
    *out_mods = mods;
    *out_scalar = 0u;

    BYTE kb[256] = {};
    if (!GetKeyboardState(kb)) return true;
    /* Strip Ctrl/Alt when decoding the character produced by the key + Shift/CapsLock,
     * matching soh_core.h's rule for SohKeyEvent.codepoint. */
    kb[VK_CONTROL] = 0;
    kb[VK_LCONTROL] = 0;
    kb[VK_RCONTROL] = 0;
    kb[VK_MENU] = 0;
    kb[VK_LMENU] = 0;
    kb[VK_RMENU] = 0;

    const UINT vk = static_cast<UINT>(wParam);
    const UINT sc = (static_cast<UINT>(lParam) >> 16) & 0xFFu;
    wchar_t chars[8] = {};
    /* Flag 0x4 (Windows 10 1607+) avoids mutating kernel dead-key state. */
    int n = ToUnicodeEx(vk, sc, kb, chars, ARRAYSIZE(chars), 0x4u, GetKeyboardLayout(0));
    if (n == 1) {
        *out_scalar = static_cast<uint32_t>(chars[0]);
    } else if (n >= 2 && chars[0] >= 0xD800 && chars[0] <= 0xDBFF &&
               chars[1] >= 0xDC00 && chars[1] <= 0xDFFF) {
        *out_scalar = 0x10000u +
                      ((static_cast<uint32_t>(chars[0] - 0xD800) << 10) |
                       static_cast<uint32_t>(chars[1] - 0xDC00));
    }
    return true;
}

bool SohTextService::ReadContextAndCaret(ITfContext *pic,
                                         bool read_context,
                                         std::string *out_ctx,
                                         IpcRect *out_rect,
                                         bool *has_rect) {
    if (!pic) return false;
    auto *es = new (std::nothrow) ReadContextAndCaretSession(this, pic, read_context);
    if (!es) return false;
    HRESULT hr_sess = S_OK;
    HRESULT hr = pic->RequestEditSession(client_id_, es, TF_ES_SYNC | TF_ES_READ, &hr_sess);
    if (SUCCEEDED(hr) && SUCCEEDED(hr_sess)) {
        if (out_ctx) *out_ctx = es->context_utf8();
        if (out_rect) *out_rect = es->rect();
        if (has_rect) *has_rect = es->has_rect();
    }
    es->Release();
    return SUCCEEDED(hr);
}

void SohTextService::ApplyResponse(ITfContext *pic, const IpcResponse &resp) {
    if (!pic) return;
    auto *es = new (std::nothrow) ApplyResponseSession(this, pic, resp);
    if (!es) return;
    HRESULT hr_sess = S_OK;
    HRESULT hr = pic->RequestEditSession(client_id_, es, TF_ES_SYNC | TF_ES_READWRITE, &hr_sess);
    if (hr == TF_E_SYNCHRONOUS) {
        /* Safe fallback for out-of-band UI callbacks (e.g. candidate click / tray toggle);
         * ApplyResponseSession holds its own copy of `IpcResponse`. */
        pic->RequestEditSession(client_id_, es, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hr_sess);
    }

    /* If candidate popup should be shown and we have an updated focused-segment rect,
     * push the exact rect so the popup aligns cleanly underneath the active segment. */
    const bool show_cands = (resp.state == SOH_STATE_CONVERTING) &&
                            ((resp.flags & SOH_RESPONSE_SHOW_CANDIDATES) != 0u);
    if (SUCCEEDED(hr) && show_cands && es->has_caret_rect() && pipe_.is_connected()) {
        IpcRequest upd{};
        upd.op = IpcOp::UpdateCaret;
        upd.session_id = session_id_;
        upd.notify_hwnd = reinterpret_cast<uintptr_t>(notify_hwnd_);
        upd.caret_rect = es->caret_rect();
        upd.has_caret_rect = true;
        IpcResponse ignored{};
        pipe_.Call(upd, &ignored, 50u, /*allow_launch=*/false);
    }
    es->Release();
}

void SohTextService::FinalizeComposition(ITfContext *pic) {
    if (!composition_) return;
    if (!pic || client_id_ == TF_CLIENTID_NULL) {
        set_composition(nullptr);
        return;
    }
    auto *es = new (std::nothrow) EndCompositionSession(this, pic, composition_);
    if (!es) {
        set_composition(nullptr);
        return;
    }
    HRESULT hr_sess = S_OK;
    HRESULT hr = pic->RequestEditSession(client_id_, es, TF_ES_SYNC | TF_ES_READWRITE, &hr_sess);
    if (hr == TF_E_SYNCHRONOUS) {
        hr = pic->RequestEditSession(client_id_, es, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hr_sess);
    }
    if (FAILED(hr)) {
        set_composition(nullptr);
    }
    es->Release();
}

void SohTextService::CommitActiveContext(ITfDocumentMgr *doc_mgr) {
    if (!doc_mgr) return;
    ITfContext *ctx = nullptr;
    if (FAILED(doc_mgr->GetTop(&ctx)) || !ctx) return;

    if (cached_state_ != SOH_STATE_IDLE || composition_ != nullptr) {
        bool committed = false;
        if (pipe_.is_connected()) {
            IpcRequest req{};
            req.op = IpcOp::Commit;
            req.session_id = session_id_;
            IpcResponse resp{};
            if (pipe_.Call(req, &resp, 80u, /*allow_launch=*/false)) {
                ApplyResponse(ctx, resp);
                cached_state_ = resp.state;
                cached_mode_ = resp.input_mode;
                cached_candidates_visible_ = false;
                committed = true;
            }
        }
        if (!committed && composition_ != nullptr) {
            FinalizeComposition(ctx);
            cached_state_ = SOH_STATE_IDLE;
            cached_candidates_visible_ = false;
        }
    }
    ctx->Release();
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

STDMETHODIMP SohTextService::OnSetFocus(BOOL) { return S_OK; }
STDMETHODIMP SohTextService::OnTestKeyUp(ITfContext *, WPARAM, LPARAM, BOOL *pfEaten) {
    if (pfEaten) *pfEaten = FALSE;
    return S_OK;
}
STDMETHODIMP SohTextService::OnKeyUp(ITfContext *, WPARAM, LPARAM, BOOL *pfEaten) {
    if (pfEaten) *pfEaten = FALSE;
    return S_OK;
}
STDMETHODIMP SohTextService::OnPreservedKey(ITfContext *, REFGUID, BOOL *pfEaten) {
    if (pfEaten) *pfEaten = FALSE;
    return S_OK;
}

STDMETHODIMP SohTextService::OnTestKeyDown(ITfContext *,
                                           WPARAM wParam,
                                           LPARAM lParam,
                                           BOOL *pfEaten) {
    if (!pfEaten) return E_INVALIDARG;
    uint32_t mods = 0u, scalar = 0u;
    DecodeKeyEvent(wParam, lParam, &mods, &scalar);
    const KeyAction act = ClassifyKey(static_cast<uint32_t>(wParam), mods, scalar,
                                      cached_state_, cached_mode_, cached_candidates_visible_);
    *pfEaten = (act.kind != ActionKind::Ignore) ? TRUE : FALSE;
    return S_OK;
}

STDMETHODIMP SohTextService::OnKeyDown(ITfContext *pic,
                                       WPARAM wParam,
                                       LPARAM lParam,
                                       BOOL *pfEaten) {
    if (!pfEaten) return E_INVALIDARG;
    *pfEaten = FALSE;

    uint32_t mods = 0u, scalar = 0u;
    DecodeKeyEvent(wParam, lParam, &mods, &scalar);
    const KeyAction act = ClassifyKey(static_cast<uint32_t>(wParam), mods, scalar,
                                      cached_state_, cached_mode_, cached_candidates_visible_);
    if (act.kind == ActionKind::Ignore) {
        return S_OK;
    }

    const bool secure = IsSecureField(DetectSecureFlags(pic));
    const bool triggers_conv =
        (act.kind == ActionKind::CoreKey) && TriggersConversion(cached_state_, act.key_event);
    const DWORD timeout_ms = triggers_conv ? 250u : 150u;

    IpcRequest req{};
    req.session_id = session_id_;
    req.notify_hwnd = reinterpret_cast<uintptr_t>(notify_hwnd_);
    req.has_secure = true;
    req.secure = secure;
    req.scope_id = scope_counter_;

    switch (act.kind) {
        case ActionKind::ToggleMode:
            req.op = IpcOp::ToggleMode;
            break;
        case ActionKind::SetHiragana:
            req.op = IpcOp::SetMode;
            req.u32_arg = SOH_INPUT_MODE_HIRAGANA;
            break;
        case ActionKind::SetDirect:
            req.op = IpcOp::SetMode;
            req.u32_arg = SOH_INPUT_MODE_DIRECT;
            break;
        case ActionKind::PickDigit:
            req.op = IpcOp::PickDigit;
            req.u32_arg = act.digit;
            req.key_event = act.key_event;
            break;
        case ActionKind::PageUp:
            req.op = IpcOp::PageMove;
            req.u32_arg = static_cast<uint32_t>(-1);
            break;
        case ActionKind::PageDown:
            req.op = IpcOp::PageMove;
            req.u32_arg = 1u;
            break;
        case ActionKind::CoreKey: {
            req.op = IpcOp::Key;
            req.key_event = act.key_event;
            const bool want_ctx = !secure && triggers_conv;
            const bool want_rect = want_ctx || (cached_state_ == SOH_STATE_CONVERTING);
            if (want_ctx || want_rect) {
                std::string ctx_utf8;
                IpcRect rect{};
                bool has_rect = false;
                if (ReadContextAndCaret(pic, want_ctx, &ctx_utf8, &rect, &has_rect)) {
                    if (want_ctx) {
                        req.has_context = true;
                        req.context_utf8 = std::move(ctx_utf8);
                    }
                    if (has_rect) {
                        req.has_caret_rect = true;
                        req.caret_rect = rect;
                    }
                }
            }
            break;
        }
        default:
            return S_OK;
    }

    IpcResponse resp{};
    if (!pipe_.Call(req, &resp, timeout_ms)) {
        /* Fail-open: never freeze typing if server is unavailable or timed out.
         * Finalize any active TSF composition so it is never left orphaned. */
        if (composition_ != nullptr) {
            FinalizeComposition(pic);
        }
        cached_state_ = SOH_STATE_IDLE;
        cached_candidates_visible_ = false;
        *pfEaten = FALSE;
        return S_OK;
    }

    cached_secure_ = secure;
    if (resp.handled || !resp.commit_utf8.empty() || !resp.preedit_utf8.empty() ||
        composition_ != nullptr) {
        ApplyResponse(pic, resp);
    }

    cached_state_ = resp.state;
    cached_mode_ = resp.input_mode;
    cached_candidates_visible_ =
        (resp.state == SOH_STATE_CONVERTING) &&
        ((resp.flags & SOH_RESPONSE_SHOW_CANDIDATES) != 0u);
    if (langbar_item_) {
        langbar_item_->UpdateMode(cached_mode_);
    }
    *pfEaten = (resp.handled != 0u) ? TRUE : FALSE;
    return S_OK;
}

STDMETHODIMP SohTextService::OnCompositionTerminated(TfEditCookie, ITfComposition *pComposition) {
    if (pComposition == nullptr || pComposition != composition_) {
        return S_OK;
    }
    set_composition(nullptr);
    if (cached_state_ != SOH_STATE_IDLE) {
        IpcRequest req{};
        req.op = IpcOp::Cancel;
        req.session_id = session_id_;
        IpcResponse resp{};
        pipe_.Call(req, &resp, 50u, /*allow_launch=*/false);
        cached_state_ = SOH_STATE_IDLE;
        cached_candidates_visible_ = false;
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
