/*
 * soh_tsf_composition.cpp — ITfCompositionSink, TSF read-write edit sessions,
 *                           marked preedit & commit application, segment underlines,
 *                           and focused-segment candidate popup positioning.
 */
#include <windows.h>
#include <msctf.h>
#include <oleauto.h>

#include "soh_tsf_service.h"

#include <algorithm>
#include <new>
#include <string>

namespace soh::win {

namespace {

/* Synchronous read-write edit session: cleanly finalizes a snapshotted TSF
 * composition (clearing underlines, placing caret at end, calling EndComposition)
 * when IPC fails open so the composition is never orphaned. */
class EndCompositionSession final : public TfEditSessionBase<EndCompositionSession> {
public:
    EndCompositionSession(SohTextService *svc, ITfContext *ctx, ITfComposition *target_comp)
        : svc_(svc), ctx_(ctx), target_comp_(target_comp) {
        svc_->AddRef();
        ctx_->AddRef();
        if (target_comp_) target_comp_->AddRef();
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
    friend class TfEditSessionBase<EndCompositionSession>;
    ~EndCompositionSession() {
        if (target_comp_) target_comp_->Release();
        if (ctx_) ctx_->Release();
        if (svc_) svc_->Release();
    }

    SohTextService *svc_;
    ITfContext *ctx_;
    ITfComposition *target_comp_;
};

/* Synchronous read-write edit session: applies SohResponse commit, preedit,
 * display-attribute underlines, caret position, and refreshes focused segment rect. */
class ApplyResponseSession final : public TfEditSessionBase<ApplyResponseSession> {
public:
    ApplyResponseSession(SohTextService *svc, ITfContext *ctx, const IpcResponse &resp)
        : svc_(svc), ctx_(ctx), resp_(resp) {
        svc_->AddRef();
        ctx_->AddRef();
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
    friend class TfEditSessionBase<ApplyResponseSession>;
    ~ApplyResponseSession() {
        if (ctx_) ctx_->Release();
        if (svc_) svc_->Release();
    }

    SohTextService *svc_;
    ITfContext *ctx_;
    IpcResponse resp_;
    IpcRect caret_rect_{};
    bool has_caret_rect_ = false;
};

} /* namespace */

void SohTextService::set_composition(ITfComposition *comp) {
    if (comp) comp->AddRef();
    if (composition_) composition_->Release();
    composition_ = comp;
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

} /* namespace soh::win */
