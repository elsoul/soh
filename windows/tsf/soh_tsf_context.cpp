/*
 * soh_tsf_context.cpp — Bounded <= 256 UTF-16 surrounding-text extraction,
 *                       5-layer GUID_PROP_INPUTSCOPE / compartment / HWND
 *                       secure-field detection, and UI/focus IPC client calls.
 */
#include <windows.h>
#include <msctf.h>
#include <objbase.h>
#include <oleauto.h>
#include <inputscope.h>

#include "soh_tsf_service.h"

#include <cwchar>
#include <new>
#include <string>
#include <vector>

namespace soh::win {

namespace {

/* Official Microsoft TSF InputScope property GUID & ITfInputScope IID defined
 * locally so soh_tsf.dll links cleanly across Windows SDK versions without
 * depending on optional uuid.lib exports. */
const GUID kGuidPropInputScope = {
    0x1713dd5a, 0x68e7, 0x4a5b, {0x9a, 0xf6, 0x59, 0x2a, 0x59, 0x5c, 0x77, 0x8d}
};
const IID kIidITfInputScope = {
    0xfde1eaee, 0x6924, 0x4cdf, {0x91, 0xe7, 0xda, 0x38, 0xcf, 0xf5, 0x55, 0x9d}
};

/* Synchronous read-only edit session: queries GUID_PROP_INPUTSCOPE on the
 * active range and classifies password / PIN / private input scopes. */
class ReadInputScopeSession final : public TfEditSessionBase<ReadInputScopeSession> {
public:
    explicit ReadInputScopeSession(ITfContext *ctx)
        : ctx_(ctx) {
        ctx_->AddRef();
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
    friend class TfEditSessionBase<ReadInputScopeSession>;
    ~ReadInputScopeSession() {
        if (ctx_) ctx_->Release();
    }

    ITfContext *ctx_;
    uint32_t flags_ = 0u;
};

/* Synchronous read-only edit session: reads up to 256 UTF-16 units strictly
 * left of composition/caret (when `read_context` is true) and caret screen rect. */
class ReadContextAndCaretSession final : public TfEditSessionBase<ReadContextAndCaretSession> {
public:
    ReadContextAndCaretSession(SohTextService *svc,
                               ITfContext *ctx,
                               bool read_context)
        : svc_(svc), ctx_(ctx), read_context_(read_context) {
        svc_->AddRef();
        ctx_->AddRef();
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
    friend class TfEditSessionBase<ReadContextAndCaretSession>;
    ~ReadContextAndCaretSession() {
        if (ctx_) ctx_->Release();
        if (svc_) svc_->Release();
    }

    SohTextService *svc_;
    ITfContext *ctx_;
    bool read_context_;
    std::string context_utf8_;
    IpcRect rect_{};
    bool has_rect_ = false;
};

} /* namespace */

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

} /* namespace soh::win */
