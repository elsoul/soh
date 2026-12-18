/*
 * soh_tsf_keyevent.cpp — ITfKeyEventSink implementation and Win32 ToUnicodeEx
 *                        key decoding for `SohTextService`.
 */
#include <windows.h>
#include <msctf.h>

#include "soh_tsf_service.h"

#include <utility>

namespace soh::win {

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

} /* namespace soh::win */
