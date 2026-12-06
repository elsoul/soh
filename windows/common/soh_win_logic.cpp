/*
 * soh_win_logic.cpp — Pure C++17 Windows host logic & binary IPC codec.
 *
 * Zero OS/HWND/file/network dependencies; never logs user text.
 */
#include "soh_win_logic.h"

#include <algorithm>
#include <cstring>

namespace soh::win {

namespace {

bool IsValidUnicodeScalar(uint32_t cp) {
    if (cp == 0u || cp > 0x10FFFFu) {
        return false;
    }
    if (cp >= 0xD800u && cp <= 0xDFFFu) {
        return false;
    }
    if (cp < 0x20u || (cp >= 0x7Fu && cp <= 0x9Fu)) {
        return false;
    }
    if (cp >= 0xF700u && cp <= 0xF8FFu) {
        return false;
    }
    return true;
}

uint32_t MapModifiers(uint32_t win_mods) {
    uint32_t out = 0u;
    if ((win_mods & kWinModShift) != 0u) out |= SOH_MOD_SHIFT;
    if ((win_mods & kWinModCtrl) != 0u) out |= SOH_MOD_CONTROL;
    if ((win_mods & kWinModAlt) != 0u) out |= SOH_MOD_OPTION;
    if ((win_mods & kWinModWin) != 0u) out |= SOH_MOD_COMMAND;
    if ((win_mods & kWinModCapsLock) != 0u) out |= SOH_MOD_CAPS_LOCK;
    return out;
}

void AppendUtf8Scalar(std::string &out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

void AppendU8(std::vector<uint8_t> &buf, uint8_t v) { buf.push_back(v); }

void AppendU32(std::vector<uint8_t> &buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void AppendI32(std::vector<uint8_t> &buf, int32_t v) {
    AppendU32(buf, static_cast<uint32_t>(v));
}

void AppendU64(std::vector<uint8_t> &buf, uint64_t v) {
    AppendU32(buf, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    AppendU32(buf, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFu));
}

void AppendString(std::vector<uint8_t> &buf, const std::string &s) {
    AppendU32(buf, static_cast<uint32_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

struct Reader {
    const uint8_t *data;
    size_t len;
    size_t pos = 0;

    bool ReadU8(uint8_t *out) {
        if (pos + 1 > len) return false;
        *out = data[pos++];
        return true;
    }

    bool ReadU32(uint32_t *out) {
        if (pos + 4 > len) return false;
        *out = static_cast<uint32_t>(data[pos]) |
               (static_cast<uint32_t>(data[pos + 1]) << 8) |
               (static_cast<uint32_t>(data[pos + 2]) << 16) |
               (static_cast<uint32_t>(data[pos + 3]) << 24);
        pos += 4;
        return true;
    }

    bool ReadI32(int32_t *out) {
        uint32_t u = 0;
        if (!ReadU32(&u)) return false;
        *out = static_cast<int32_t>(u);
        return true;
    }

    bool ReadU64(uint64_t *out) {
        uint32_t lo = 0, hi = 0;
        if (!ReadU32(&lo) || !ReadU32(&hi)) return false;
        *out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        return true;
    }

    bool ReadString(std::string *out, uint32_t max_bytes = 65536u) {
        uint32_t n = 0;
        if (!ReadU32(&n) || n > max_bytes || pos + n > len) return false;
        out->assign(reinterpret_cast<const char *>(data + pos), n);
        pos += n;
        return true;
    }
};

} /* namespace */

bool IsModifierVk(uint32_t vk) {
    switch (vk) {
        case kVkShift:
        case kVkLShift:
        case kVkRShift:
        case kVkControl:
        case kVkLControl:
        case kVkRControl:
        case kVkMenu:
        case kVkLMenu:
        case kVkRMenu:
        case kVkLWin:
        case kVkRWin:
        case kVkCapital:
        case kVkNumLock:
        case kVkScroll:
            return true;
        default:
            return false;
    }
}

uint32_t ClassifyInputScopes(const uint32_t *scopes, size_t count) {
    if (!scopes || count == 0u) {
        return 0u;
    }
    uint32_t flags = 0u;
    for (size_t i = 0; i < count; ++i) {
        switch (scopes[i]) {
            case kInputScopePassword:
            case kInputScopeNumericPassword:
            case kInputScopeNumericPin:
            case kInputScopeAlphanumericPin:
            case kInputScopeAlphanumericPinSet:
                flags |= kSecureInputScopePassword;
                break;
            case kInputScopePrivate:
                flags |= kSecureInputScopePrivate;
                break;
            default:
                break;
        }
    }
    return flags;
}

bool IsSecureField(uint32_t secure_flags) { return secure_flags != 0u; }

uint32_t EffectiveFeatureMask(bool secure, bool personal_learning_enabled) {
    if (secure) return 0u;
    return personal_learning_enabled ? kFeaturesAll : kFeaturesNoLearning;
}

KeyAction ClassifyKey(uint32_t vk,
                      uint32_t win_mods,
                      uint32_t unicode_scalar,
                      uint32_t session_state,
                      uint32_t input_mode,
                      bool candidates_visible) {
    KeyAction act{};
    if (IsModifierVk(vk)) {
        return act;
    }

    const uint32_t mods = MapModifiers(win_mods);
    const bool ctrl = (win_mods & kWinModCtrl) != 0u;
    const bool alt = (win_mods & kWinModAlt) != 0u;
    const bool win_key = (win_mods & kWinModWin) != 0u;
    const bool shift = (win_mods & kWinModShift) != 0u;
    const bool has_cmd_mod = ctrl || alt || win_key;

    /* 1. Universal Windows Japanese IME mode-switch hotkeys:
     *    - Alt + ` (US keyboard standard)
     *    - Ctrl + Space (convenience toggle)
     *    - Hankaku/Zenkaku (VK_KANJI / VK_OEM_AUTO / VK_OEM_ENLW)
     *    - IME On / Off / Hiragana / Alphanumeric / Henkan / Muhenkan */
    if (alt && !ctrl && !win_key && vk == kVkOem3) {
        act.kind = ActionKind::ToggleMode;
        return act;
    }
    if (ctrl && !alt && !win_key && !shift && vk == kVkSpace) {
        act.kind = ActionKind::ToggleMode;
        return act;
    }
    if (!has_cmd_mod) {
        switch (vk) {
            case kVkKanji:
            case kVkOemAuto:
            case kVkOemEnlw:
                act.kind = ActionKind::ToggleMode;
                return act;
            case kVkImeOn:
            case kVkKana:
            case kVkDbeHiragana:
            case kVkDbeKatakana:
                act.kind = ActionKind::SetHiragana;
                return act;
            case kVkImeOff:
            case kVkDbeAlphanumeric:
            case kVkNonConvert:
                act.kind = ActionKind::SetDirect;
                return act;
            case kVkConvert:
                if (session_state == SOH_STATE_IDLE) {
                    act.kind = ActionKind::SetHiragana;
                    return act;
                }
                act.kind = ActionKind::CoreKey;
                act.key_event = {SOH_KEY_SPACE, 0u, mods};
                return act;
            default:
                break;
        }
    }

    /* In Direct mode, let every other key pass straight through to the app. */
    if (input_mode == SOH_INPUT_MODE_DIRECT) {
        return act;
    }

    /* 2. Windows standard F6–F10 script-form shortcuts while composing/converting:
     *    F6 -> Hiragana (Ctrl+j), F7 -> Katakana (Ctrl+k),
     *    F8 -> Half-width Katakana (Ctrl+;), F9 -> Full-width Alnum (Ctrl+l),
     *    F10 -> Half-width Alnum (Ctrl+:). */
    if (!has_cmd_mod && !shift && session_state != SOH_STATE_IDLE) {
        uint32_t script_cp = 0u;
        switch (vk) {
            case kVkF6:  script_cp = static_cast<uint32_t>('j'); break;
            case kVkF7:  script_cp = static_cast<uint32_t>('k'); break;
            case kVkF8:  script_cp = static_cast<uint32_t>(';'); break;
            case kVkF9:  script_cp = static_cast<uint32_t>('l'); break;
            case kVkF10: script_cp = static_cast<uint32_t>(':'); break;
            default: break;
        }
        if (script_cp != 0u) {
            act.kind = ActionKind::CoreKey;
            act.key_event = {SOH_KEY_CHAR, script_cp, SOH_MOD_CONTROL};
            return act;
        }
    }

    /* 3. Candidate paging & 1..9 quick pick while candidate list is open. */
    if (!has_cmd_mod && !shift && candidates_visible &&
        session_state == SOH_STATE_CONVERTING) {
        if (vk == kVkPrior) {
            act.kind = ActionKind::PageUp;
            return act;
        }
        if (vk == kVkNext) {
            act.kind = ActionKind::PageDown;
            return act;
        }
        if (unicode_scalar >= static_cast<uint32_t>('1') &&
            unicode_scalar <= static_cast<uint32_t>('9')) {
            act.kind = ActionKind::PickDigit;
            act.digit = unicode_scalar - static_cast<uint32_t>('0');
            /* Populate fallback key event so out-of-range digits pass through to core. */
            act.key_event = {SOH_KEY_CHAR, unicode_scalar, mods};
            return act;
        }
    }

    /* 4. Named editing & navigation keys. */
    uint32_t kind = 0u;
    switch (vk) {
        case kVkSpace:  kind = SOH_KEY_SPACE; break;
        case kVkReturn: kind = SOH_KEY_ENTER; break;
        case kVkEscape: kind = SOH_KEY_ESCAPE; break;
        case kVkBack:   kind = SOH_KEY_BACKSPACE; break;
        case kVkTab:    kind = SOH_KEY_TAB; break;
        case kVkLeft:   kind = SOH_KEY_LEFT; break;
        case kVkRight:  kind = SOH_KEY_RIGHT; break;
        case kVkUp:     kind = SOH_KEY_UP; break;
        case kVkDown:   kind = SOH_KEY_DOWN; break;
        case kVkDelete: kind = SOH_KEY_DELETE_FORWARD; break;
        case kVkHome:   kind = SOH_KEY_HOME; break;
        case kVkEnd:    kind = SOH_KEY_END; break;
        default: break;
    }
    if (kind != 0u) {
        /* When IDLE and the user hits Enter/Space/Arrows/etc., let core decide
         * (core returns handled=0 in IDLE, or host short-circuits cleanly). */
        if (session_state == SOH_STATE_IDLE) {
            return act;
        }
        act.kind = ActionKind::CoreKey;
        act.key_event = {kind, 0u, mods};
        return act;
    }

    /* 5. Printable characters (including Ctrl+A..Z shortcuts while active). */
    if (ctrl && !alt && !win_key && vk >= 'A' && vk <= 'Z') {
        if (session_state == SOH_STATE_IDLE) {
            return act;
        }
        uint32_t lower = shift ? vk : (vk - 'A' + 'a');
        act.kind = ActionKind::CoreKey;
        act.key_event = {SOH_KEY_CHAR, lower, mods};
        return act;
    }

    if (IsValidUnicodeScalar(unicode_scalar)) {
        if (has_cmd_mod && session_state == SOH_STATE_IDLE) {
            return act;
        }
        act.kind = ActionKind::CoreKey;
        act.key_event = {SOH_KEY_CHAR, unicode_scalar, mods};
        return act;
    }

    if (session_state != SOH_STATE_IDLE && has_cmd_mod) {
        act.kind = ActionKind::CoreKey;
        act.key_event = {SOH_KEY_OTHER, 0u, mods};
        return act;
    }

    return act;
}

bool TriggersConversion(uint32_t session_state, const SohKeyEvent &event) {
    if (session_state != SOH_STATE_COMPOSING) {
        return false;
    }
    const bool has_alt_or_cmd =
        (event.modifiers & (SOH_MOD_OPTION | SOH_MOD_COMMAND)) != 0u;
    if (has_alt_or_cmd) {
        return false;
    }
    const bool has_ctrl = (event.modifiers & SOH_MOD_CONTROL) != 0u;
    if (!has_ctrl) {
        return event.kind == SOH_KEY_SPACE ||
               (event.kind == SOH_KEY_CHAR && event.codepoint == 0x20u);
    }
    if (event.kind == SOH_KEY_CHAR) {
        const uint32_t cp = event.codepoint;
        if (cp == static_cast<uint32_t>(';') || cp == static_cast<uint32_t>(':')) {
            return true;
        }
        if ((event.modifiers & SOH_MOD_SHIFT) == 0u &&
            (cp == static_cast<uint32_t>('j') || cp == static_cast<uint32_t>('J') ||
             cp == static_cast<uint32_t>('k') || cp == static_cast<uint32_t>('K') ||
             cp == static_cast<uint32_t>('l') || cp == static_cast<uint32_t>('L'))) {
            return true;
        }
    }
    return false;
}

std::string Utf16ToUtf8(const std::u16string &in) {
    std::string out;
    out.reserve(in.size() * 2);
    size_t i = 0;
    while (i < in.size()) {
        uint32_t u = in[i++];
        if (u >= 0xD800u && u <= 0xDBFFu) {
            if (i < in.size() && in[i] >= 0xDC00u && in[i] <= 0xDFFFu) {
                uint32_t lo = in[i++];
                uint32_t cp = 0x10000u + (((u - 0xD800u) << 10) | (lo - 0xDC00u));
                AppendUtf8Scalar(out, cp);
            } else {
                AppendUtf8Scalar(out, 0xFFFDu);
            }
        } else if (u >= 0xDC00u && u <= 0xDFFFu) {
            AppendUtf8Scalar(out, 0xFFFDu);
        } else {
            AppendUtf8Scalar(out, u);
        }
    }
    return out;
}

std::u16string Utf8ToUtf16(const std::string &in) {
    std::u16string out;
    out.reserve(in.size());
    size_t i = 0;
    const auto *b = reinterpret_cast<const uint8_t *>(in.data());
    const size_t n = in.size();
    while (i < n) {
        uint32_t cp = 0xFFFDu;
        uint8_t c0 = b[i];
        if (c0 < 0x80u) {
            cp = c0;
            i += 1;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < n && (b[i + 1] & 0xC0u) == 0x80u) {
            uint32_t cand = ((c0 & 0x1Fu) << 6) | (b[i + 1] & 0x3Fu);
            if (cand >= 0x80u) cp = cand;
            i += 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < n && (b[i + 1] & 0xC0u) == 0x80u &&
                   (b[i + 2] & 0xC0u) == 0x80u) {
            uint32_t cand =
                ((c0 & 0x0Fu) << 12) | ((b[i + 1] & 0x3Fu) << 6) | (b[i + 2] & 0x3Fu);
            if (cand >= 0x800u && !(cand >= 0xD800u && cand <= 0xDFFFu)) cp = cand;
            i += 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < n && (b[i + 1] & 0xC0u) == 0x80u &&
                   (b[i + 2] & 0xC0u) == 0x80u && (b[i + 3] & 0xC0u) == 0x80u) {
            uint32_t cand = ((c0 & 0x07u) << 18) | ((b[i + 1] & 0x3Fu) << 12) |
                            ((b[i + 2] & 0x3Fu) << 6) | (b[i + 3] & 0x3Fu);
            if (cand >= 0x10000u && cand <= 0x10FFFFu) cp = cand;
            i += 4;
        } else {
            i += 1;
        }
        if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char16_t>(cp));
        } else {
            uint32_t v = cp - 0x10000u;
            out.push_back(static_cast<char16_t>(0xD800u + (v >> 10)));
            out.push_back(static_cast<char16_t>(0xDC00u + (v & 0x3FFu)));
        }
    }
    return out;
}

std::string BoundLeftContextUtf16ToUtf8(const std::u16string &left_utf16,
                                        uint32_t max_units,
                                        uint32_t max_utf8_bytes) {
    if (left_utf16.empty() || max_units == 0u || max_utf8_bytes == 0u) {
        return {};
    }
    size_t start = left_utf16.size() > max_units ? left_utf16.size() - max_units : 0u;
    /* Never start on a trailing/orphaned low surrogate (including at index 0
     * when a TSF range was already truncated mid-surrogate). */
    while (start < left_utf16.size() &&
           left_utf16[start] >= 0xDC00u && left_utf16[start] <= 0xDFFFu) {
        ++start;
    }
    std::string utf8 = Utf16ToUtf8(left_utf16.substr(start));
    if (utf8.size() <= max_utf8_bytes) {
        return utf8;
    }
    size_t cut = utf8.size() - max_utf8_bytes;
    while (cut < utf8.size() &&
           (static_cast<uint8_t>(utf8[cut]) & 0xC0u) == 0x80u) {
        ++cut;
    }
    return utf8.substr(cut);
}

CandidatePageWindow ComputePageWindow(uint32_t total_count,
                                      uint32_t selected_index,
                                      uint32_t page_size) {
    CandidatePageWindow w{};
    if (total_count == 0u || page_size == 0u) {
        return w;
    }
    const uint32_t clamped = std::min(selected_index, total_count - 1u);
    w.page_index = clamped / page_size;
    w.page_count = (total_count + page_size - 1u) / page_size;
    w.start = w.page_index * page_size;
    w.end = std::min(total_count, w.start + page_size);
    return w;
}

bool EncodeIpcRequest(const IpcRequest &req, std::vector<uint8_t> *out) {
    if (!out) return false;
    std::vector<uint8_t> payload;
    payload.reserve(128 + req.context_utf8.size());
    AppendU32(payload, kIpcMagic);
    AppendU32(payload, kIpcProtocolVersion);
    AppendU32(payload, static_cast<uint32_t>(req.op));
    AppendU64(payload, req.session_id);
    AppendU32(payload, req.key_event.kind);
    AppendU32(payload, req.key_event.codepoint);
    AppendU32(payload, req.key_event.modifiers);
    AppendU32(payload, req.u32_arg);
    AppendU64(payload, req.list_id);
    AppendU64(payload, req.candidate_id);
    AppendU64(payload, req.scope_id);
    AppendU64(payload, req.notify_hwnd);
    AppendI32(payload, req.caret_rect.left);
    AppendI32(payload, req.caret_rect.top);
    AppendI32(payload, req.caret_rect.right);
    AppendI32(payload, req.caret_rect.bottom);
    uint8_t bits = (req.has_caret_rect ? 1u : 0u) |
                   (req.has_context ? 2u : 0u) |
                   (req.secure ? 4u : 0u) |
                   (req.has_secure ? 8u : 0u);
    AppendU8(payload, bits);
    AppendString(payload, req.context_utf8);
    if (payload.size() > kIpcMaxPayloadBytes) return false;

    out->clear();
    out->reserve(4 + payload.size());
    AppendU32(*out, static_cast<uint32_t>(payload.size()));
    out->insert(out->end(), payload.begin(), payload.end());
    return true;
}

bool DecodeIpcRequest(const uint8_t *payload, size_t len, IpcRequest *out) {
    if (!payload || !out || len == 0 || len > kIpcMaxPayloadBytes) return false;
    Reader r{payload, len, 0};
    uint32_t magic = 0, ver = 0, op = 0;
    if (!r.ReadU32(&magic) || magic != kIpcMagic) return false;
    if (!r.ReadU32(&ver) || ver != kIpcProtocolVersion) return false;
    if (!r.ReadU32(&op) || op < static_cast<uint32_t>(IpcOp::Hello) ||
        op > static_cast<uint32_t>(IpcOp::FocusChanged)) {
        return false;
    }
    IpcRequest req{};
    req.op = static_cast<IpcOp>(op);
    uint8_t bits = 0;
    if (!r.ReadU64(&req.session_id) ||
        !r.ReadU32(&req.key_event.kind) ||
        !r.ReadU32(&req.key_event.codepoint) ||
        !r.ReadU32(&req.key_event.modifiers) ||
        !r.ReadU32(&req.u32_arg) ||
        !r.ReadU64(&req.list_id) ||
        !r.ReadU64(&req.candidate_id) ||
        !r.ReadU64(&req.scope_id) ||
        !r.ReadU64(&req.notify_hwnd) ||
        !r.ReadI32(&req.caret_rect.left) ||
        !r.ReadI32(&req.caret_rect.top) ||
        !r.ReadI32(&req.caret_rect.right) ||
        !r.ReadI32(&req.caret_rect.bottom) ||
        !r.ReadU8(&bits) ||
        !r.ReadString(&req.context_utf8, kMaxContextUtf8Bytes * 2u)) {
        return false;
    }
    if (r.pos != r.len) return false;
    req.has_caret_rect = (bits & 1u) != 0u;
    req.has_context = (bits & 2u) != 0u;
    req.secure = (bits & 4u) != 0u;
    req.has_secure = (bits & 8u) != 0u;
    *out = std::move(req);
    return true;
}

bool EncodeIpcResponse(const IpcResponse &resp, std::vector<uint8_t> *out) {
    if (!out) return false;
    std::vector<uint8_t> payload;
    payload.reserve(256 + resp.commit_utf8.size() + resp.preedit_utf8.size());
    AppendU32(payload, kIpcMagic);
    AppendU32(payload, kIpcProtocolVersion);
    AppendI32(payload, resp.status);
    AppendU32(payload, resp.handled);
    AppendU32(payload, resp.state);
    AppendU32(payload, resp.input_mode);
    AppendU32(payload, resp.flags);
    AppendU64(payload, resp.generation);
    AppendU32(payload, resp.preedit_len_utf16);
    AppendU32(payload, resp.caret_utf16);
    AppendU32(payload, resp.focus_start_utf16);
    AppendU32(payload, resp.focus_len_utf16);
    AppendU64(payload, resp.candidate_list_id);
    AppendU32(payload, resp.candidate_count);
    AppendU32(payload, resp.selected_index);
    AppendU32(payload, resp.segment_count);
    AppendU32(payload, resp.focused_segment);
    AppendU32(payload, resp.server_abi);
    AppendU32(payload, resp.lm_loaded);
    AppendU32(payload, resp.page_start);
    AppendString(payload, resp.commit_utf8);
    AppendString(payload, resp.preedit_utf8);
    AppendString(payload, resp.dict_label);
    AppendU32(payload, static_cast<uint32_t>(resp.segments.size()));
    for (const auto &seg : resp.segments) {
        AppendString(payload, seg.text_utf8);
        AppendU32(payload, seg.start_utf16);
        AppendU32(payload, seg.len_utf16);
    }
    AppendU32(payload, static_cast<uint32_t>(resp.page_candidates.size()));
    for (const auto &c : resp.page_candidates) {
        AppendU64(payload, c.id);
        AppendString(payload, c.text_utf8);
        AppendU32(payload, c.source);
    }
    if (payload.size() > kIpcMaxPayloadBytes) return false;

    out->clear();
    out->reserve(4 + payload.size());
    AppendU32(*out, static_cast<uint32_t>(payload.size()));
    out->insert(out->end(), payload.begin(), payload.end());
    return true;
}

bool DecodeIpcResponse(const uint8_t *payload, size_t len, IpcResponse *out) {
    if (!payload || !out || len == 0 || len > kIpcMaxPayloadBytes) return false;
    Reader r{payload, len, 0};
    uint32_t magic = 0, ver = 0;
    if (!r.ReadU32(&magic) || magic != kIpcMagic) return false;
    if (!r.ReadU32(&ver) || ver != kIpcProtocolVersion) return false;
    IpcResponse resp{};
    uint32_t seg_n = 0, cand_n = 0;
    if (!r.ReadI32(&resp.status) ||
        !r.ReadU32(&resp.handled) ||
        !r.ReadU32(&resp.state) ||
        !r.ReadU32(&resp.input_mode) ||
        !r.ReadU32(&resp.flags) ||
        !r.ReadU64(&resp.generation) ||
        !r.ReadU32(&resp.preedit_len_utf16) ||
        !r.ReadU32(&resp.caret_utf16) ||
        !r.ReadU32(&resp.focus_start_utf16) ||
        !r.ReadU32(&resp.focus_len_utf16) ||
        !r.ReadU64(&resp.candidate_list_id) ||
        !r.ReadU32(&resp.candidate_count) ||
        !r.ReadU32(&resp.selected_index) ||
        !r.ReadU32(&resp.segment_count) ||
        !r.ReadU32(&resp.focused_segment) ||
        !r.ReadU32(&resp.server_abi) ||
        !r.ReadU32(&resp.lm_loaded) ||
        !r.ReadU32(&resp.page_start) ||
        !r.ReadString(&resp.commit_utf8) ||
        !r.ReadString(&resp.preedit_utf8) ||
        !r.ReadString(&resp.dict_label, 1024u) ||
        !r.ReadU32(&seg_n) || seg_n > 256u) {
        return false;
    }
    resp.segments.resize(seg_n);
    for (uint32_t i = 0; i < seg_n; ++i) {
        if (!r.ReadString(&resp.segments[i].text_utf8) ||
            !r.ReadU32(&resp.segments[i].start_utf16) ||
            !r.ReadU32(&resp.segments[i].len_utf16)) {
            return false;
        }
    }
    if (!r.ReadU32(&cand_n) || cand_n > 64u) return false;
    resp.page_candidates.resize(cand_n);
    for (uint32_t i = 0; i < cand_n; ++i) {
        if (!r.ReadU64(&resp.page_candidates[i].id) ||
            !r.ReadString(&resp.page_candidates[i].text_utf8) ||
            !r.ReadU32(&resp.page_candidates[i].source)) {
            return false;
        }
    }
    if (r.pos != r.len) return false;
    *out = std::move(resp);
    return true;
}

} /* namespace soh::win */
