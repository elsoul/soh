/*
 * soh_win_keymap.cpp — Pure C++17 Windows virtual-key classification, Japanese
 *                      IME mode toggles, F6–F10 script shortcuts, secure-field
 *                      policy, and candidate paging math.
 *
 * Zero OS/HWND/file/network dependencies; never logs user text.
 */
#include "soh_win_logic.h"

#include <algorithm>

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

} /* namespace soh::win */
