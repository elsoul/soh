/*
 * soh_ibus_logic.c — Pure C11 key classification, candidate paging, and
 * thread-budget helpers for the Linux IBus host.
 *
 * No GLib/IBus runtime dependency, no file/network I/O, no text logging.
 */
#include "soh_ibus_logic.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static uint32_t map_modifiers(uint32_t state) {
    uint32_t mods = 0u;
    if ((state & SOH_IBUS_SHIFT_MASK) != 0u) {
        mods |= SOH_MOD_SHIFT;
    }
    if ((state & SOH_IBUS_CONTROL_MASK) != 0u) {
        mods |= SOH_MOD_CONTROL;
    }
    if ((state & SOH_IBUS_MOD1_MASK) != 0u) {
        mods |= SOH_MOD_OPTION;
    }
    if ((state & (SOH_IBUS_SUPER_MASK | SOH_IBUS_META_MASK)) != 0u) {
        mods |= SOH_MOD_COMMAND;
    }
    if ((state & SOH_IBUS_LOCK_MASK) != 0u) {
        mods |= SOH_MOD_CAPS_LOCK;
    }
    return mods;
}

bool soh_ibus_is_modifier_keyval(uint32_t keyval) {
    /* X11 modifier keysyms: Shift_L (0xffe1)..Hyper_R (0xffee),
     * ISO_Lock (0xfe01)..ISO_Last_Group_Lock (0xfe0f),
     * Mode_switch (0xff7e), Num_Lock (0xff7f). */
    if (keyval >= 0xffe1u && keyval <= 0xffeeu) {
        return true;
    }
    if (keyval >= 0xfe01u && keyval <= 0xfe0fu) {
        return true;
    }
    if (keyval == 0xff7eu || keyval == 0xff7fu) {
        return true;
    }
    return false;
}

static bool is_valid_unicode_scalar(uint32_t cp) {
    if (cp == 0u || cp > 0x10ffffu) {
        return false;
    }
    if (cp >= 0xd800u && cp <= 0xdfffu) {
        return false;
    }
    /* Reject ASCII/C1 control characters and macOS-style private function keys. */
    if (cp < 0x20u || (cp >= 0x7fu && cp <= 0x9fu)) {
        return false;
    }
    if (cp >= 0xf700u && cp <= 0xf8ffu) {
        return false;
    }
    return true;
}

SohIBusAction soh_ibus_classify_key(uint32_t keyval,
                                    uint32_t state,
                                    uint32_t unicode_scalar,
                                    uint32_t session_state,
                                    bool candidates_visible) {
    SohIBusAction act;
    act.kind = SOH_ACTION_IGNORE;
    act.key_event.kind = SOH_KEY_OTHER;
    act.key_event.codepoint = 0u;
    act.key_event.modifiers = 0u;
    act.digit = 0u;

    /* Ignore key release events and bare modifier presses. */
    if ((state & SOH_IBUS_RELEASE_MASK) != 0u ||
        soh_ibus_is_modifier_keyval(keyval)) {
        return act;
    }

    const uint32_t mods = map_modifiers(state);
    const bool has_cmd_mod =
        (mods & (SOH_MOD_CONTROL | SOH_MOD_OPTION | SOH_MOD_COMMAND)) != 0u;

    /* Dedicated Japanese keyboard mode keys (no Ctrl/Alt/Super). */
    if (!has_cmd_mod) {
        switch (keyval) {
            case SOH_XKB_Zenkaku_Hankaku:
            case SOH_XKB_Eisu_toggle:
                act.kind = SOH_ACTION_TOGGLE_MODE;
                return act;
            case SOH_XKB_Hiragana_Katakana:
            case SOH_XKB_Hiragana:
            case SOH_XKB_Katakana:
                act.kind = SOH_ACTION_SET_HIRAGANA;
                return act;
            case SOH_XKB_Eisu_Shift:
            case SOH_XKB_Romaji:
            case SOH_XKB_Muhenkan:
                /* Match macOS 英数 (Eisu) and Linux keyd/Mac-style IME-OFF
                 * mappings: commit any active composition/conversion and
                 * switch cleanly to Direct (alphanumeric) mode. (Hiragana
                 * script conversion remains available via F6 / Ctrl+J.) */
                act.kind = SOH_ACTION_SET_DIRECT;
                return act;
            case SOH_XKB_Henkan:
                if (session_state == SOH_STATE_IDLE) {
                    act.kind = SOH_ACTION_SET_HIRAGANA;
                    return act;
                }
                act.kind = SOH_ACTION_CORE_KEY;
                act.key_event.kind = SOH_KEY_SPACE;
                act.key_event.modifiers = mods;
                return act;
            default:
                break;
        }
    }

    /* Standard Japanese Linux F6-F10 script-form shortcuts while composing/converting:
     * F6 -> Hiragana (Ctrl+J), F7 -> Katakana (Ctrl+K), F8 -> Half-width Katakana (Ctrl+;),
     * F9 -> Full-width Alnum (Ctrl+L), F10 -> Half-width Alnum (Ctrl+:). */
    if (!has_cmd_mod && (mods & SOH_MOD_SHIFT) == 0u &&
        session_state != SOH_STATE_IDLE) {
        uint32_t script_cp = 0u;
        switch (keyval) {
            case SOH_XKB_F6:  script_cp = (uint32_t)'j'; break;
            case SOH_XKB_F7:  script_cp = (uint32_t)'k'; break;
            case SOH_XKB_F8:  script_cp = (uint32_t)';'; break;
            case SOH_XKB_F9:  script_cp = (uint32_t)'l'; break;
            case SOH_XKB_F10: script_cp = (uint32_t)':'; break;
            default: break;
        }
        if (script_cp != 0u) {
            act.kind = SOH_ACTION_CORE_KEY;
            act.key_event.kind = SOH_KEY_CHAR;
            act.key_event.codepoint = script_cp;
            act.key_event.modifiers = SOH_MOD_CONTROL;
            return act;
        }
    }

    /* Candidate paging with Page_Up / Page_Down while lookup table is visible. */
    if (!has_cmd_mod && candidates_visible && session_state == SOH_STATE_CONVERTING) {
        if (keyval == SOH_XKB_Page_Up || keyval == SOH_XKB_KP_Page_Up) {
            act.kind = SOH_ACTION_PAGE_UP;
            return act;
        }
        if (keyval == SOH_XKB_Page_Down || keyval == SOH_XKB_KP_Page_Down) {
            act.kind = SOH_ACTION_PAGE_DOWN;
            return act;
        }
    }

    /* Candidate number pick (1..9, including keypad) when lookup table is visible
     * and no Control/Alt/Super modifier is held (core-boundary.md §4.2). */
    if (!has_cmd_mod && candidates_visible && session_state == SOH_STATE_CONVERTING) {
        uint32_t d = 0u;
        if (keyval >= (uint32_t)'1' && keyval <= (uint32_t)'9') {
            d = keyval - (uint32_t)'0';
        } else if (keyval >= (SOH_XKB_KP_0 + 1u) && keyval <= SOH_XKB_KP_9) {
            d = keyval - SOH_XKB_KP_0;
        }
        if (d >= 1u && d <= SOH_IBUS_PAGE_SIZE) {
            act.kind = SOH_ACTION_PICK_DIGIT;
            act.digit = d;
            /* Also fill fallback core key event in case the page has fewer entries. */
            act.key_event.kind = SOH_KEY_CHAR;
            act.key_event.codepoint = (uint32_t)'0' + d;
            act.key_event.modifiers = mods;
            return act;
        }
    }

    /* Special non-character keys. */
    act.kind = SOH_ACTION_CORE_KEY;
    act.key_event.modifiers = mods;
    switch (keyval) {
        case SOH_XKB_space:
        case SOH_XKB_KP_Space:
            act.key_event.kind = SOH_KEY_SPACE;
            return act;
        case SOH_XKB_Return:
        case SOH_XKB_KP_Enter:
            act.key_event.kind = SOH_KEY_ENTER;
            return act;
        case SOH_XKB_Escape:
            act.key_event.kind = SOH_KEY_ESCAPE;
            return act;
        case SOH_XKB_BackSpace:
            act.key_event.kind = SOH_KEY_BACKSPACE;
            return act;
        case SOH_XKB_Delete:
        case SOH_XKB_KP_Delete:
            act.key_event.kind = SOH_KEY_DELETE_FORWARD;
            return act;
        case SOH_XKB_Tab:
        case SOH_XKB_ISO_Left_Tab:
        case SOH_XKB_KP_Tab:
            act.key_event.kind = SOH_KEY_TAB;
            return act;
        case SOH_XKB_Left:
        case SOH_XKB_KP_Left:
            act.key_event.kind = SOH_KEY_LEFT;
            return act;
        case SOH_XKB_Right:
        case SOH_XKB_KP_Right:
            act.key_event.kind = SOH_KEY_RIGHT;
            return act;
        case SOH_XKB_Up:
        case SOH_XKB_KP_Up:
            act.key_event.kind = SOH_KEY_UP;
            return act;
        case SOH_XKB_Down:
        case SOH_XKB_KP_Down:
            act.key_event.kind = SOH_KEY_DOWN;
            return act;
        case SOH_XKB_Home:
        case SOH_XKB_KP_Home:
            act.key_event.kind = SOH_KEY_HOME;
            return act;
        case SOH_XKB_End:
        case SOH_XKB_KP_End:
            act.key_event.kind = SOH_KEY_END;
            return act;
        default:
            break;
    }

    /* Numeric keypad digits 0..9 when not handled as candidate pick. */
    if (keyval >= SOH_XKB_KP_0 && keyval <= SOH_XKB_KP_9) {
        act.key_event.kind = SOH_KEY_CHAR;
        act.key_event.codepoint = (uint32_t)'0' + (keyval - SOH_XKB_KP_0);
        return act;
    }

    /* Printable Unicode character (from ibus_keyval_to_unicode). */
    if (unicode_scalar == 0x20u) {
        act.key_event.kind = SOH_KEY_SPACE;
        return act;
    }
    if (is_valid_unicode_scalar(unicode_scalar)) {
        act.key_event.kind = SOH_KEY_CHAR;
        act.key_event.codepoint = unicode_scalar;
        return act;
    }

    /* Any other unclassified key (F1..F12, Insert, etc.). */
    act.key_event.kind = SOH_KEY_OTHER;
    act.key_event.codepoint = 0u;
    return act;
}

bool soh_ibus_triggers_conversion(uint32_t session_state,
                                  const SohKeyEvent *event) {
    if (event == NULL || session_state != SOH_STATE_COMPOSING) {
        return false;
    }
    if ((event->modifiers & (SOH_MOD_OPTION | SOH_MOD_COMMAND)) != 0u) {
        return false;
    }
    const bool has_ctrl = (event->modifiers & SOH_MOD_CONTROL) != 0u;
    if (!has_ctrl && event->kind == SOH_KEY_SPACE) {
        return true;
    }
    if (has_ctrl && event->kind == SOH_KEY_CHAR) {
        const uint32_t cp = event->codepoint;
        if ((event->modifiers & SOH_MOD_SHIFT) == 0u &&
            (cp == 'j' || cp == 'J' || cp == 'k' || cp == 'K' ||
             cp == 'l' || cp == 'L')) {
            return true;
        }
        if (cp == ';' || cp == ':') {
            return true;
        }
    }
    return false;
}

uint32_t soh_ibus_page_step(uint32_t selected_index,
                            uint32_t candidate_count,
                            uint32_t page_size,
                            bool forward) {
    if (candidate_count == 0u || page_size == 0u) {
        return 0u;
    }
    const uint32_t clamped =
        (selected_index < candidate_count) ? selected_index : (candidate_count - 1u);
    const uint32_t page = clamped / page_size;
    const uint32_t total_pages = (candidate_count + page_size - 1u) / page_size;
    if (total_pages <= 1u) {
        return clamped;
    }
    const uint32_t next_page =
        forward ? ((page + 1u) % total_pages)
                : ((page + total_pages - 1u) % total_pages);
    return next_page * page_size;
}

bool soh_ibus_page_digit_index(uint32_t selected_index,
                               uint32_t candidate_count,
                               uint32_t page_size,
                               uint32_t digit_1_based,
                               uint32_t *out_index) {
    if (out_index == NULL || candidate_count == 0u || page_size == 0u ||
        digit_1_based == 0u || digit_1_based > page_size) {
        return false;
    }
    const uint32_t clamped =
        (selected_index < candidate_count) ? selected_index : (candidate_count - 1u);
    const uint32_t page_start = (clamped / page_size) * page_size;
    const uint32_t target = page_start + (digit_1_based - 1u);
    if (target >= candidate_count) {
        return false;
    }
    *out_index = target;
    return true;
}

int soh_ibus_default_blas_threads(long ncpu) {
    long threads = (ncpu >= 4L) ? (ncpu / 2L) : 1L;
    if (threads < 1L) {
        threads = 1L;
    } else if (threads > 6L) {
        threads = 6L;
    }
    return (int)threads;
}
