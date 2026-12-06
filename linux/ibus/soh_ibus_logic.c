/*
 * soh_ibus_logic.c — Pure C11 implementation of Linux IBus host helpers.
 *
 * No GLib/IBus runtime dependency, no file/network I/O, no text logging.
 */
#include "soh_ibus_logic.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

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

bool soh_ibus_is_secure_content(uint32_t purpose, uint32_t hints) {
    if (purpose == SOH_IBUS_PURPOSE_PASSWORD || purpose == SOH_IBUS_PURPOSE_PIN) {
        return true;
    }
    if ((hints & (SOH_IBUS_HINT_PRIVATE | SOH_IBUS_HINT_HIDDEN_TEXT)) != 0u) {
        return true;
    }
    return false;
}

void soh_ibus_focus_state_init(SohIBusFocusState *state) {
    if (state == NULL) {
        return;
    }
    state->secure_field = false;
    state->client_supports_surrounding = false;
}

void soh_ibus_focus_state_on_focus_in(SohIBusFocusState *state) {
    /* Intentional no-op: Wayland text-input-v3 can deliver set_content_type
     * (e.g. PASSWORD) or set_surrounding_text immediately before focus_in. */
    (void)state;
}

void soh_ibus_focus_state_on_focus_out(SohIBusFocusState *state) {
    if (state == NULL) {
        return;
    }
    state->secure_field = false;
    state->client_supports_surrounding = false;
}

void soh_ibus_focus_state_on_enable(SohIBusFocusState *state) {
    /* Intentional no-op: preserve any content-type/surrounding signal delivered
     * immediately before enable. */
    (void)state;
}

void soh_ibus_focus_state_on_disable(SohIBusFocusState *state) {
    if (state == NULL) {
        return;
    }
    state->secure_field = false;
    state->client_supports_surrounding = false;
}

bool soh_ibus_focus_state_on_set_content_type(SohIBusFocusState *state,
                                              uint32_t purpose,
                                              uint32_t hints) {
    if (state == NULL) {
        return false;
    }
    const bool secure = soh_ibus_is_secure_content(purpose, hints);
    const bool changed = (secure != state->secure_field);
    state->secure_field = secure;
    return changed;
}

void soh_ibus_focus_state_on_set_surrounding_text(SohIBusFocusState *state,
                                                  bool has_text) {
    if (state == NULL) {
        return;
    }
    state->client_supports_surrounding = has_text;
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
    if ((state & SOH_IBUS_RELEASE_MASK) != 0u) {
        return act;
    }
    if (soh_ibus_is_modifier_keyval(keyval)) {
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
    const bool has_alt_or_cmd =
        (event->modifiers & (SOH_MOD_OPTION | SOH_MOD_COMMAND)) != 0u;
    if (has_alt_or_cmd) {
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

/* Advances `*pos` across one UTF-8 character and returns its UTF-16 code-unit
 * width (1 for BMP, 2 for supplementary planes U+10000..U+10FFFF). */
static uint32_t step_utf8_char(const uint8_t *utf8, size_t len_bytes, size_t *pos) {
    const uint8_t b0 = utf8[*pos];
    size_t seq_len = 1u;
    uint32_t utf16_units = 1u;
    if ((b0 & 0x80u) == 0x00u) {
        seq_len = 1u;
        utf16_units = 1u;
    } else if ((b0 & 0xe0u) == 0xc0u) {
        seq_len = 2u;
        utf16_units = 1u;
    } else if ((b0 & 0xf0u) == 0xe0u) {
        seq_len = 3u;
        utf16_units = 1u;
    } else if ((b0 & 0xf8u) == 0xf0u) {
        seq_len = 4u;
        utf16_units = 2u;
    } else {
        /* Unexpected continuation or invalid byte: advance 1 byte safely. */
        seq_len = 1u;
        utf16_units = 1u;
    }
    if (*pos + seq_len > len_bytes) {
        *pos = len_bytes;
    } else {
        *pos += seq_len;
    }
    return utf16_units;
}

uint32_t soh_utf16_offset_to_char_index(const uint8_t *utf8,
                                        size_t len_bytes,
                                        uint32_t utf16_offset) {
    if (utf8 == NULL || len_bytes == 0u || utf16_offset == 0u) {
        return 0u;
    }
    size_t pos = 0u;
    uint32_t utf16_seen = 0u;
    uint32_t chars = 0u;
    while (pos < len_bytes && utf16_seen < utf16_offset) {
        utf16_seen += step_utf8_char(utf8, len_bytes, &pos);
        chars += 1u;
    }
    return chars;
}

uint32_t soh_utf8_char_count(const uint8_t *utf8, size_t len_bytes) {
    if (utf8 == NULL || len_bytes == 0u) {
        return 0u;
    }
    size_t pos = 0u;
    uint32_t chars = 0u;
    while (pos < len_bytes) {
        (void)step_utf8_char(utf8, len_bytes, &pos);
        chars += 1u;
    }
    return chars;
}

void soh_ibus_slice_left_context(const uint8_t *utf8,
                                 size_t utf8_len_bytes,
                                 uint32_t cursor_chars,
                                 uint32_t anchor_chars,
                                 size_t max_bytes,
                                 const uint8_t **out_ptr,
                                 size_t *out_len_bytes) {
    if (out_ptr != NULL) {
        *out_ptr = NULL;
    }
    if (out_len_bytes != NULL) {
        *out_len_bytes = 0u;
    }
    if (utf8 == NULL || utf8_len_bytes == 0u || max_bytes == 0u ||
        out_ptr == NULL || out_len_bytes == NULL) {
        return;
    }

    const uint32_t caret_chars =
        (cursor_chars < anchor_chars) ? cursor_chars : anchor_chars;
    if (caret_chars == 0u) {
        return;
    }

    /* Find the UTF-8 byte end corresponding to `caret_chars`. */
    size_t prefix_end = 0u;
    uint32_t seen = 0u;
    while (prefix_end < utf8_len_bytes && seen < caret_chars) {
        (void)step_utf8_char(utf8, utf8_len_bytes, &prefix_end);
        seen += 1u;
    }
    if (prefix_end == 0u) {
        return;
    }

    /* Bound to the trailing `max_bytes` starting on a valid UTF-8 boundary. */
    size_t start = 0u;
    if (prefix_end > max_bytes) {
        start = prefix_end - max_bytes;
        while (start < prefix_end && (utf8[start] & 0xc0u) == 0x80u) {
            start += 1u;
        }
    }
    if (start >= prefix_end) {
        return;
    }
    *out_ptr = utf8 + start;
    *out_len_bytes = prefix_end - start;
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

static size_t strip_trailing_slashes_len(const char *s) {
    size_t len = strlen(s);
    while (len > 1u && s[len - 1u] == '/') {
        len -= 1u;
    }
    return len;
}

static void push_unique_path(
    char out_paths[SOH_IBUS_MAX_DATA_CANDIDATES][SOH_IBUS_MAX_PATH_BYTES],
    size_t *inout_count,
    const char *full_path) {
    if (full_path == NULL || full_path[0] == '\0' ||
        *inout_count >= SOH_IBUS_MAX_DATA_CANDIDATES) {
        return;
    }
    const size_t len = strlen(full_path);
    if (len >= SOH_IBUS_MAX_PATH_BYTES) {
        return;
    }
    for (size_t i = 0u; i < *inout_count; ++i) {
        if (strcmp(out_paths[i], full_path) == 0) {
            return;
        }
    }
    memcpy(out_paths[*inout_count], full_path, len + 1u);
    *inout_count += 1u;
}

static void push_joined_dir_file(
    char out_paths[SOH_IBUS_MAX_DATA_CANDIDATES][SOH_IBUS_MAX_PATH_BYTES],
    size_t *inout_count,
    const char *dir,
    size_t dir_len,
    const char *sub,
    const char *filename) {
    if (dir == NULL || dir_len == 0u || filename == NULL || filename[0] == '\0') {
        return;
    }
    while (dir_len > 1u && dir[dir_len - 1u] == '/') {
        dir_len -= 1u;
    }
    const size_t sub_len = (sub != NULL) ? strlen(sub) : 0u;
    const size_t file_len = strlen(filename);
    const bool dir_is_root = (dir_len == 1u && dir[0] == '/');
    const size_t slash1 = dir_is_root ? 0u : 1u;
    const size_t slash2 = (sub_len > 0u) ? 1u : 0u;
    const size_t total = dir_len + slash1 + sub_len + slash2 + file_len;
    if (total >= SOH_IBUS_MAX_PATH_BYTES) {
        return;
    }
    char buf[SOH_IBUS_MAX_PATH_BYTES];
    size_t pos = 0u;
    memcpy(buf + pos, dir, dir_len);
    pos += dir_len;
    if (slash1 != 0u) {
        buf[pos++] = '/';
    }
    if (sub_len > 0u) {
        memcpy(buf + pos, sub, sub_len);
        pos += sub_len;
        buf[pos++] = '/';
    }
    memcpy(buf + pos, filename, file_len);
    pos += file_len;
    buf[pos] = '\0';
    push_unique_path(out_paths, inout_count, buf);
}

size_t soh_ibus_build_data_candidates(
    const char *env_override,
    const char *exe_path,
    const char *xdg_data_home,
    const char *home_dir,
    const char *default_datadir,
    const char *filename,
    char out_paths[SOH_IBUS_MAX_DATA_CANDIDATES][SOH_IBUS_MAX_PATH_BYTES]) {
    if (out_paths == NULL || filename == NULL || filename[0] == '\0') {
        return 0u;
    }
    size_t count = 0u;

    /* 1. Explicit environment variable override ($SOH_DICT_PATH / $SOH_LM_PATH). */
    if (env_override != NULL && env_override[0] != '\0') {
        push_unique_path(out_paths, &count, env_override);
    }

    /* 2. Sibling <prefix>/share/soh/<filename> when running from <prefix>/libexec/<bin>. */
    if (exe_path != NULL && exe_path[0] != '\0') {
        const char *last_slash = strrchr(exe_path, '/');
        if (last_slash != NULL && last_slash > exe_path) {
            const size_t dir_len = (size_t)(last_slash - exe_path);
            const char suffix[] = "/libexec";
            const size_t suffix_len = sizeof(suffix) - 1u;
            if (dir_len > suffix_len &&
                memcmp(exe_path + (dir_len - suffix_len), suffix, suffix_len) == 0) {
                const size_t prefix_len = dir_len - suffix_len;
                push_joined_dir_file(out_paths, &count, exe_path, prefix_len,
                                     "share/soh", filename);
            }
        }
    }

    /* 3. Per-user XDG data directory ($XDG_DATA_HOME/soh or ~/.local/share/soh). */
    if (xdg_data_home != NULL && xdg_data_home[0] != '\0') {
        push_joined_dir_file(out_paths, &count, xdg_data_home,
                             strip_trailing_slashes_len(xdg_data_home),
                             "soh", filename);
    } else if (home_dir != NULL && home_dir[0] != '\0') {
        push_joined_dir_file(out_paths, &count, home_dir,
                             strip_trailing_slashes_len(home_dir),
                             ".local/share/soh", filename);
    }

    /* 4. Compiled default data directory (e.g. /usr/local/share/soh). */
    if (default_datadir != NULL && default_datadir[0] != '\0') {
        push_joined_dir_file(out_paths, &count, default_datadir,
                             strip_trailing_slashes_len(default_datadir),
                             NULL, filename);
    }

    /* 5. System package directory (/usr/share/soh). */
    push_joined_dir_file(out_paths, &count, "/usr/share/soh",
                         strlen("/usr/share/soh"), NULL, filename);

    return count;
}

int32_t soh_ibus_open_engine_from_candidates(
    const char paths[][SOH_IBUS_MAX_PATH_BYTES],
    size_t count,
    SohEngine **out_engine,
    size_t *out_chosen_index) {
    if (out_engine == NULL) {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    *out_engine = NULL;
    if (out_chosen_index != NULL) {
        *out_chosen_index = 0u;
    }
    if (paths == NULL || count == 0u) {
        return SOH_STATUS_DICTIONARY;
    }
    int32_t last_st = SOH_STATUS_DICTIONARY;
    for (size_t i = 0u; i < count; ++i) {
        if (paths[i][0] == '\0') {
            continue;
        }
        SohEngine *eng = NULL;
        const int32_t st = soh_engine_new_with_dictionary(
            SOH_ABI_VERSION,
            (const uint8_t *)paths[i],
            strlen(paths[i]),
            &eng);
        if (st == SOH_STATUS_OK && eng != NULL) {
            *out_engine = eng;
            if (out_chosen_index != NULL) {
                *out_chosen_index = i;
            }
            return SOH_STATUS_OK;
        }
        last_st = st;
    }
    return last_st;
}

int32_t soh_ibus_open_lm_from_candidates(
    const char paths[][SOH_IBUS_MAX_PATH_BYTES],
    size_t count,
    SohLm **out_lm,
    size_t *out_chosen_index) {
    if (out_lm == NULL) {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    *out_lm = NULL;
    if (out_chosen_index != NULL) {
        *out_chosen_index = 0u;
    }
    if (paths == NULL || count == 0u) {
        return SOH_STATUS_MODEL;
    }
    int32_t last_st = SOH_STATUS_MODEL;
    for (size_t i = 0u; i < count; ++i) {
        if (paths[i][0] == '\0') {
            continue;
        }
        SohLm *lm = NULL;
        const int32_t st = soh_lm_open(
            SOH_ABI_VERSION,
            (const uint8_t *)paths[i],
            strlen(paths[i]),
            &lm);
        if (st == SOH_STATUS_OK && lm != NULL) {
            *out_lm = lm;
            if (out_chosen_index != NULL) {
                *out_chosen_index = i;
            }
            return SOH_STATUS_OK;
        }
        last_st = st;
    }
    return last_st;
}
