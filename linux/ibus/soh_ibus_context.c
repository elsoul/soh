/*
 * soh_ibus_context.c — Pure C11 focus/security state, UTF-16 <-> Unicode
 * scalar conversion, surrounding-text left-context slicing, and multi-path
 * dictionary/LM candidate resolution for the Linux IBus host.
 *
 * No GLib/IBus runtime dependency, no direct file/network I/O, no text logging.
 */
#include "soh_ibus_logic.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

bool soh_ibus_is_secure_content(uint32_t purpose, uint32_t hints) {
    if (purpose == SOH_IBUS_PURPOSE_PASSWORD || purpose == SOH_IBUS_PURPOSE_PIN) {
        return true;
    }
    return (hints & (SOH_IBUS_HINT_PRIVATE | SOH_IBUS_HINT_HIDDEN_TEXT)) != 0u;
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

/* Advances `*pos` across one UTF-8 character and returns its UTF-16 code-unit
 * width (1 for BMP, 2 for supplementary planes U+10000..U+10FFFF). */
static uint32_t step_utf8_char(const uint8_t *utf8, size_t len_bytes, size_t *pos) {
    const uint8_t b0 = utf8[*pos];
    size_t seq_len = 1u;
    uint32_t utf16_units = 1u;
    if ((b0 & 0x80u) == 0x00u) {
        seq_len = 1u;
    } else if ((b0 & 0xe0u) == 0xc0u) {
        seq_len = 2u;
    } else if ((b0 & 0xf0u) == 0xe0u) {
        seq_len = 3u;
    } else if ((b0 & 0xf8u) == 0xf0u) {
        seq_len = 4u;
        utf16_units = 2u;
    }
    *pos = (*pos + seq_len > len_bytes) ? len_bytes : (*pos + seq_len);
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

static size_t strip_trailing_slashes_len(const char *s) {
    size_t len = strlen(s);
    while (len > 1u && s[len - 1u] == '/') {
        len -= 1u;
    }
    return len;
}

static void push_unique_path(
    SohIBusPathSlot out_paths[SOH_IBUS_MAX_DATA_CANDIDATES],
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
        if (strcmp(out_paths[i].path, full_path) == 0) {
            return;
        }
    }
    memcpy(out_paths[*inout_count].path, full_path, len + 1u);
    *inout_count += 1u;
}

static void push_joined_dir_file(
    SohIBusPathSlot out_paths[SOH_IBUS_MAX_DATA_CANDIDATES],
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
    if (dir_len + slash1 + sub_len + slash2 + file_len >= SOH_IBUS_MAX_PATH_BYTES) {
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
    SohIBusPathSlot out_paths[SOH_IBUS_MAX_DATA_CANDIDATES]) {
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
                push_joined_dir_file(out_paths, &count, exe_path,
                                     dir_len - suffix_len, "share/soh", filename);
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
    const SohIBusPathSlot *paths,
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
        if (paths[i].path[0] == '\0') {
            continue;
        }
        SohEngine *eng = NULL;
        const int32_t st = soh_engine_new_with_dictionary(
            SOH_ABI_VERSION, (const uint8_t *)paths[i].path,
            strlen(paths[i].path), &eng);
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
    const SohIBusPathSlot *paths,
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
        if (paths[i].path[0] == '\0') {
            continue;
        }
        SohLm *lm = NULL;
        const int32_t st = soh_lm_open(
            SOH_ABI_VERSION, (const uint8_t *)paths[i].path,
            strlen(paths[i].path), &lm);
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
