/*
 * soh_ibus_logic.h — Pure, UI-independent host helpers for the Linux IBus host.
 *
 * Isolates key classification, UTF-16 -> Unicode scalar index conversion,
 * surrounding-text left-context slicing, candidate-list paging, and secure
 * content-type policy from GTK/IBus/D-Bus so that every rule can be verified
 * deterministically in a headless C harness against libsoh_ffi.a.
 *
 * Zero raw user text is ever logged or retained across calls.
 */
#ifndef SOH_IBUS_LOGIC_H
#define SOH_IBUS_LOGIC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "soh_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum surrounding-text suffix passed to soh_session_set_context (UTF-8
 * bytes, bounded on UTF-8 character boundaries). Matches the core's context
 * window while keeping IPC/copy overhead negligible. */
#define SOH_IBUS_MAX_CONTEXT_BYTES 1024u

/* Maximum candidate rows displayed per IBusLookupTable page (digits 1..9). */
#define SOH_IBUS_PAGE_SIZE 9u

/* Default feature mask when not in a password/PIN/private field and personal
 * learning is enabled. */
#define SOH_IBUS_FEATURES_ALL                                                       \
    (SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION |                    \
     SOH_FEATURE_LM_RERANK | SOH_FEATURE_PERSONAL_LEARNING)

/* Feature mask when personal learning is toggled off by the user. */
#define SOH_IBUS_FEATURES_NO_LEARNING                                               \
    (SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION |                    \
     SOH_FEATURE_LM_RERANK)

/* Abstracted IBus keyval constants (X11/IBus keysyms, matching <ibuskeysyms.h>).
 * Defined here so pure logic and headless tests do not need <ibus.h>. */
#define SOH_XKB_BackSpace          0xff08u
#define SOH_XKB_Tab                0xff09u
#define SOH_XKB_Return             0xff0du
#define SOH_XKB_Escape             0xff1bu
#define SOH_XKB_Delete             0xffffu
#define SOH_XKB_Home               0xff50u
#define SOH_XKB_Left               0xff51u
#define SOH_XKB_Up                 0xff52u
#define SOH_XKB_Right              0xff53u
#define SOH_XKB_Down               0xff54u
#define SOH_XKB_Page_Up            0xff55u
#define SOH_XKB_Page_Down          0xff56u
#define SOH_XKB_End                0xff57u
#define SOH_XKB_ISO_Left_Tab       0xfe20u
#define SOH_XKB_space              0x0020u
#define SOH_XKB_KP_Space           0xff80u
#define SOH_XKB_KP_Tab             0xff89u
#define SOH_XKB_KP_Enter           0xff8du
#define SOH_XKB_KP_Home            0xff95u
#define SOH_XKB_KP_Left            0xff96u
#define SOH_XKB_KP_Up              0xff97u
#define SOH_XKB_KP_Right           0xff98u
#define SOH_XKB_KP_Down            0xff99u
#define SOH_XKB_KP_Page_Up         0xff9au
#define SOH_XKB_KP_Page_Down       0xff9bu
#define SOH_XKB_KP_End             0xff9cu
#define SOH_XKB_KP_Delete          0xff9fu
#define SOH_XKB_KP_0               0xffb0u
#define SOH_XKB_KP_9               0xffb9u
#define SOH_XKB_F6                 0xffc3u
#define SOH_XKB_F7                 0xffc4u
#define SOH_XKB_F8                 0xffc5u
#define SOH_XKB_F9                 0xffc6u
#define SOH_XKB_F10                0xffc7u
#define SOH_XKB_Zenkaku_Hankaku    0xff2au
#define SOH_XKB_Henkan             0xff23u
#define SOH_XKB_Muhenkan           0xff22u
#define SOH_XKB_Hiragana_Katakana  0xff27u
#define SOH_XKB_Hiragana           0xff25u
#define SOH_XKB_Katakana           0xff26u
#define SOH_XKB_Romaji             0xff24u
#define SOH_XKB_Eisu_Shift         0xff2fu
#define SOH_XKB_Eisu_toggle        0xff30u

/* IBus modifier masks (matching IBusModifierType). */
#define SOH_IBUS_SHIFT_MASK        (1u << 0)
#define SOH_IBUS_LOCK_MASK         (1u << 1)
#define SOH_IBUS_CONTROL_MASK      (1u << 2)
#define SOH_IBUS_MOD1_MASK         (1u << 3)  /* Alt / Option */
#define SOH_IBUS_SUPER_MASK        (1u << 26)
#define SOH_IBUS_META_MASK         (1u << 28)
#define SOH_IBUS_RELEASE_MASK      (1u << 30)

/* IBus input purpose / hints values (matching IBusInputPurpose / IBusInputHints). */
#define SOH_IBUS_PURPOSE_PASSWORD   8u
#define SOH_IBUS_PURPOSE_PIN        9u
#define SOH_IBUS_HINT_PRIVATE       (1u << 11)
#define SOH_IBUS_HINT_HIDDEN_TEXT   (1u << 12)

typedef enum SohIBusActionKind {
    SOH_ACTION_IGNORE = 0,       /* Pass through untouched (release, bare modifier) */
    SOH_ACTION_CORE_KEY = 1,     /* Dispatch `key_event` to soh_session_handle_key */
    SOH_ACTION_TOGGLE_MODE = 2,  /* Toggle HIRAGANA <-> DIRECT */
    SOH_ACTION_SET_HIRAGANA = 3, /* Switch to HIRAGANA */
    SOH_ACTION_SET_DIRECT = 4,   /* Switch to DIRECT */
    SOH_ACTION_PICK_DIGIT = 5,   /* Pick candidate 1..9 on current page (1-based) */
    SOH_ACTION_PAGE_UP = 6,      /* Previous candidate page while lookup visible */
    SOH_ACTION_PAGE_DOWN = 7,    /* Next candidate page while lookup visible */
} SohIBusActionKind;

typedef struct SohIBusAction {
    SohIBusActionKind kind;
    SohKeyEvent key_event;
    uint32_t digit; /* 1..9 when kind == SOH_ACTION_PICK_DIGIT */
} SohIBusAction;

/* True when the IBus content type represents a password, PIN, private, or
 * hidden-text input field where work context, LM reranking, and personal
 * learning must be fully disabled (5-layer cutoff). */
bool soh_ibus_is_secure_content(uint32_t purpose, uint32_t hints);

/* Per-engine focus/security/surrounding lifecycle state.
 *
 * Wayland text-input-v3 / GNOME Shell can deliver `set_content_type` (e.g.
 * PASSWORD) or `set_surrounding_text` immediately BEFORE `focus_in`, whereas
 * many clients never emit either callback when focusing a normal field after a
 * password or surrounding-capable field. Resetting on `focus_out` and `disable`
 * (and preserving across `focus_in` and `enable`) prevents both sticky
 * secure-field lockouts and cross-window surrounding-text leaks without
 * dropping Wayland pre-focus signals. */
typedef struct SohIBusFocusState {
    bool secure_field;
    bool client_supports_surrounding;
} SohIBusFocusState;

/* Initializes focus state to non-secure with no surrounding-text capability. */
void soh_ibus_focus_state_init(SohIBusFocusState *state);

/* Focus gained: intentionally preserves `secure_field` and
 * `client_supports_surrounding` so pre-focus_in Wayland signals survive. */
void soh_ibus_focus_state_on_focus_in(SohIBusFocusState *state);

/* Focus lost: resets both `secure_field` and `client_supports_surrounding`. */
void soh_ibus_focus_state_on_focus_out(SohIBusFocusState *state);

/* Engine enabled: intentionally preserves pre-enable signals. */
void soh_ibus_focus_state_on_enable(SohIBusFocusState *state);

/* Engine disabled: resets both `secure_field` and `client_supports_surrounding`. */
void soh_ibus_focus_state_on_disable(SohIBusFocusState *state);

/* Updates `secure_field` from IBus content type. Returns true if the secure
 * state changed. */
bool soh_ibus_focus_state_on_set_content_type(SohIBusFocusState *state,
                                              uint32_t purpose,
                                              uint32_t hints);

/* Updates `client_supports_surrounding` when IBus delivers surrounding text. */
void soh_ibus_focus_state_on_set_surrounding_text(SohIBusFocusState *state,
                                                  bool has_text);

/* True when `keyval` is a bare modifier key (Shift/Ctrl/Alt/Super/CapsLock/etc.)
 * that must never be forwarded as SOH_KEY_OTHER. */
bool soh_ibus_is_modifier_keyval(uint32_t keyval);

/* Translates an IBus (keyval, state, unicode_scalar) press into a host action.
 * `unicode_scalar` is the result of ibus_keyval_to_unicode(keyval) (0 if none).
 * `session_state` is SOH_STATE_*; `candidates_visible` is true when the lookup
 * table is currently displayed for the focused segment. */
SohIBusAction soh_ibus_classify_key(uint32_t keyval,
                                    uint32_t state,
                                    uint32_t unicode_scalar,
                                    uint32_t session_state,
                                    bool candidates_visible);

/* True when a core key event will trigger conversion from COMPOSING (so the
 * host should refresh surrounding text right before dispatching it). */
bool soh_ibus_triggers_conversion(uint32_t session_state,
                                  const SohKeyEvent *event);

/* Converts a UTF-16 code-unit offset inside UTF-8 text (`utf8`, `len_bytes`)
 * into a Unicode scalar value (character) index as required by IBusText /
 * IBusAttrList / cursor_pos. Clamps safely at the end of valid UTF-8. */
uint32_t soh_utf16_offset_to_char_index(const uint8_t *utf8,
                                        size_t len_bytes,
                                        uint32_t utf16_offset);

/* Returns the number of Unicode scalar values in UTF-8 text. */
uint32_t soh_utf8_char_count(const uint8_t *utf8, size_t len_bytes);

/* Extracts the bounded UTF-8 left-context slice strictly BEFORE the caret from
 * an IBus surrounding-text string. `cursor_chars` and `anchor_chars` are
 * Unicode character indices; the minimum is used as the caret position.
 * Sets `*out_ptr` (pointing inside `utf8`) and `*out_len_bytes` (<= max_bytes,
 * starting on a valid UTF-8 character boundary). */
void soh_ibus_slice_left_context(const uint8_t *utf8,
                                 size_t utf8_len_bytes,
                                 uint32_t cursor_chars,
                                 uint32_t anchor_chars,
                                 size_t max_bytes,
                                 const uint8_t **out_ptr,
                                 size_t *out_len_bytes);

/* Computes the target candidate index for Page Up / Page Down navigation. */
uint32_t soh_ibus_page_step(uint32_t selected_index,
                            uint32_t candidate_count,
                            uint32_t page_size,
                            bool forward);

/* Computes the 0-based candidate index for a 1-based digit (1..page_size) on
 * the currently visible page. Returns false if out of range. */
bool soh_ibus_page_digit_index(uint32_t selected_index,
                               uint32_t candidate_count,
                               uint32_t page_size,
                               uint32_t digit_1_based,
                               uint32_t *out_index);

/* Computes the default OpenBLAS thread cap for a host with `ncpu` online CPUs:
 * `1` when `ncpu < 4`, otherwise `clamp(ncpu / 2, 1, 6)`. */
int soh_ibus_default_blas_threads(long ncpu);

/* Maximum number of candidate data-file paths and maximum UTF-8 byte length
 * (including NUL) produced by soh_ibus_build_data_candidates. */
#define SOH_IBUS_MAX_DATA_CANDIDATES 6u
#define SOH_IBUS_MAX_PATH_BYTES      1024u

/* Fixed-size NUL-terminated candidate path slot (wrapped in a struct so
 * `SohIBusPathSlot *` converts cleanly to `const SohIBusPathSlot *` under
 * strict ISO C11 `-Wpedantic` in both GCC and Clang). */
typedef struct SohIBusPathSlot {
    char path[SOH_IBUS_MAX_PATH_BYTES];
} SohIBusPathSlot;

/* Populates `out_paths` with deduplicated candidate paths for `filename`
 * (e.g. "system.sohdict" or "system.sohlm") in deterministic priority order:
 *   1. Explicit `env_override` ($SOH_DICT_PATH / $SOH_LM_PATH), if non-empty.
 *   2. Sibling `<prefix>/share/soh/<filename>` when `exe_path` resides in
 *      `<prefix>/libexec/<bin>` (ensuring `/usr/libexec/ibus-engine-soh` from
 *      the `.deb` package prefers `/usr/share/soh` over stale files in
 *      `~/.local/share/soh` or `/usr/local/share/soh`).
 *   3. `$XDG_DATA_HOME/soh/<filename>` (if `xdg_data_home` is non-empty), else
 *      `$HOME/.local/share/soh/<filename>` (if `home_dir` is non-empty).
 *   4. `<default_datadir>/<filename>` (if `default_datadir` is non-empty).
 *   5. `/usr/share/soh/<filename>`.
 * Performs zero file or environment I/O. Returns the number of paths written. */
size_t soh_ibus_build_data_candidates(
    const char *env_override,
    const char *exe_path,
    const char *xdg_data_home,
    const char *home_dir,
    const char *default_datadir,
    const char *filename,
    SohIBusPathSlot out_paths[SOH_IBUS_MAX_DATA_CANDIDATES]);

/* Tries each path in `paths[0..count)` via soh_engine_new_with_dictionary
 * until one succeeds with SOH_STATUS_OK. Sets `*out_chosen_index` (when
 * non-NULL) to the winning slot and returns SOH_STATUS_OK, or returns the last
 * error status (SOH_STATUS_DICTIONARY when `count == 0`) with `*out_engine = NULL`. */
int32_t soh_ibus_open_engine_from_candidates(
    const SohIBusPathSlot *paths,
    size_t count,
    SohEngine **out_engine,
    size_t *out_chosen_index);

/* Tries each path in `paths[0..count)` via soh_lm_open until one succeeds with
 * SOH_STATUS_OK. Sets `*out_chosen_index` (when non-NULL) to the winning slot
 * and returns SOH_STATUS_OK, or returns the last error status
 * (SOH_STATUS_MODEL when `count == 0`) with `*out_lm = NULL`. */
int32_t soh_ibus_open_lm_from_candidates(
    const SohIBusPathSlot *paths,
    size_t count,
    SohLm **out_lm,
    size_t *out_chosen_index);

#ifdef __cplusplus
}
#endif

#endif /* SOH_IBUS_LOGIC_H */
