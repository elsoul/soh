/*
 * soh_core.h — C ABI between the Soh conversion core and a native host.
 *
 * This header is the single shared boundary. It is hand-written and owned by
 * the integration lead; the core implements it and the macOS host consumes
 * it. Propose changes to the owner instead of editing it in place. The prose
 * contract lives in docs/architecture/core-boundary.md.
 *
 * Summary of the rules (the document is authoritative):
 *  - The core owns the composition state (reading, caret, preedit, segments,
 *    candidates, selection, input mode). The host renders what the core
 *    returns and keeps no parallel state machine.
 *  - Text crosses the boundary as UTF-8 with an explicit byte length and no
 *    NUL terminator. Positions and ranges inside text cross the boundary in
 *    UTF-16 code units only (fields ending in `_utf16`). Byte offsets never
 *    cross the boundary.
 *  - Borrowed pointers (SohStr) point into memory owned by the session. They
 *    stay valid until the next call that takes the same session, other than
 *    soh_session_candidate, soh_session_segment and soh_session_snapshot.
 *    Copy before calling again.
 *  - Calls for one session must be serialized by the host. Different sessions
 *    may run on different threads. SohEngine is immutable and thread-safe.
 *  - Only soh_engine_new_with_dictionary, soh_lm_open, soh_learner_open_file,
 *    soh_learner_save_file, and soh_learner_delete_file touch the file system,
 *    and only for the explicit dictionary, language model, or personal
 *    learning path they are given. No session function blocks on file I/O, the
 *    network, or background work, and none logs text.
 *  - Panics never unwind across this boundary. A caught panic returns
 *    SOH_STATUS_PANIC and poisons the session until soh_session_cancel.
 */
#ifndef SOH_CORE_H
#define SOH_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped on any incompatible change to this header. */
#define SOH_ABI_VERSION 6u

/* ---- Status codes (int32_t return values) ------------------------------ */
#define SOH_STATUS_OK 0
/* Null pointer, unknown key kind or input mode, invalid Unicode scalar,
 * invalid UTF-8, index out of range. */
#define SOH_STATUS_INVALID_ARGUMENT 1
/* A panic was caught during this call. The session is poisoned: every later
 * call returns SOH_STATUS_POISONED until soh_session_cancel resets it (or the
 * session is freed). */
#define SOH_STATUS_PANIC 2
#define SOH_STATUS_POISONED 3
/* An engine constructor was called with an ABI version the core does not
 * implement. */
#define SOH_STATUS_ABI_MISMATCH 4
/* soh_session_select_candidate or soh_session_choose_candidate named a
 * candidate list that is no longer current, or an id that is not in it.
 * Nothing changed. */
#define SOH_STATUS_STALE 5
/* soh_engine_new_with_dictionary could not open the file, or the file is not
 * a dictionary this core can read. No engine was created. */
#define SOH_STATUS_DICTIONARY 6
/* soh_session_reconvert could not start: the session is not idle, the input
 * mode is not hiragana, the text is empty or too long, or no reading could
 * be derived for it. Nothing changed. */
#define SOH_STATUS_UNSUPPORTED 7
/* soh_lm_open could not open the file, or the file is not a compiled language
 * model this core can read. No model was created. */
#define SOH_STATUS_MODEL 8
/* soh_learner_open_file, soh_learner_save_file, or soh_learner_delete_file
 * could not access the file, or the file is not a valid personal learning
 * store this core can read. */
#define SOH_STATUS_STORAGE 9

/* Whenever a function returns anything other than SOH_STATUS_OK, a non-NULL
 * output is filled with zeroes (handled == 0, empty strings, NULL handles). */

/* ---- Session states ----------------------------------------------------- */
#define SOH_STATE_IDLE 0u       /* no composition; preedit is empty */
#define SOH_STATE_COMPOSING 1u  /* romaji/kana preedit with a caret, no segments */
#define SOH_STATE_CONVERTING 2u /* one or more converted segments are shown */

/* ---- Input modes -------------------------------------------------------- */
/* Romaji input that composes Japanese text. The mode of a new session. */
#define SOH_INPUT_MODE_HIRAGANA 1u
/* Every key is left to the client application (handled == 0). The session is
 * always idle in this mode. */
#define SOH_INPUT_MODE_DIRECT 2u

/* ---- Key events ---------------------------------------------------------- */
#define SOH_KEY_CHAR 1u /* printable character; see SohKeyEvent.codepoint */
#define SOH_KEY_SPACE 2u
#define SOH_KEY_ENTER 3u
#define SOH_KEY_ESCAPE 4u
#define SOH_KEY_BACKSPACE 5u
#define SOH_KEY_TAB 6u
#define SOH_KEY_LEFT 7u
#define SOH_KEY_RIGHT 8u
#define SOH_KEY_UP 9u
#define SOH_KEY_DOWN 10u
#define SOH_KEY_DELETE_FORWARD 11u
#define SOH_KEY_HOME 12u
#define SOH_KEY_END 13u
#define SOH_KEY_OTHER 255u /* any key the host cannot classify */

#define SOH_MOD_SHIFT 1u
#define SOH_MOD_CONTROL 2u
#define SOH_MOD_OPTION 4u
#define SOH_MOD_COMMAND 8u
#define SOH_MOD_CAPS_LOCK 16u

typedef struct SohKeyEvent {
    uint32_t kind;      /* SOH_KEY_* */
    /* For SOH_KEY_CHAR: the Unicode scalar value the key produces with Shift
     * applied and Control/Option/Command ignored (Control+H is U+0068 with
     * SOH_MOD_CONTROL, not U+0008). Ignored for every other kind.
     * SOH_KEY_CHAR with U+0020 is treated as SOH_KEY_SPACE, and with a
     * control character (U+0000-001F, U+007F-009F) as SOH_KEY_OTHER. The host
     * must not pass function-key code points (U+F700-F8FF) as SOH_KEY_CHAR.
     * Without Control/Option/Command the value is what the key actually
     * types, Caps Lock included (a letter typed with Caps Lock on arrives
     * upper case). SOH_MOD_CAPS_LOCK never changes how the core reads it.
     * A key that types several characters is passed as one event per
     * character, in order. */
    uint32_t codepoint;
    uint32_t modifiers; /* bitwise OR of SOH_MOD_* */
} SohKeyEvent;

/* ---- Borrowed text ------------------------------------------------------- */
typedef struct SohStr {
    const uint8_t *ptr; /* UTF-8, not NUL-terminated; may be NULL when len_bytes == 0 */
    size_t len_bytes;
} SohStr;

/* ---- Response: the full composition state after a call ------------------- */

/* SohResponse.flags */
/* The host should show the candidate list of the focused segment. Clear right
 * after a conversion starts, after the focus moves and after a segment is
 * resized; set once the user steps through or selects candidates. */
#define SOH_RESPONSE_SHOW_CANDIDATES 1u
/* The conversion was started by soh_session_reconvert: the first marked text
 * replaces the client's selection, and Escape restores the original text. */
#define SOH_RESPONSE_RECONVERTING 2u

typedef struct SohResponse {
    /* 1: Soh consumed the event. 0: after applying commit, preedit and
     * candidates from this response, the host must let the client application
     * handle the original event. In SOH_STATE_IDLE a response with handled == 0
     * changes nothing. While composing or converting, an event that Soh does
     * not define with Control, Option or Command commits what is displayed
     * (commit is non-empty, state becomes SOH_STATE_IDLE) and is then passed
     * through with handled == 0. Always 1 for commit/cancel/select/choose/
     * set-input-mode/reconvert calls and 0 for soh_session_snapshot. */
    uint32_t handled;
    uint32_t state; /* SOH_STATE_* after the call */
    /* Increases whenever preedit, caret, segments, candidate list, selection
     * or input mode changes. Never decreases within a session. Reserved for
     * rejecting stale asynchronous results in later milestones. */
    uint64_t generation;
    /* Text the host must insert into the client now, before applying preedit.
     * Empty when there is nothing to commit. */
    SohStr commit;
    /* The complete marked text to show after the call. Empty means the host
     * must clear any marked text. */
    SohStr preedit;
    uint32_t preedit_len_utf16; /* length of preedit in UTF-16 code units */
    /* Caret offset in preedit, 0..=preedit_len_utf16. While composing it is
     * where the next character is inserted. While converting it is the end
     * of the preedit. */
    uint32_t caret_utf16;
    /* The focused segment (highlight). focus_len_utf16 is 0 unless
     * state == SOH_STATE_CONVERTING. Always inside the preedit. */
    uint32_t focus_start_utf16;
    uint32_t focus_len_utf16;
    /* The candidate list of the focused segment. Nonzero while converting,
     * 0 otherwise. A list keeps its id, content and order for as long as its
     * segment exists; ids are never reused in a session. */
    uint64_t candidate_list_id;
    uint32_t candidate_count; /* 0 when not converting */
    uint32_t selected_index;  /* display index, valid when candidate_count > 0 */
    uint32_t segment_count;   /* 0 unless state == SOH_STATE_CONVERTING */
    uint32_t focused_segment; /* index, valid when segment_count > 0 */
    uint32_t input_mode;      /* SOH_INPUT_MODE_* after the call */
    uint32_t flags;           /* bitwise OR of SOH_RESPONSE_* */
} SohResponse;

/* ---- Segments ------------------------------------------------------------ */
typedef struct SohSegment {
    SohStr text;    /* the selected candidate of this segment, as shown */
    SohStr reading; /* the part of the reading this segment covers */
    uint32_t start_utf16; /* offset of text in the preedit */
    uint32_t len_utf16;   /* length of text in UTF-16 code units */
} SohSegment;

/* ---- Candidates ---------------------------------------------------------- */
#define SOH_CANDIDATE_SOURCE_BASE_VOCABULARY 1u /* one entry of the base dictionary */
#define SOH_CANDIDATE_SOURCE_COMPOSED 2u        /* several dictionary entries joined */
#define SOH_CANDIDATE_SOURCE_KANA_FALLBACK 3u   /* the reading itself: hiragana, or the
                                                 * digits, letters and symbols as typed */
#define SOH_CANDIDATE_SOURCE_KATAKANA_FALLBACK 4u
#define SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY 5u /* candidate derived from work context */
/* The reading or the typed keys in another width or script: half-width
 * katakana, full-width and half-width alphanumerics, full-width digits,
 * half-width punctuation, kanji numerals. */
#define SOH_CANDIDATE_SOURCE_CHARACTER_FORM 6u

typedef struct SohCandidate {
    /* Identifies this candidate inside its list. Stable for the life of the
     * list and independent of display order. */
    uint64_t id;
    SohStr text;    /* surface that would be committed for the segment */
    /* The reading of the focused segment: hiragana, plus any characters that
     * were typed but do not form kana. */
    SohStr reading;
    uint32_t source; /* SOH_CANDIDATE_SOURCE_* */
    uint32_t reserved; /* 0 */
} SohCandidate;

#if UINTPTR_MAX == 0xffffffffffffffffu
#ifdef __cplusplus
#define SOH_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SOH_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
SOH_STATIC_ASSERT(sizeof(SohKeyEvent) == 12, "SohKeyEvent layout");
SOH_STATIC_ASSERT(sizeof(SohStr) == 16, "SohStr layout");
SOH_STATIC_ASSERT(sizeof(SohResponse) == 96, "SohResponse layout");
SOH_STATIC_ASSERT(sizeof(SohSegment) == 40, "SohSegment layout");
SOH_STATIC_ASSERT(sizeof(SohCandidate) == 48, "SohCandidate layout");
#endif

typedef struct SohEngine SohEngine;   /* dictionary and tables; immutable */
typedef struct SohSession SohSession; /* one input session; not thread-safe */
typedef struct SohLm SohLm;           /* compiled local small LM; immutable */
typedef struct SohLearner SohLearner; /* controllable personal learning store; thread-safe */

/* Non-text summary of a personal learning store, safe to log or inspect. */
typedef struct SohLearnerStats {
    uint32_t unigram_count; /* bounded learned reading -> surface entries */
    uint32_t pair_count;    /* bounded learned (prev_surface, reading) -> surface entries */
    uint64_t revision;      /* monotonically increases on every mutation */
} SohLearnerStats;

#if UINTPTR_MAX == 0xffffffffffffffffu
SOH_STATIC_ASSERT(sizeof(SohLearnerStats) == 16, "SohLearnerStats layout");
#endif

/* Returns SOH_ABI_VERSION of the linked core. Never fails. */
uint32_t soh_abi_version(void);

/* Creates an engine that uses only the small synthetic dictionary compiled
 * into the core. Pass SOH_ABI_VERSION from this header. On success
 * *out_engine is non-NULL and must be released with soh_engine_free. Performs
 * no file or network I/O. This is the engine the acceptance cases for input
 * operations run against, and the host's fallback when the system dictionary
 * cannot be loaded. */
int32_t soh_engine_new(uint32_t abi_version, SohEngine **out_engine);

/* Creates an engine from a compiled system dictionary file. `path` is the
 * UTF-8 path of the file, `path_len_bytes` its length without a terminator.
 * This is the only function that touches the file system. It opens that one
 * file read-only and does not write anywhere. Call it when the host starts,
 * never while a key is being handled. Returns SOH_STATUS_DICTIONARY when the
 * file cannot be opened or is not a dictionary this core can read; the host
 * then falls back to soh_engine_new so that input keeps working. */
int32_t soh_engine_new_with_dictionary(uint32_t abi_version, const uint8_t *path,
                                       size_t path_len_bytes, SohEngine **out_engine);

/* Writes a short label that identifies the engine's dictionary (for example
 * the built-in one, or the data revision recorded in a dictionary file) to
 * *out. The text is owned by the engine and valid until soh_engine_free. It
 * never contains user text and may be logged. */
int32_t soh_engine_dictionary_label(const SohEngine *engine, SohStr *out);

/* Releases the host's reference. NULL is allowed. Sessions created from the
 * engine stay valid; they keep what they need alive. */
void soh_engine_free(SohEngine *engine);

/* Creates an input session in SOH_STATE_IDLE and SOH_INPUT_MODE_HIRAGANA.
 * One session belongs to exactly one host input context and is never shared
 * between text fields. */
int32_t soh_session_new(const SohEngine *engine, SohSession **out_session);

/* Destroys the session and everything borrowed from it. NULL is allowed.
 * Does not commit anything: call soh_session_commit first if the displayed
 * text must be kept. */
void soh_session_free(SohSession *session);

/* Feeds one key event and writes the resulting state to *out. */
int32_t soh_session_handle_key(SohSession *session, const SohKeyEvent *event,
                               SohResponse *out);

/* Commits the composition and goes to SOH_STATE_IDLE. While composing, a
 * trailing `n` is committed as ん, exactly as Enter does; everything else is
 * committed as displayed. While converting, the selected candidate of every
 * segment is committed. Used for focus loss, input source switch, and the
 * host's commitComposition request. out->commit is empty when the session
 * was idle. */
int32_t soh_session_commit(SohSession *session, SohResponse *out);

/* Discards the composition without committing and goes to SOH_STATE_IDLE.
 * Accepted on a poisoned session, which it resets. The input mode is kept. */
int32_t soh_session_cancel(SohSession *session, SohResponse *out);

/* Writes the current state to *out without changing it. out->commit is empty
 * and out->handled is 0. Does not invalidate borrowed pointers. */
int32_t soh_session_snapshot(const SohSession *session, SohResponse *out);

/* Switches the input mode. A composition in progress is committed first, as
 * by soh_session_commit, and returned in out->commit. Setting the mode the
 * session is already in changes nothing. SOH_STATUS_INVALID_ARGUMENT for an
 * unknown mode. */
int32_t soh_session_set_input_mode(SohSession *session, uint32_t mode,
                                   SohResponse *out);

/* Selects a candidate of the focused segment by id (for example after a
 * pointer click). The session stays in SOH_STATE_CONVERTING, the focus does
 * not move, and the list order is unchanged. Returns SOH_STATUS_STALE when
 * list_id is not the focused segment's list or the id is unknown. */
int32_t soh_session_select_candidate(SohSession *session, uint64_t list_id,
                                     uint64_t candidate_id, SohResponse *out);

/* Selects a candidate of the focused segment by id and moves on: the focus
 * goes to the next segment, or, when the focused segment is the last one,
 * the whole composition is committed (out->commit, SOH_STATE_IDLE). Used for
 * picking a candidate by its number. Returns SOH_STATUS_STALE as above. */
int32_t soh_session_choose_candidate(SohSession *session, uint64_t list_id,
                                     uint64_t candidate_id, SohResponse *out);

/* Reads the candidate at a display index of the focused segment's list. Does
 * not invalidate borrowed pointers. SOH_STATUS_INVALID_ARGUMENT when index
 * is out of range or the session is not converting. */
int32_t soh_session_candidate(const SohSession *session, uint32_t index,
                              SohCandidate *out);

/* Reads the segment at an index, 0..segment_count-1, left to right. Does not
 * invalidate borrowed pointers. SOH_STATUS_INVALID_ARGUMENT when index is out
 * of range or the session is not converting. */
int32_t soh_session_segment(const SohSession *session, uint32_t index,
                            SohSegment *out);

/* ---- Optional session features (default: 0 = M2 stateless baseline) ------ */
/* Use work context supplied via soh_session_set_context for candidate
 * generation (SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY) and bounded ranking
 * boosts. Disabled by default so baseline tests and ablations are pure. */
#define SOH_FEATURE_WORK_CONTEXT 1u
/* Remember explicit candidate choices within the session (in memory only,
 * never persisted, never triggered by forced commits or cancellations). */
#define SOH_FEATURE_SESSION_ADAPTATION 2u
/* Rerank top-K reading-constrained whole-sentence lattice paths with the
 * local small language model attached via soh_session_set_lm (M3-B). When no
 * model is attached or scoring exceeds its time budget, conversion falls back
 * immediately to the base lattice + ranking result. Disabled by default. */
#define SOH_FEATURE_LM_RERANK 4u
/* Use the shared SohLearner attached via soh_session_set_learner to rank
 * conversions and record explicit non-script-form user choices (M4). Never
 * triggered by forced commits, cancellations, or script-form keys, and
 * disabled in Secure Event Input. Disabled by default. */
#define SOH_FEATURE_PERSONAL_LEARNING 8u

/* Starts converting text that is already in the client, at the user's
 * explicit request. `text` is the client's selected text as UTF-8. On success
 * the session is in SOH_STATE_CONVERTING with SOH_RESPONSE_RECONVERTING set,
 * and the host shows the preedit in place of the selection. Returns
 * SOH_STATUS_UNSUPPORTED, changing nothing, when the conversion cannot start
 * (see the status code). The text is kept only in the session. */
int32_t soh_session_reconvert(SohSession *session, const uint8_t *text,
                              size_t text_len_bytes, SohResponse *out);

/* Enables or disables optional session features (bitwise OR of SOH_FEATURE_*).
 * A new session starts with 0. Returns SOH_STATUS_INVALID_ARGUMENT on unknown
 * flag bits. Never changes an open candidate list while converting. */
int32_t soh_session_set_features(SohSession *session, uint32_t feature_flags);

/* Supplies a UTF-8 snapshot of surrounding/work text for `scope_id` (e.g.
 * text before the caret in the active field). Kept strictly in session memory.
 * Changing `scope_id` replaces any prior scope's context; empty text clears
 * context. Overlong text is truncated to a bounded trailing suffix on UTF-8
 * scalar boundaries. Never changes an open candidate list while converting. */
int32_t soh_session_set_context(SohSession *session, uint64_t scope_id,
                                const uint8_t *text, size_t text_len_bytes);

/* Clears any work context stored in the session. Never changes an open
 * candidate list while converting. */
int32_t soh_session_clear_context(SohSession *session);

/* Clears any explicit-selection adaptation stored in the session. Never
 * changes an open candidate list while converting. */
int32_t soh_session_clear_adaptation(SohSession *session);

/* ---- Local small language model reranker (M3-B) -------------------------- */

/* Opens a compiled local small language model file (`.sohlm`) read-only.
 * `path` is the UTF-8 path of the file, `path_len_bytes` its length without a
 * terminator. Pass SOH_ABI_VERSION from this header. On success *out_lm is
 * non-NULL, immutable, thread-safe, and must be released with soh_lm_free.
 * Call this on a background thread or at startup, never on a key event.
 * Returns SOH_STATUS_ABI_MISMATCH on version mismatch,
 * SOH_STATUS_INVALID_ARGUMENT on null/invalid UTF-8, or SOH_STATUS_MODEL when
 * the file cannot be opened or fails checksum/format validation. */
int32_t soh_lm_open(uint32_t abi_version, const uint8_t *path,
                    size_t path_len_bytes, SohLm **out_lm);

/* Writes a short ASCII label identifying the loaded language model to *out.
 * Owned by `lm` and valid until soh_lm_free. Never contains user text and may
 * be logged. */
int32_t soh_lm_label(const SohLm *lm, SohStr *out);

/* Releases the host's reference to `lm`. NULL is allowed. Sessions that have
 * `lm` attached keep what they need alive. */
void soh_lm_free(SohLm *lm);

/* Attaches an immutable language model `lm` to `session`, or detaches any
 * attached model when `lm` is NULL. Used only on subsequent conversions when
 * SOH_FEATURE_LM_RERANK is enabled. Never changes an open candidate list while
 * converting. */
int32_t soh_session_set_lm(SohSession *session, const SohLm *lm);

/* ---- Controllable on-device personal learning (M4) ----------------------- */

/* Creates an empty in-memory personal learning store. Pass SOH_ABI_VERSION.
 * Performs no file I/O. Thread-safe and shareable across sessions. Release
 * with soh_learner_free. */
int32_t soh_learner_new(uint32_t abi_version, SohLearner **out_learner);

/* Opens and validates a `.sohlearn` personal learning file read-only. Pass
 * SOH_ABI_VERSION. Call at startup or off the typing path, never on key
 * events. Returns SOH_STATUS_ABI_MISMATCH, SOH_STATUS_INVALID_ARGUMENT, or
 * SOH_STATUS_STORAGE (missing, unreadable, or corrupt file). */
int32_t soh_learner_open_file(uint32_t abi_version, const uint8_t *path,
                              size_t path_len_bytes, SohLearner **out_learner);

/* Atomically writes `learner` to `path` (creating missing parent directories
 * with 0700 and the target file with 0600 permissions on Unix). Call only on
 * a background queue or clean shutdown, never on key events. */
int32_t soh_learner_save_file(const SohLearner *learner, const uint8_t *path,
                              size_t path_len_bytes);

/* Deletes a personal learning file at `path`. Succeeds with SOH_STATUS_OK when
 * the file is already absent; returns SOH_STATUS_STORAGE on I/O errors. */
int32_t soh_learner_delete_file(const uint8_t *path, size_t path_len_bytes);

/* Releases the host's reference to `learner`. NULL is allowed. Sessions that
 * have `learner` attached keep what they need alive. */
void soh_learner_free(SohLearner *learner);

/* Attaches a shared `SohLearner` to `session`, or detaches when `learner` is
 * NULL. Takes effect only on subsequent conversions/commits when
 * SOH_FEATURE_PERSONAL_LEARNING is enabled. Never changes an open candidate
 * list while converting. */
int32_t soh_session_set_learner(SohSession *session, SohLearner *learner);

/* Undoes the most recently recorded learning event in `learner`. Writes 1 to
 * *out_removed if an entry was reverted, 0 if history was empty. Never changes
 * an open candidate list while converting. */
int32_t soh_learner_forget_last(SohLearner *learner, uint32_t *out_removed);

/* Removes all learned unigram and context-pair entries matching `reading`
 * (UTF-8), writing the number of removed entries to *out_removed. Never
 * changes an open candidate list while converting. */
int32_t soh_learner_forget_reading(SohLearner *learner, const uint8_t *reading,
                                   size_t reading_len_bytes,
                                   uint32_t *out_removed);

/* Clears every entry in `learner`. Never changes an open candidate list while
 * converting. */
int32_t soh_learner_clear(SohLearner *learner);

/* Writes non-text counts and mutation revision of `learner` to *out. */
int32_t soh_learner_stats(const SohLearner *learner, SohLearnerStats *out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SOH_CORE_H */
