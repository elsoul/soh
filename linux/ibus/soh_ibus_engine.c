/*
 * soh_ibus_engine.c — Thin IBusEngine implementation over include/soh_core.h.
 *
 * Security & privacy invariants:
 * - Zero network I/O.
 * - Zero direct file I/O (all dictionary, LM, and learner files are opened only
 *   through libsoh_ffi.a).
 * - Zero user text logging (optional --debug logs status codes/counts only).
 * - 5-layer isolation on password/PIN/private content types.
 */
#include "soh_ibus_engine.h"
#include "soh_ibus_logic.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Compile-time ABI guards: ensure pure-C constants in soh_ibus_logic.h never
 * drift from <ibus.h> enum values. */
_Static_assert(SOH_IBUS_PURPOSE_PASSWORD == (uint32_t)IBUS_INPUT_PURPOSE_PASSWORD,
               "SOH_IBUS_PURPOSE_PASSWORD must match IBUS_INPUT_PURPOSE_PASSWORD");
_Static_assert(SOH_IBUS_PURPOSE_PIN == (uint32_t)IBUS_INPUT_PURPOSE_PIN,
               "SOH_IBUS_PURPOSE_PIN must match IBUS_INPUT_PURPOSE_PIN");
_Static_assert(SOH_IBUS_HINT_PRIVATE == (uint32_t)IBUS_INPUT_HINT_PRIVATE,
               "SOH_IBUS_HINT_PRIVATE must match IBUS_INPUT_HINT_PRIVATE");
#ifdef IBUS_CHECK_VERSION
#if IBUS_CHECK_VERSION(1, 5, 34)
_Static_assert(SOH_IBUS_HINT_HIDDEN_TEXT == (uint32_t)IBUS_INPUT_HINT_HIDDEN_TEXT,
               "SOH_IBUS_HINT_HIDDEN_TEXT must match IBUS_INPUT_HINT_HIDDEN_TEXT");
#endif
#endif
_Static_assert(SOH_IBUS_SHIFT_MASK == (uint32_t)IBUS_SHIFT_MASK,
               "SOH_IBUS_SHIFT_MASK must match IBUS_SHIFT_MASK");
_Static_assert(SOH_IBUS_LOCK_MASK == (uint32_t)IBUS_LOCK_MASK,
               "SOH_IBUS_LOCK_MASK must match IBUS_LOCK_MASK");
_Static_assert(SOH_IBUS_CONTROL_MASK == (uint32_t)IBUS_CONTROL_MASK,
               "SOH_IBUS_CONTROL_MASK must match IBUS_CONTROL_MASK");
_Static_assert(SOH_IBUS_MOD1_MASK == (uint32_t)IBUS_MOD1_MASK,
               "SOH_IBUS_MOD1_MASK must match IBUS_MOD1_MASK");
_Static_assert(SOH_IBUS_SUPER_MASK == (uint32_t)IBUS_SUPER_MASK,
               "SOH_IBUS_SUPER_MASK must match IBUS_SUPER_MASK");
_Static_assert(SOH_IBUS_META_MASK == (uint32_t)IBUS_META_MASK,
               "SOH_IBUS_META_MASK must match IBUS_META_MASK");
_Static_assert(SOH_IBUS_RELEASE_MASK == (uint32_t)IBUS_RELEASE_MASK,
               "SOH_IBUS_RELEASE_MASK must match IBUS_RELEASE_MASK");

static SohSharedRuntime *g_runtime = NULL;
static uint64_t g_next_scope_id = 1u;

void soh_ibus_set_shared_runtime(SohSharedRuntime *runtime) {
    g_runtime = runtime;
}

struct _SohIBusEngine {
    IBusEngine parent_instance;

    SohSession *session;
    uint64_t scope_id;

    uint32_t session_state;
    uint32_t input_mode;
    uint32_t applied_features;
    bool features_initialized;
    const SohLm *attached_lm;
    SohLearner *attached_learner;

    SohIBusFocusState focus_state;
    bool has_preedit;
    bool candidates_visible;

    IBusLookupTable *lookup_table;
    uint64_t rendered_list_id;
    uint64_t *candidate_ids;
    uint32_t candidate_count;
    uint32_t selected_index;

    IBusPropList *prop_list;
    IBusProperty *prop_mode;
    IBusProperty *prop_learn_enabled;
    IBusProperty *prop_learn_forget;
    IBusProperty *prop_learn_reset;
};

G_DEFINE_TYPE(SohIBusEngine, soh_ibus_engine, IBUS_TYPE_ENGINE)

static void debug_log(const char *msg) {
    if (g_runtime != NULL && g_runtime->debug_logging) {
        fprintf(stderr, "soh-ibus: %s\n", msg);
    }
}

static void debug_log_status(const char *op, int32_t status) {
    if (g_runtime != NULL && g_runtime->debug_logging) {
        fprintf(stderr, "soh-ibus: %s status=%d\n", op, status);
    }
}

static void update_mode_property(SohIBusEngine *self) {
    if (self->prop_mode == NULL) {
        return;
    }
    const bool hiragana = (self->input_mode == SOH_INPUT_MODE_HIRAGANA);
    IBusText *label = ibus_text_new_from_static_string(
        hiragana ? "ひらがな (あ)" : "直接入力 (A)");
    IBusText *symbol = ibus_text_new_from_static_string(hiragana ? "あ" : "A");
    ibus_property_set_label(self->prop_mode, label);
    ibus_property_set_symbol(self->prop_mode, symbol);
    ibus_engine_update_property(IBUS_ENGINE(self), self->prop_mode);
}

static void update_learning_property(SohIBusEngine *self) {
    if (self->prop_learn_enabled == NULL || g_runtime == NULL) {
        return;
    }
    const bool enabled = soh_learner_store_is_enabled(g_runtime->learner_store);
    ibus_property_set_state(self->prop_learn_enabled,
                            enabled ? PROP_STATE_CHECKED : PROP_STATE_UNCHECKED);
    ibus_engine_update_property(IBUS_ENGINE(self), self->prop_learn_enabled);
}

static void sync_session_policy(SohIBusEngine *self) {
    if (self->session == NULL || g_runtime == NULL) {
        return;
    }

    if (self->focus_state.secure_field) {
        /* 5-layer password/PIN/private isolation (mirrors macOS Secure Event Input). */
        if (!self->features_initialized || self->applied_features != 0u) {
            (void)soh_session_set_features(self->session, 0u);
            self->applied_features = 0u;
            self->features_initialized = true;
        }
        (void)soh_session_clear_context(self->session);
        (void)soh_session_clear_adaptation(self->session);
        (void)soh_session_set_lm(self->session, NULL);
        self->attached_lm = NULL;
        (void)soh_session_set_learner(self->session, NULL);
        self->attached_learner = NULL;
        return;
    }

    const bool learn_on = soh_learner_store_is_enabled(g_runtime->learner_store);
    const uint32_t desired_features =
        learn_on ? SOH_IBUS_FEATURES_ALL : SOH_IBUS_FEATURES_NO_LEARNING;
    if (!self->features_initialized || self->applied_features != desired_features) {
        if (soh_session_set_features(self->session, desired_features) == SOH_STATUS_OK) {
            self->applied_features = desired_features;
            self->features_initialized = true;
        }
    }

    const SohLm *ready_lm = (const SohLm *)g_atomic_pointer_get(&g_runtime->lm_atomic);
    if (ready_lm != self->attached_lm) {
        if (soh_session_set_lm(self->session, ready_lm) == SOH_STATUS_OK) {
            self->attached_lm = ready_lm;
        }
    }

    SohLearner *desired_learner = soh_learner_store_current(g_runtime->learner_store);
    if (desired_learner != self->attached_learner) {
        if (soh_session_set_learner(self->session, desired_learner) == SOH_STATUS_OK) {
            self->attached_learner = desired_learner;
        }
    }
}

static void refresh_surrounding_context(SohIBusEngine *self) {
    if (self->session == NULL || self->focus_state.secure_field) {
        return;
    }
    if ((self->applied_features & SOH_FEATURE_WORK_CONTEXT) == 0u) {
        return;
    }
    if (!self->focus_state.client_supports_surrounding) {
        /* Never read stale libibus cached surrounding text when the active
         * client has not advertised surrounding text for this focus epoch. */
        (void)soh_session_clear_context(self->session);
        return;
    }

    IBusText *surrounding = NULL;
    guint cursor_pos = 0u;
    guint anchor_pos = 0u;
    ibus_engine_get_surrounding_text(IBUS_ENGINE(self),
                                     &surrounding,
                                     &cursor_pos,
                                     &anchor_pos);
    if (surrounding == NULL || surrounding->text == NULL ||
        surrounding->text[0] == '\0') {
        if (surrounding != NULL) {
            g_object_unref(surrounding);
        }
        (void)soh_session_clear_context(self->session);
        return;
    }

    const uint8_t *raw = (const uint8_t *)surrounding->text;
    const size_t raw_len = strlen(surrounding->text);
    const uint8_t *slice_ptr = NULL;
    size_t slice_len = 0u;
    soh_ibus_slice_left_context(raw,
                                raw_len,
                                (uint32_t)cursor_pos,
                                (uint32_t)anchor_pos,
                                SOH_IBUS_MAX_CONTEXT_BYTES,
                                &slice_ptr,
                                &slice_len);
    if (slice_ptr != NULL && slice_len > 0u) {
        (void)soh_session_set_context(self->session, self->scope_id, slice_ptr, slice_len);
    } else {
        (void)soh_session_clear_context(self->session);
    }
    /* ibus_engine_get_surrounding_text() returns an owned g_object_ref() in
     * upstream libibus; release immediately so raw surrounding text is never
     * retained on the heap after copying the bounded slice into soh-core. */
    g_object_unref(surrounding);
}

static char *dup_soh_str(SohStr s) {
    char *buf = (char *)malloc(s.len_bytes + 1u);
    if (buf == NULL) {
        return NULL;
    }
    if (s.len_bytes > 0u && s.ptr != NULL) {
        memcpy(buf, s.ptr, s.len_bytes);
    }
    buf[s.len_bytes] = '\0';
    return buf;
}

static void rebuild_lookup_table(SohIBusEngine *self, const SohResponse *resp) {
    ibus_lookup_table_clear(self->lookup_table);
    free(self->candidate_ids);
    self->candidate_ids = NULL;
    self->candidate_count = 0u;
    self->rendered_list_id = 0u;

    if (resp->candidate_count == 0u || resp->candidate_list_id == 0u) {
        return;
    }

    uint64_t *ids = (uint64_t *)calloc(resp->candidate_count, sizeof(uint64_t));
    if (ids == NULL) {
        return;
    }

    uint32_t loaded = 0u;
    for (uint32_t i = 0u; i < resp->candidate_count; ++i) {
        SohCandidate cand;
        if (soh_session_candidate(self->session, i, &cand) != SOH_STATUS_OK) {
            break;
        }
        char *text_str = dup_soh_str(cand.text);
        if (text_str == NULL) {
            break;
        }
        IBusText *item = ibus_text_new_from_string(text_str);
        free(text_str);
        ibus_lookup_table_append_candidate(self->lookup_table, item);
        ids[loaded++] = cand.id;
    }

    self->candidate_ids = ids;
    self->candidate_count = loaded;
    self->rendered_list_id = resp->candidate_list_id;
}

static void hide_candidates(SohIBusEngine *self) {
    if (self->candidates_visible) {
        ibus_engine_hide_lookup_table(IBUS_ENGINE(self));
        self->candidates_visible = false;
    }
    self->rendered_list_id = 0u;
    self->candidate_count = 0u;
    self->selected_index = 0u;
    free(self->candidate_ids);
    self->candidate_ids = NULL;
}

static void apply_response(SohIBusEngine *self, const SohResponse *resp) {
    IBusEngine *engine = IBUS_ENGINE(self);

    /* Copy commit & preedit before invoking IBus IPC callbacks. */
    char *commit_copy = (resp->commit.len_bytes > 0u) ? dup_soh_str(resp->commit) : NULL;
    char *preedit_copy = (resp->preedit.len_bytes > 0u) ? dup_soh_str(resp->preedit) : NULL;
    const size_t preedit_bytes = resp->preedit.len_bytes;

    /* Snapshot segment ranges while borrowed core state is untouched. */
    typedef struct SegRange {
        uint32_t start_c;
        uint32_t end_c;
        bool focused;
    } SegRange;
    SegRange *seg_ranges = NULL;
    uint32_t seg_range_count = 0u;
    uint32_t caret_chars = 0u;
    uint32_t total_chars = 0u;

    if (preedit_copy != NULL && preedit_bytes > 0u) {
        const uint8_t *p = (const uint8_t *)preedit_copy;
        total_chars = soh_utf8_char_count(p, preedit_bytes);
        caret_chars = soh_utf16_offset_to_char_index(p, preedit_bytes, resp->caret_utf16);
        if (caret_chars > total_chars) {
            caret_chars = total_chars;
        }
        if (resp->state == SOH_STATE_CONVERTING && resp->segment_count > 0u) {
            seg_ranges = (SegRange *)calloc(resp->segment_count, sizeof(SegRange));
            if (seg_ranges != NULL) {
                for (uint32_t i = 0u; i < resp->segment_count; ++i) {
                    SohSegment seg;
                    if (soh_session_segment(self->session, i, &seg) != SOH_STATUS_OK) {
                        break;
                    }
                    uint32_t s = soh_utf16_offset_to_char_index(p, preedit_bytes, seg.start_utf16);
                    uint32_t e = soh_utf16_offset_to_char_index(
                        p, preedit_bytes, seg.start_utf16 + seg.len_utf16);
                    seg_ranges[seg_range_count].start_c = s;
                    seg_ranges[seg_range_count].end_c = e;
                    seg_ranges[seg_range_count].focused = (i == resp->focused_segment);
                    seg_range_count += 1u;
                }
            }
        }
    }

    /* 1. Commit text first (core-boundary.md §4). */
    if (commit_copy != NULL) {
        IBusText *commit_text = ibus_text_new_from_string(commit_copy);
        ibus_engine_commit_text(engine, commit_text);
        free(commit_copy);
    }

    /* 2. Apply or clear preedit text with segment underlines. */
    if (preedit_copy != NULL && preedit_bytes > 0u) {
        IBusText *preedit_text = ibus_text_new_from_string(preedit_copy);
        if (seg_ranges != NULL && seg_range_count > 0u) {
            for (uint32_t i = 0u; i < seg_range_count; ++i) {
                if (seg_ranges[i].end_c <= seg_ranges[i].start_c) {
                    continue;
                }
                ibus_text_append_attribute(
                    preedit_text,
                    IBUS_ATTR_TYPE_UNDERLINE,
                    seg_ranges[i].focused ? IBUS_ATTR_UNDERLINE_DOUBLE
                                          : IBUS_ATTR_UNDERLINE_SINGLE,
                    seg_ranges[i].start_c,
                    (gint)seg_ranges[i].end_c);
            }
        } else if (total_chars > 0u) {
            ibus_text_append_attribute(
                preedit_text,
                IBUS_ATTR_TYPE_UNDERLINE,
                IBUS_ATTR_UNDERLINE_SINGLE,
                0u,
                (gint)total_chars);
        }
        ibus_engine_update_preedit_text_with_mode(
            engine, preedit_text, caret_chars, TRUE, IBUS_ENGINE_PREEDIT_COMMIT);
        self->has_preedit = true;
    } else if (self->has_preedit) {
        ibus_engine_hide_preedit_text(engine);
        self->has_preedit = false;
    }

    free(seg_ranges);
    free(preedit_copy);

    /* 3. Show, update, or hide candidate lookup table. */
    const bool show_cands =
        ((resp->flags & SOH_RESPONSE_SHOW_CANDIDATES) != 0u) &&
        resp->candidate_count > 0u;
    if (show_cands) {
        if (resp->candidate_list_id != self->rendered_list_id) {
            rebuild_lookup_table(self, resp);
        }
        if (self->candidate_count > 0u) {
            uint32_t sel = resp->selected_index;
            if (sel >= self->candidate_count) {
                sel = self->candidate_count - 1u;
            }
            self->selected_index = sel;
            ibus_lookup_table_set_cursor_pos(self->lookup_table, sel);
            ibus_engine_update_lookup_table(engine, self->lookup_table, TRUE);
            self->candidates_visible = true;
        } else {
            hide_candidates(self);
        }
    } else {
        hide_candidates(self);
    }

    self->session_state = resp->state;
    if (resp->input_mode != 0u && resp->input_mode != self->input_mode) {
        self->input_mode = resp->input_mode;
        update_mode_property(self);
    }

    /* Non-blocking O(1) mutation check for debounced personal learning save. */
    if (g_runtime != NULL && g_runtime->learner_store != NULL &&
        !self->focus_state.secure_field) {
        soh_learner_store_note_mutation(g_runtime->learner_store);
    }
}

static void recover_on_core_error(SohIBusEngine *self, const char *op, int32_t status) {
    debug_log_status(op, status);
    if (self->session != NULL &&
        (status == SOH_STATUS_PANIC || status == SOH_STATUS_POISONED)) {
        SohResponse recovery;
        memset(&recovery, 0, sizeof(recovery));
        int32_t cancel_st = soh_session_cancel(self->session, &recovery);
        if (cancel_st != SOH_STATUS_OK) {
            debug_log_status("cancel-recovery", cancel_st);
            soh_session_free(self->session);
            self->session = NULL;
            if (g_runtime != NULL && g_runtime->engine != NULL) {
                if (soh_session_new(g_runtime->engine, &self->session) != SOH_STATUS_OK) {
                    self->session = NULL;
                }
            }
            memset(&recovery, 0, sizeof(recovery));
            recovery.state = SOH_STATE_IDLE;
            recovery.input_mode = SOH_INPUT_MODE_HIRAGANA;
        }
        if (self->session != NULL) {
            (void)soh_session_clear_context(self->session);
            (void)soh_session_set_lm(self->session, NULL);
            (void)soh_session_set_learner(self->session, NULL);
        }
        self->features_initialized = false;
        self->applied_features = 0u;
        self->attached_lm = NULL;
        self->attached_learner = NULL;
        apply_response(self, &recovery);
    }
}

static gboolean dispatch_core_key(SohIBusEngine *self, const SohKeyEvent *ev) {
    sync_session_policy(self);
    if (soh_ibus_triggers_conversion(self->session_state, ev)) {
        refresh_surrounding_context(self);
    }
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    int32_t st = soh_session_handle_key(self->session, ev, &resp);
    if (st != SOH_STATUS_OK) {
        recover_on_core_error(self, "handle_key", st);
        return FALSE;
    }
    apply_response(self, &resp);
    return (resp.handled != 0u) ? TRUE : FALSE;
}

static void set_input_mode_checked(SohIBusEngine *self, uint32_t new_mode) {
    if (self->session == NULL || new_mode == self->input_mode) {
        return;
    }
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    int32_t st = soh_session_set_input_mode(self->session, new_mode, &resp);
    if (st != SOH_STATUS_OK) {
        recover_on_core_error(self, "set_input_mode", st);
        return;
    }
    apply_response(self, &resp);
}

static gboolean select_candidate_at_index(SohIBusEngine *self,
                                          uint32_t index,
                                          bool choose_and_advance) {
    if (self->session == NULL || !self->candidates_visible ||
        self->candidate_ids == NULL || index >= self->candidate_count ||
        self->rendered_list_id == 0u) {
        return FALSE;
    }
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    int32_t st = choose_and_advance
                     ? soh_session_choose_candidate(self->session,
                                                    self->rendered_list_id,
                                                    self->candidate_ids[index],
                                                    &resp)
                     : soh_session_select_candidate(self->session,
                                                    self->rendered_list_id,
                                                    self->candidate_ids[index],
                                                    &resp);
    if (st == SOH_STATUS_STALE) {
        return FALSE;
    }
    if (st != SOH_STATUS_OK) {
        recover_on_core_error(self, choose_and_advance ? "choose" : "select", st);
        return FALSE;
    }
    apply_response(self, &resp);
    return TRUE;
}

/* ---- IBusEngine virtual methods ----------------------------------------- */

static gboolean soh_ibus_process_key_event(IBusEngine *engine,
                                           guint keyval,
                                           guint keycode,
                                           guint state) {
    (void)keycode;
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    if (self->session == NULL) {
        return FALSE;
    }

    const uint32_t unicode_scalar = (uint32_t)ibus_keyval_to_unicode(keyval);
    const SohIBusAction action = soh_ibus_classify_key(
        (uint32_t)keyval,
        (uint32_t)state,
        unicode_scalar,
        self->session_state,
        self->candidates_visible);

    switch (action.kind) {
        case SOH_ACTION_IGNORE:
            return FALSE;
        case SOH_ACTION_TOGGLE_MODE:
            set_input_mode_checked(
                self,
                (self->input_mode == SOH_INPUT_MODE_HIRAGANA)
                    ? SOH_INPUT_MODE_DIRECT
                    : SOH_INPUT_MODE_HIRAGANA);
            return TRUE;
        case SOH_ACTION_SET_HIRAGANA:
            set_input_mode_checked(self, SOH_INPUT_MODE_HIRAGANA);
            return TRUE;
        case SOH_ACTION_SET_DIRECT:
            set_input_mode_checked(self, SOH_INPUT_MODE_DIRECT);
            return TRUE;
        case SOH_ACTION_PAGE_UP:
        case SOH_ACTION_PAGE_DOWN: {
            uint32_t target = soh_ibus_page_step(
                self->selected_index,
                self->candidate_count,
                SOH_IBUS_PAGE_SIZE,
                action.kind == SOH_ACTION_PAGE_DOWN);
            return select_candidate_at_index(self, target, false);
        }
        case SOH_ACTION_PICK_DIGIT: {
            uint32_t target = 0u;
            if (soh_ibus_page_digit_index(self->selected_index,
                                          self->candidate_count,
                                          SOH_IBUS_PAGE_SIZE,
                                          action.digit,
                                          &target)) {
                if (select_candidate_at_index(self, target, true)) {
                    return TRUE;
                }
            }
            /* Out-of-range row or stale list: fall through to core per §4.2. */
            return dispatch_core_key(self, &action.key_event);
        }
        case SOH_ACTION_CORE_KEY:
            return dispatch_core_key(self, &action.key_event);
    }
    return FALSE;
}

static void soh_ibus_focus_in(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    soh_ibus_focus_state_on_focus_in(&self->focus_state);
    sync_session_policy(self);
    if (self->prop_list != NULL) {
        ibus_engine_register_properties(engine, self->prop_list);
        update_mode_property(self);
        update_learning_property(self);
    }
    /* Prime IBus clients to deliver surrounding text updates if supported
     * (ibusengine.h contract: NULL out-params signal capability without reading). */
    if (!self->focus_state.secure_field) {
        ibus_engine_get_surrounding_text(engine, NULL, NULL, NULL);
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->focus_in(engine);
}

static void soh_ibus_focus_out(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    const bool was_secure = self->focus_state.secure_field;
    if (self->session != NULL) {
        /* Because preedit uses IBUS_ENGINE_PREEDIT_COMMIT, canceling core state
         * here clears Soh without duplicating text already committed by GTK/Wayland.
         * Also clear work context and rotate scope_id so GNOME's global engine
         * never leaks one window's context into the next window. */
        SohResponse resp;
        memset(&resp, 0, sizeof(resp));
        (void)soh_session_cancel(self->session, &resp);
        (void)soh_session_clear_context(self->session);
        self->scope_id = g_next_scope_id++;
        apply_response(self, &resp);
    }
    soh_ibus_focus_state_on_focus_out(&self->focus_state);
    if (was_secure) {
        debug_log("secure-field=0");
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->focus_out(engine);
}

static void soh_ibus_reset(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    if (self->session != NULL) {
        SohResponse resp;
        memset(&resp, 0, sizeof(resp));
        (void)soh_session_cancel(self->session, &resp);
        apply_response(self, &resp);
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->reset(engine);
}

static void soh_ibus_enable(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    soh_ibus_focus_state_on_enable(&self->focus_state);
    sync_session_policy(self);
    if (!self->focus_state.secure_field) {
        ibus_engine_get_surrounding_text(engine, NULL, NULL, NULL);
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->enable(engine);
}

static void soh_ibus_disable(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    const bool was_secure = self->focus_state.secure_field;
    if (self->session != NULL) {
        SohResponse resp;
        memset(&resp, 0, sizeof(resp));
        const bool committed =
            (soh_session_commit(self->session, &resp) == SOH_STATUS_OK);
        if (committed) {
            apply_response(self, &resp);
        }
        /* Clear work context and recent_committed (cancel while idle clears
         * recent_committed without altering input mode) and rotate scope_id so
         * switching input sources never leaks context into the next field. */
        (void)soh_session_clear_context(self->session);
        SohResponse cancel_resp;
        memset(&cancel_resp, 0, sizeof(cancel_resp));
        if (soh_session_cancel(self->session, &cancel_resp) == SOH_STATUS_OK &&
            !committed) {
            apply_response(self, &cancel_resp);
        }
        self->scope_id = g_next_scope_id++;
    }
    soh_ibus_focus_state_on_disable(&self->focus_state);
    if (was_secure) {
        debug_log("secure-field=0");
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->disable(engine);
}

static void soh_ibus_page_up(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    uint32_t target = soh_ibus_page_step(
        self->selected_index, self->candidate_count, SOH_IBUS_PAGE_SIZE, false);
    (void)select_candidate_at_index(self, target, false);
}

static void soh_ibus_page_down(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    uint32_t target = soh_ibus_page_step(
        self->selected_index, self->candidate_count, SOH_IBUS_PAGE_SIZE, true);
    (void)select_candidate_at_index(self, target, false);
}

static void soh_ibus_cursor_up(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    SohKeyEvent ev = {SOH_KEY_UP, 0u, 0u};
    (void)dispatch_core_key(self, &ev);
}

static void soh_ibus_cursor_down(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    SohKeyEvent ev = {SOH_KEY_DOWN, 0u, 0u};
    (void)dispatch_core_key(self, &ev);
}

static void soh_ibus_candidate_clicked(IBusEngine *engine,
                                       guint index,
                                       guint button,
                                       guint state) {
    (void)state;
    if (button != 1u) {
        return;
    }
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    uint32_t target = 0u;
    if (soh_ibus_page_digit_index(self->selected_index,
                                  self->candidate_count,
                                  SOH_IBUS_PAGE_SIZE,
                                  (uint32_t)index + 1u,
                                  &target)) {
        (void)select_candidate_at_index(self, target, true);
    }
}

static void soh_ibus_set_content_type(IBusEngine *engine,
                                      guint purpose,
                                      guint hints) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    if (soh_ibus_focus_state_on_set_content_type(
            &self->focus_state, (uint32_t)purpose, (uint32_t)hints)) {
        debug_log(self->focus_state.secure_field ? "secure-field=1"
                                                 : "secure-field=0");
        sync_session_policy(self);
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->set_content_type(
        engine, purpose, hints);
}

static void soh_ibus_set_surrounding_text(IBusEngine *engine,
                                          IBusText *text,
                                          guint cursor_pos,
                                          guint anchor_pos) {
    (void)cursor_pos;
    (void)anchor_pos;
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    soh_ibus_focus_state_on_set_surrounding_text(&self->focus_state, text != NULL);
    /* Never retain raw document text here; refreshed on demand at conversion start. */
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->set_surrounding_text(
        engine, text, cursor_pos, anchor_pos);
}

static void soh_ibus_property_activate(IBusEngine *engine,
                                       const gchar *prop_name,
                                       guint prop_state) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    if (prop_name == NULL || g_runtime == NULL) {
        return;
    }

    if (strcmp(prop_name, "InputMode") == 0) {
        set_input_mode_checked(
            self,
            (self->input_mode == SOH_INPUT_MODE_HIRAGANA)
                ? SOH_INPUT_MODE_DIRECT
                : SOH_INPUT_MODE_HIRAGANA);
        return;
    }

    if (strcmp(prop_name, "PersonalLearning.Enabled") == 0) {
        const bool enabled = (prop_state == PROP_STATE_CHECKED);
        soh_learner_store_set_enabled(g_runtime->learner_store, enabled);
        update_learning_property(self);
        /* Updates take effect on subsequent conversions; open candidate lists stay frozen. */
        sync_session_policy(self);
        debug_log(enabled ? "personal-learning=1" : "personal-learning=0");
        return;
    }

    if (strcmp(prop_name, "PersonalLearning.ForgetLast") == 0) {
        bool undid = soh_learner_store_forget_last(g_runtime->learner_store);
        debug_log(undid ? "forget-last=1" : "forget-last=0");
        return;
    }

    if (strcmp(prop_name, "PersonalLearning.ResetAll") == 0) {
        soh_learner_store_reset_all(g_runtime->learner_store);
        if (self->session != NULL) {
            (void)soh_session_clear_adaptation(self->session);
        }
        debug_log("reset-all=1");
        return;
    }
}

static void soh_ibus_engine_dispose(GObject *obj) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(obj);
    g_clear_object(&self->lookup_table);
    g_clear_object(&self->prop_list);
    self->prop_mode = NULL;
    self->prop_learn_enabled = NULL;
    self->prop_learn_forget = NULL;
    self->prop_learn_reset = NULL;

    free(self->candidate_ids);
    self->candidate_ids = NULL;
    self->candidate_count = 0u;

    if (self->session != NULL) {
        soh_session_free(self->session);
        self->session = NULL;
    }
    G_OBJECT_CLASS(soh_ibus_engine_parent_class)->dispose(obj);
}

static void soh_ibus_engine_init(SohIBusEngine *self) {
    self->scope_id = g_next_scope_id++;
    self->session_state = SOH_STATE_IDLE;
    self->input_mode = SOH_INPUT_MODE_HIRAGANA;
    soh_ibus_focus_state_init(&self->focus_state);

    if (g_runtime != NULL && g_runtime->engine != NULL) {
        if (soh_session_new(g_runtime->engine, &self->session) != SOH_STATUS_OK) {
            self->session = NULL;
        }
    }

    self->lookup_table = ibus_lookup_table_new(SOH_IBUS_PAGE_SIZE, 0u, TRUE, TRUE);
    g_object_ref_sink(self->lookup_table);
    ibus_lookup_table_set_orientation(self->lookup_table, IBUS_ORIENTATION_VERTICAL);

    /* IBus panel menu: InputMode + M4 Personal Learning 3 controls. */
    self->prop_list = ibus_prop_list_new();
    g_object_ref_sink(self->prop_list);

    self->prop_mode = ibus_property_new(
        "InputMode",
        PROP_TYPE_NORMAL,
        ibus_text_new_from_static_string("ひらがな (あ)"),
        NULL,
        ibus_text_new_from_static_string("入力モード切替 (ひらがな / 直接入力)"),
        TRUE,
        TRUE,
        PROP_STATE_UNCHECKED,
        NULL);
    ibus_property_set_symbol(self->prop_mode, ibus_text_new_from_static_string("あ"));
    ibus_prop_list_append(self->prop_list, self->prop_mode);

    const bool learn_on =
        (g_runtime != NULL) && soh_learner_store_is_enabled(g_runtime->learner_store);
    self->prop_learn_enabled = ibus_property_new(
        "PersonalLearning.Enabled",
        PROP_TYPE_TOGGLE,
        ibus_text_new_from_static_string("個人学習を有効にする"),
        NULL,
        ibus_text_new_from_static_string("明示的な候補選択のみを端末内に学習"),
        TRUE,
        TRUE,
        learn_on ? PROP_STATE_CHECKED : PROP_STATE_UNCHECKED,
        NULL);
    ibus_prop_list_append(self->prop_list, self->prop_learn_enabled);

    self->prop_learn_forget = ibus_property_new(
        "PersonalLearning.ForgetLast",
        PROP_TYPE_NORMAL,
        ibus_text_new_from_static_string("直前の学習を取り消す"),
        NULL,
        ibus_text_new_from_static_string("直前に記録した 1 件の学習を元に戻す"),
        TRUE,
        TRUE,
        PROP_STATE_UNCHECKED,
        NULL);
    ibus_prop_list_append(self->prop_list, self->prop_learn_forget);

    self->prop_learn_reset = ibus_property_new(
        "PersonalLearning.ResetAll",
        PROP_TYPE_NORMAL,
        ibus_text_new_from_static_string("個人学習をすべてリセット"),
        NULL,
        ibus_text_new_from_static_string("端末内の個人学習データを全消去"),
        TRUE,
        TRUE,
        PROP_STATE_UNCHECKED,
        NULL);
    ibus_prop_list_append(self->prop_list, self->prop_learn_reset);

    sync_session_policy(self);
}

static void soh_ibus_engine_class_init(SohIBusEngineClass *klass) {
    GObjectClass *obj_class = G_OBJECT_CLASS(klass);
    obj_class->dispose = soh_ibus_engine_dispose;

    IBusEngineClass *engine_class = IBUS_ENGINE_CLASS(klass);
    engine_class->process_key_event = soh_ibus_process_key_event;
    engine_class->focus_in = soh_ibus_focus_in;
    engine_class->focus_out = soh_ibus_focus_out;
    engine_class->reset = soh_ibus_reset;
    engine_class->enable = soh_ibus_enable;
    engine_class->disable = soh_ibus_disable;
    engine_class->page_up = soh_ibus_page_up;
    engine_class->page_down = soh_ibus_page_down;
    engine_class->cursor_up = soh_ibus_cursor_up;
    engine_class->cursor_down = soh_ibus_cursor_down;
    engine_class->candidate_clicked = soh_ibus_candidate_clicked;
    engine_class->set_content_type = soh_ibus_set_content_type;
    engine_class->set_surrounding_text = soh_ibus_set_surrounding_text;
    engine_class->property_activate = soh_ibus_property_activate;
}
