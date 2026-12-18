/*
 * soh_ibus_engine.c — Thin IBusEngine GObject lifecycle, focus/security
 * isolation, and zero-retention surrounding-text policy over include/soh_core.h.
 *
 * Security & privacy invariants:
 * - Zero network I/O and zero direct file I/O (all dictionary, LM, and learner
 *   files are accessed strictly through libsoh_ffi.a).
 * - Zero user text logging (optional --debug logs status codes/counts only).
 * - 5-layer isolation on password/PIN/private content types.
 */
#include "soh_ibus_engine_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Compile-time ABI guards: ensure pure-C content-type constants in
 * soh_ibus_logic.h never drift from <ibus.h> enum values. */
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

static SohSharedRuntime *g_runtime = NULL;
static uint64_t g_next_scope_id = 1u;

void soh_ibus_set_shared_runtime(SohSharedRuntime *runtime) {
    g_runtime = runtime;
}

SohSharedRuntime *soh_ibus_shared_runtime(void) {
    return g_runtime;
}

void soh_ibus_debug_log(const char *msg) {
    if (g_runtime != NULL && g_runtime->debug_logging) {
        fprintf(stderr, "soh-ibus: %s\n", msg);
    }
}

void soh_ibus_debug_log_status(const char *op, int32_t status) {
    if (g_runtime != NULL && g_runtime->debug_logging) {
        fprintf(stderr, "soh-ibus: %s status=%d\n", op, status);
    }
}

G_DEFINE_TYPE(SohIBusEngine, soh_ibus_engine, IBUS_TYPE_ENGINE)

void soh_ibus_engine_sync_session_policy(SohIBusEngine *self) {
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

void soh_ibus_engine_refresh_surrounding_context(SohIBusEngine *self) {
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

void soh_ibus_engine_apply_response(SohIBusEngine *self,
                                    const SohResponse *resp) {
    soh_ibus_menu_render_response(self, resp);

    self->session_state = resp->state;
    if (resp->input_mode != 0u && resp->input_mode != self->input_mode) {
        self->input_mode = resp->input_mode;
        soh_ibus_menu_update_mode_property(self);
    }

    /* Non-blocking O(1) mutation check for debounced personal learning save. */
    if (g_runtime != NULL && g_runtime->learner_store != NULL &&
        !self->focus_state.secure_field) {
        soh_learner_store_note_mutation(g_runtime->learner_store);
    }
}

static void soh_ibus_focus_in(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    soh_ibus_focus_state_on_focus_in(&self->focus_state);
    soh_ibus_engine_sync_session_policy(self);
    soh_ibus_menu_register_properties(self);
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
        soh_ibus_engine_apply_response(self, &resp);
    }
    soh_ibus_focus_state_on_focus_out(&self->focus_state);
    if (was_secure) {
        soh_ibus_debug_log("secure-field=0");
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->focus_out(engine);
}

static void soh_ibus_reset(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    if (self->session != NULL) {
        SohResponse resp;
        memset(&resp, 0, sizeof(resp));
        (void)soh_session_cancel(self->session, &resp);
        soh_ibus_engine_apply_response(self, &resp);
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->reset(engine);
}

static void soh_ibus_enable(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    soh_ibus_focus_state_on_enable(&self->focus_state);
    soh_ibus_engine_sync_session_policy(self);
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
            soh_ibus_engine_apply_response(self, &resp);
        }
        /* Clear work context and recent_committed (cancel while idle clears
         * recent_committed without altering input mode) and rotate scope_id so
         * switching input sources never leaks context into the next field. */
        (void)soh_session_clear_context(self->session);
        SohResponse cancel_resp;
        memset(&cancel_resp, 0, sizeof(cancel_resp));
        if (soh_session_cancel(self->session, &cancel_resp) == SOH_STATUS_OK &&
            !committed) {
            soh_ibus_engine_apply_response(self, &cancel_resp);
        }
        self->scope_id = g_next_scope_id++;
    }
    soh_ibus_focus_state_on_disable(&self->focus_state);
    if (was_secure) {
        soh_ibus_debug_log("secure-field=0");
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->disable(engine);
}

static void soh_ibus_set_content_type(IBusEngine *engine,
                                      guint purpose,
                                      guint hints) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    if (soh_ibus_focus_state_on_set_content_type(
            &self->focus_state, (uint32_t)purpose, (uint32_t)hints)) {
        soh_ibus_debug_log(self->focus_state.secure_field ? "secure-field=1"
                                                          : "secure-field=0");
        soh_ibus_engine_sync_session_policy(self);
    }
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->set_content_type(
        engine, purpose, hints);
}

static void soh_ibus_set_surrounding_text(IBusEngine *engine,
                                          IBusText *text,
                                          guint cursor_pos,
                                          guint anchor_pos) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    soh_ibus_focus_state_on_set_surrounding_text(&self->focus_state, text != NULL);
    /* Never retain raw document text here; refreshed on demand at conversion start. */
    IBUS_ENGINE_CLASS(soh_ibus_engine_parent_class)->set_surrounding_text(
        engine, text, cursor_pos, anchor_pos);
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

    soh_ibus_menu_init_lookup_table(self);
    soh_ibus_menu_init_properties(self);
    soh_ibus_engine_sync_session_policy(self);
}

static void soh_ibus_engine_class_init(SohIBusEngineClass *klass) {
    GObjectClass *obj_class = G_OBJECT_CLASS(klass);
    obj_class->dispose = soh_ibus_engine_dispose;

    IBusEngineClass *engine_class = IBUS_ENGINE_CLASS(klass);
    engine_class->process_key_event = soh_ibus_keys_process_key_event;
    engine_class->focus_in = soh_ibus_focus_in;
    engine_class->focus_out = soh_ibus_focus_out;
    engine_class->reset = soh_ibus_reset;
    engine_class->enable = soh_ibus_enable;
    engine_class->disable = soh_ibus_disable;
    engine_class->page_up = soh_ibus_keys_page_up;
    engine_class->page_down = soh_ibus_keys_page_down;
    engine_class->cursor_up = soh_ibus_keys_cursor_up;
    engine_class->cursor_down = soh_ibus_keys_cursor_down;
    engine_class->candidate_clicked = soh_ibus_keys_candidate_clicked;
    engine_class->set_content_type = soh_ibus_set_content_type;
    engine_class->set_surrounding_text = soh_ibus_set_surrounding_text;
    engine_class->property_activate = soh_ibus_menu_property_activate;
}
