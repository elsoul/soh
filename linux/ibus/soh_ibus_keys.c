/*
 * soh_ibus_keys.c — IBus key event dispatch, input-mode switching, candidate
 * paging/clicking/cursor callbacks, and core panic/poison recovery.
 *
 * Zero network I/O, zero direct file I/O, zero user text logging.
 */
#include "soh_ibus_engine_internal.h"

#include <string.h>

/* Compile-time ABI guards: ensure pure-C modifier constants in
 * soh_ibus_logic.h never drift from <ibus.h> enum values. */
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

static void recover_on_core_error(SohIBusEngine *self,
                                  const char *op,
                                  int32_t status) {
    soh_ibus_debug_log_status(op, status);
    if (self->session != NULL &&
        (status == SOH_STATUS_PANIC || status == SOH_STATUS_POISONED)) {
        SohSharedRuntime *rt = soh_ibus_shared_runtime();
        SohResponse recovery;
        memset(&recovery, 0, sizeof(recovery));
        int32_t cancel_st = soh_session_cancel(self->session, &recovery);
        if (cancel_st != SOH_STATUS_OK) {
            soh_ibus_debug_log_status("cancel-recovery", cancel_st);
            soh_session_free(self->session);
            self->session = NULL;
            if (rt != NULL && rt->engine != NULL) {
                if (soh_session_new(rt->engine, &self->session) != SOH_STATUS_OK) {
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
        soh_ibus_engine_apply_response(self, &recovery);
    }
}

static gboolean dispatch_core_key(SohIBusEngine *self, const SohKeyEvent *ev) {
    soh_ibus_engine_sync_session_policy(self);
    if (soh_ibus_triggers_conversion(self->session_state, ev)) {
        soh_ibus_engine_refresh_surrounding_context(self);
    }
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    int32_t st = soh_session_handle_key(self->session, ev, &resp);
    if (st != SOH_STATUS_OK) {
        recover_on_core_error(self, "handle_key", st);
        return FALSE;
    }
    soh_ibus_engine_apply_response(self, &resp);
    return (resp.handled != 0u) ? TRUE : FALSE;
}

void soh_ibus_keys_set_input_mode(SohIBusEngine *self, uint32_t new_mode) {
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
    soh_ibus_engine_apply_response(self, &resp);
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
    soh_ibus_engine_apply_response(self, &resp);
    return TRUE;
}

gboolean soh_ibus_keys_process_key_event(IBusEngine *engine,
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
            soh_ibus_keys_set_input_mode(
                self,
                (self->input_mode == SOH_INPUT_MODE_HIRAGANA)
                    ? SOH_INPUT_MODE_DIRECT
                    : SOH_INPUT_MODE_HIRAGANA);
            return TRUE;
        case SOH_ACTION_SET_HIRAGANA:
            soh_ibus_keys_set_input_mode(self, SOH_INPUT_MODE_HIRAGANA);
            return TRUE;
        case SOH_ACTION_SET_DIRECT:
            soh_ibus_keys_set_input_mode(self, SOH_INPUT_MODE_DIRECT);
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

void soh_ibus_keys_page_up(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    uint32_t target = soh_ibus_page_step(
        self->selected_index, self->candidate_count, SOH_IBUS_PAGE_SIZE, false);
    (void)select_candidate_at_index(self, target, false);
}

void soh_ibus_keys_page_down(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    uint32_t target = soh_ibus_page_step(
        self->selected_index, self->candidate_count, SOH_IBUS_PAGE_SIZE, true);
    (void)select_candidate_at_index(self, target, false);
}

void soh_ibus_keys_cursor_up(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    SohKeyEvent ev = {SOH_KEY_UP, 0u, 0u};
    (void)dispatch_core_key(self, &ev);
}

void soh_ibus_keys_cursor_down(IBusEngine *engine) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    SohKeyEvent ev = {SOH_KEY_DOWN, 0u, 0u};
    (void)dispatch_core_key(self, &ev);
}

void soh_ibus_keys_candidate_clicked(IBusEngine *engine,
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
