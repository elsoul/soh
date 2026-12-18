/*
 * soh_ibus_menu.c — IBus panel property menu (InputMode + M4 Personal Learning
 * controls), preedit underline rendering, and IBusLookupTable candidate popup.
 *
 * Zero network I/O, zero direct file I/O, zero user text logging.
 */
#include "soh_ibus_engine_internal.h"

#include <stdlib.h>
#include <string.h>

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

void soh_ibus_menu_init_lookup_table(SohIBusEngine *self) {
    self->lookup_table = ibus_lookup_table_new(SOH_IBUS_PAGE_SIZE, 0u, TRUE, TRUE);
    g_object_ref_sink(self->lookup_table);
    ibus_lookup_table_set_orientation(self->lookup_table, IBUS_ORIENTATION_VERTICAL);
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

void soh_ibus_menu_render_response(SohIBusEngine *self,
                                   const SohResponse *resp) {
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
}

void soh_ibus_menu_update_mode_property(SohIBusEngine *self) {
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
    SohSharedRuntime *rt = soh_ibus_shared_runtime();
    if (self->prop_learn_enabled == NULL || rt == NULL) {
        return;
    }
    const bool enabled = soh_learner_store_is_enabled(rt->learner_store);
    ibus_property_set_state(self->prop_learn_enabled,
                            enabled ? PROP_STATE_CHECKED : PROP_STATE_UNCHECKED);
    ibus_engine_update_property(IBUS_ENGINE(self), self->prop_learn_enabled);
}

void soh_ibus_menu_init_properties(SohIBusEngine *self) {
    SohSharedRuntime *rt = soh_ibus_shared_runtime();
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
        (rt != NULL) && soh_learner_store_is_enabled(rt->learner_store);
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
}

void soh_ibus_menu_register_properties(SohIBusEngine *self) {
    if (self->prop_list == NULL) {
        return;
    }
    ibus_engine_register_properties(IBUS_ENGINE(self), self->prop_list);
    soh_ibus_menu_update_mode_property(self);
    update_learning_property(self);
}

void soh_ibus_menu_property_activate(IBusEngine *engine,
                                     const gchar *prop_name,
                                     guint prop_state) {
    SohIBusEngine *self = SOH_IBUS_ENGINE(engine);
    SohSharedRuntime *rt = soh_ibus_shared_runtime();
    if (prop_name == NULL || rt == NULL) {
        return;
    }

    if (strcmp(prop_name, "InputMode") == 0) {
        soh_ibus_keys_set_input_mode(
            self,
            (self->input_mode == SOH_INPUT_MODE_HIRAGANA)
                ? SOH_INPUT_MODE_DIRECT
                : SOH_INPUT_MODE_HIRAGANA);
        return;
    }

    if (strcmp(prop_name, "PersonalLearning.Enabled") == 0) {
        const bool enabled = (prop_state == PROP_STATE_CHECKED);
        soh_learner_store_set_enabled(rt->learner_store, enabled);
        update_learning_property(self);
        /* Updates take effect on subsequent conversions; open candidate lists stay frozen. */
        soh_ibus_engine_sync_session_policy(self);
        soh_ibus_debug_log(enabled ? "personal-learning=1" : "personal-learning=0");
        return;
    }

    if (strcmp(prop_name, "PersonalLearning.ForgetLast") == 0) {
        bool undid = soh_learner_store_forget_last(rt->learner_store);
        soh_ibus_debug_log(undid ? "forget-last=1" : "forget-last=0");
        return;
    }

    if (strcmp(prop_name, "PersonalLearning.ResetAll") == 0) {
        soh_learner_store_reset_all(rt->learner_store);
        if (self->session != NULL) {
            (void)soh_session_clear_adaptation(self->session);
        }
        soh_ibus_debug_log("reset-all=1");
        return;
    }
}
