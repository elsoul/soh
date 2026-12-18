/*
 * soh_ibus_engine_internal.h — Internal GObject layout and cross-module helpers
 * shared across soh_ibus_engine.c, soh_ibus_menu.c, and soh_ibus_keys.c.
 */
#ifndef SOH_IBUS_ENGINE_INTERNAL_H
#define SOH_IBUS_ENGINE_INTERNAL_H

#include <stdbool.h>
#include <stdint.h>
#include <ibus.h>

#include "soh_core.h"
#include "soh_ibus_engine.h"
#include "soh_ibus_learner.h"
#include "soh_ibus_logic.h"

G_BEGIN_DECLS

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

/* Process-wide shared runtime & non-text diagnostics (soh_ibus_engine.c). */
SohSharedRuntime *soh_ibus_shared_runtime(void);
void soh_ibus_debug_log(const char *msg);
void soh_ibus_debug_log_status(const char *op, int32_t status);

/* Session policy, surrounding context & response sync (soh_ibus_engine.c). */
void soh_ibus_engine_sync_session_policy(SohIBusEngine *self);
void soh_ibus_engine_refresh_surrounding_context(SohIBusEngine *self);
void soh_ibus_engine_apply_response(SohIBusEngine *self,
                                    const SohResponse *resp);

/* Panel menu, preedit & lookup-table UI (soh_ibus_menu.c). */
void soh_ibus_menu_init_lookup_table(SohIBusEngine *self);
void soh_ibus_menu_init_properties(SohIBusEngine *self);
void soh_ibus_menu_register_properties(SohIBusEngine *self);
void soh_ibus_menu_update_mode_property(SohIBusEngine *self);
void soh_ibus_menu_render_response(SohIBusEngine *self,
                                   const SohResponse *resp);
void soh_ibus_menu_property_activate(IBusEngine *engine,
                                     const gchar *prop_name,
                                     guint prop_state);

/* Key events, mode switch & candidate navigation (soh_ibus_keys.c). */
void soh_ibus_keys_set_input_mode(SohIBusEngine *self, uint32_t new_mode);
gboolean soh_ibus_keys_process_key_event(IBusEngine *engine,
                                         guint keyval,
                                         guint keycode,
                                         guint state);
void soh_ibus_keys_page_up(IBusEngine *engine);
void soh_ibus_keys_page_down(IBusEngine *engine);
void soh_ibus_keys_cursor_up(IBusEngine *engine);
void soh_ibus_keys_cursor_down(IBusEngine *engine);
void soh_ibus_keys_candidate_clicked(IBusEngine *engine,
                                     guint index,
                                     guint button,
                                     guint state);

G_END_DECLS

#endif /* SOH_IBUS_ENGINE_INTERNAL_H */
