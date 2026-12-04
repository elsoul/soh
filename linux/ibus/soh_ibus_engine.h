/*
 * soh_ibus_engine.h — Thin IBusEngine GObject adapter for Soh.
 *
 * One SohIBusEngine instance corresponds to one IBus input context and owns
 * one SohSession. There is no parallel input state machine here: every key
 * transition and candidate list is owned by the Rust core through soh_core.h.
 */
#ifndef SOH_IBUS_ENGINE_H
#define SOH_IBUS_ENGINE_H

#include <stdbool.h>
#include <ibus.h>

#include "soh_core.h"
#include "soh_ibus_learner.h"

G_BEGIN_DECLS

#define SOH_TYPE_IBUS_ENGINE (soh_ibus_engine_get_type())
#define SOH_IBUS_ENGINE(obj) \
    (G_TYPE_CHECK_INSTANCE_CAST((obj), SOH_TYPE_IBUS_ENGINE, SohIBusEngine))
#define SOH_IBUS_ENGINE_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_CAST((klass), SOH_TYPE_IBUS_ENGINE, SohIBusEngineClass))
#define SOH_IS_IBUS_ENGINE(obj) \
    (G_TYPE_CHECK_INSTANCE_TYPE((obj), SOH_TYPE_IBUS_ENGINE))

typedef struct _SohIBusEngine SohIBusEngine;
typedef struct _SohIBusEngineClass SohIBusEngineClass;

struct _SohIBusEngineClass {
    IBusEngineClass parent_class;
};

GType soh_ibus_engine_get_type(void);

/* Shared process-wide resources initialized once at startup before ibus_main(). */
typedef struct SohSharedRuntime {
    SohEngine *engine;
    /* Atomically published once background soh_lm_open completes (may be NULL). */
    gpointer lm_atomic;
    SohLearnerStore *learner_store;
    bool debug_logging;
} SohSharedRuntime;

/* Registers the process-wide runtime accessed by newly created engine instances.
 * Must be called on the main thread before creating IBusFactory. */
void soh_ibus_set_shared_runtime(SohSharedRuntime *runtime);

G_END_DECLS

#endif /* SOH_IBUS_ENGINE_H */
