/*
 * soh_ibus_learner.h — Shared M4 personal learning coordinator for Linux IBus.
 *
 * Wraps one thread-safe SohLearner handle shared across every IBus input
 * context, performs debounced atomic 0600 saves on a single background worker
 * thread (never blocking key events), and flushes synchronously on shutdown.
 * All file I/O is delegated to soh_learner_{open,save,delete}_file in
 * libsoh_ffi.a; this module performs zero direct file I/O and logs no text.
 */
#ifndef SOH_IBUS_LEARNER_H
#define SOH_IBUS_LEARNER_H

#include <stdbool.h>
#include <stdint.h>

#include "soh_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SohLearnerStore SohLearnerStore;

/* Creates the shared learner store.
 * - `path_utf8`: path to `.sohlearn` (NULL or empty disables disk persistence).
 * - `debounce_ms`: quiet window before saving dirty mutations (e.g. 1500 ms).
 * Calls `soh_learner_open_file` once at startup (falling back to
 * `soh_learner_new` if missing/corrupt) and starts one background saver thread.
 */
SohLearnerStore *soh_learner_store_new(const char *path_utf8,
                                       uint32_t debounce_ms);

/* Flushes any pending save/delete synchronously, stops the background worker
 * thread, frees the underlying SohLearner, and releases the store. NULL ok. */
void soh_learner_store_shutdown_and_free(SohLearnerStore *store);

/* Returns the shared SohLearner when personal learning is enabled, or NULL
 * when toggled off by the user. */
SohLearner *soh_learner_store_current(SohLearnerStore *store);

/* True when personal learning is currently enabled by the user. */
bool soh_learner_store_is_enabled(SohLearnerStore *store);

/* Toggles personal learning enabled/disabled. */
void soh_learner_store_set_enabled(SohLearnerStore *store, bool enabled);

/* Fast O(1) check called after commits/conversions: if `SohLearner`'s revision
 * increased, wakes the background thread to schedule a debounced save. Never
 * performs file I/O on the calling thread. */
void soh_learner_store_note_mutation(SohLearnerStore *store);

/* Undoes the last recorded personal learning event and schedules a debounced
 * save if anything was undone. Returns true when an entry was undone. */
bool soh_learner_store_forget_last(SohLearnerStore *store);

/* Clears all personal learning entries in memory and schedules an asynchronous
 * `soh_learner_delete_file` on the background worker thread. */
void soh_learner_store_reset_all(SohLearnerStore *store);

/* Reads non-text stats (counts + revision) safe for diagnostics. */
bool soh_learner_store_stats(SohLearnerStore *store, SohLearnerStats *out);

#ifdef __cplusplus
}
#endif

#endif /* SOH_IBUS_LEARNER_H */
