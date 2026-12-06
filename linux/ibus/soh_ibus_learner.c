/*
 * soh_ibus_learner.c — Background debounced M4 persistence for Linux IBus.
 */
#define _POSIX_C_SOURCE 200809L

#include "soh_ibus_learner.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct SohLearnerStore {
    SohLearner *learner;
    char *path;
    size_t path_len;
    uint32_t debounce_ms;

    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t worker;
    bool worker_started;

    bool enabled;
    bool shutdown;
    bool dirty_save;
    bool pending_delete;
    uint64_t delete_revision;
    uint64_t last_saved_revision;
    uint64_t last_seen_revision;
    struct timespec save_deadline;
};

static void compute_deadline_ms(uint32_t ms, struct timespec *out) {
#if defined(__linux__)
    clock_gettime(CLOCK_MONOTONIC, out);
#else
    clock_gettime(CLOCK_REALTIME, out);
#endif
    out->tv_sec += (time_t)(ms / 1000u);
    long add_ns = (long)(ms % 1000u) * 1000000L;
    out->tv_nsec += add_ns;
    if (out->tv_nsec >= 1000000000L) {
        out->tv_sec += 1;
        out->tv_nsec -= 1000000000L;
    }
}

static bool timespec_reached(const struct timespec *deadline) {
    struct timespec now;
#if defined(__linux__)
    clock_gettime(CLOCK_MONOTONIC, &now);
#else
    clock_gettime(CLOCK_REALTIME, &now);
#endif
    if (now.tv_sec > deadline->tv_sec) {
        return true;
    }
    if (now.tv_sec == deadline->tv_sec && now.tv_nsec >= deadline->tv_nsec) {
        return true;
    }
    return false;
}

static void perform_io_step_locked(SohLearnerStore *s) {
    if (s->path == NULL || s->path_len == 0u || s->learner == NULL) {
        s->dirty_save = false;
        s->pending_delete = false;
        return;
    }

    if (s->pending_delete) {
        uint64_t del_rev = s->delete_revision;
        s->pending_delete = false;
        s->dirty_save = false;
        pthread_mutex_unlock(&s->mu);
        int32_t st = soh_learner_delete_file((const uint8_t *)s->path, s->path_len);
        pthread_mutex_lock(&s->mu);
        if (st == SOH_STATUS_OK) {
            s->last_saved_revision = del_rev;
            /* If a new mutation arrived after reset_all, schedule a save. */
            SohLearnerStats after = {0, 0, 0};
            if (soh_learner_stats(s->learner, &after) == SOH_STATUS_OK &&
                after.revision != s->last_saved_revision && !s->pending_delete) {
                s->dirty_save = true;
                compute_deadline_ms(s->debounce_ms, &s->save_deadline);
            }
        }
        return;
    }

    if (s->dirty_save) {
        SohLearnerStats before = {0, 0, 0};
        if (soh_learner_stats(s->learner, &before) != SOH_STATUS_OK) {
            s->dirty_save = false;
            return;
        }
        if (before.revision == s->last_saved_revision) {
            s->dirty_save = false;
            return;
        }
        s->dirty_save = false;
        pthread_mutex_unlock(&s->mu);
        int32_t st = soh_learner_save_file(s->learner,
                                           (const uint8_t *)s->path,
                                           s->path_len);
        pthread_mutex_lock(&s->mu);
        if (st == SOH_STATUS_OK) {
            s->last_saved_revision = before.revision;
            /* If another mutation arrived while saving, schedule one more flush. */
            SohLearnerStats after = {0, 0, 0};
            if (soh_learner_stats(s->learner, &after) == SOH_STATUS_OK &&
                after.revision != s->last_saved_revision && !s->pending_delete) {
                s->dirty_save = true;
                compute_deadline_ms(s->debounce_ms, &s->save_deadline);
            }
        }
    }
}

static void drain_shutdown_io_locked(SohLearnerStore *s) {
    if (s->path == NULL || s->path_len == 0u || s->learner == NULL) {
        s->dirty_save = false;
        s->pending_delete = false;
        return;
    }
    /* Capture any late mutations before final flush (covers both worker and
     * !worker_started fallback paths). */
    SohLearnerStats stats = {0, 0, 0};
    if (!s->pending_delete &&
        soh_learner_stats(s->learner, &stats) == SOH_STATUS_OK &&
        stats.revision != s->last_saved_revision) {
        s->dirty_save = true;
    }
    /* Drain both pending_delete and any subsequent dirty_save (e.g., reset_all
     * followed immediately by learning before shutdown). Bounded to at most 2
     * passes so a persistent disk error cannot hang shutdown. */
    for (int pass = 0; pass < 2; ++pass) {
        if (!s->pending_delete && !s->dirty_save) {
            break;
        }
        perform_io_step_locked(s);
    }
}

static void *worker_main(void *arg) {
    SohLearnerStore *s = (SohLearnerStore *)arg;
    pthread_mutex_lock(&s->mu);
    for (;;) {
        if (s->shutdown) {
            drain_shutdown_io_locked(s);
            break;
        }
        if (s->pending_delete) {
            perform_io_step_locked(s);
            continue;
        }
        if (s->dirty_save) {
            if (timespec_reached(&s->save_deadline)) {
                perform_io_step_locked(s);
                continue;
            }
            (void)pthread_cond_timedwait(&s->cv, &s->mu, &s->save_deadline);
            continue;
        }
        (void)pthread_cond_wait(&s->cv, &s->mu);
    }
    pthread_mutex_unlock(&s->mu);
    return NULL;
}

SohLearnerStore *soh_learner_store_new(const char *path_utf8,
                                       uint32_t debounce_ms) {
    SohLearnerStore *s = (SohLearnerStore *)calloc(1, sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->debounce_ms = debounce_ms;
    s->enabled = true;

    if (path_utf8 != NULL && path_utf8[0] != '\0') {
        s->path_len = strlen(path_utf8);
        s->path = (char *)malloc(s->path_len + 1u);
        if (s->path == NULL) {
            free(s);
            return NULL;
        }
        memcpy(s->path, path_utf8, s->path_len + 1u);
    }

    int32_t st = SOH_STATUS_STORAGE;
    if (s->path != NULL) {
        st = soh_learner_open_file(SOH_ABI_VERSION,
                                   (const uint8_t *)s->path,
                                   s->path_len,
                                   &s->learner);
    }
    if (st != SOH_STATUS_OK || s->learner == NULL) {
        if (soh_learner_new(SOH_ABI_VERSION, &s->learner) != SOH_STATUS_OK) {
            free(s->path);
            free(s);
            return NULL;
        }
    }

    SohLearnerStats stats = {0, 0, 0};
    if (soh_learner_stats(s->learner, &stats) == SOH_STATUS_OK) {
        s->last_saved_revision = stats.revision;
        s->last_seen_revision = stats.revision;
    }

    pthread_mutex_init(&s->mu, NULL);
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
#if defined(__linux__)
    (void)pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
#endif
    pthread_cond_init(&s->cv, &attr);
    pthread_condattr_destroy(&attr);

    if (pthread_create(&s->worker, NULL, worker_main, s) == 0) {
        s->worker_started = true;
    }
    return s;
}

void soh_learner_store_shutdown_and_free(SohLearnerStore *store) {
    if (store == NULL) {
        return;
    }
    if (store->worker_started) {
        pthread_mutex_lock(&store->mu);
        store->shutdown = true;
        pthread_cond_signal(&store->cv);
        pthread_mutex_unlock(&store->mu);
        (void)pthread_join(store->worker, NULL);
        store->worker_started = false;
    } else {
        pthread_mutex_lock(&store->mu);
        drain_shutdown_io_locked(store);
        pthread_mutex_unlock(&store->mu);
    }

    pthread_cond_destroy(&store->cv);
    pthread_mutex_destroy(&store->mu);
    soh_learner_free(store->learner);
    free(store->path);
    free(store);
}

SohLearner *soh_learner_store_current(SohLearnerStore *store) {
    if (store == NULL) {
        return NULL;
    }
    pthread_mutex_lock(&store->mu);
    SohLearner *out = store->enabled ? store->learner : NULL;
    pthread_mutex_unlock(&store->mu);
    return out;
}

bool soh_learner_store_is_enabled(SohLearnerStore *store) {
    if (store == NULL) {
        return false;
    }
    pthread_mutex_lock(&store->mu);
    bool enabled = store->enabled;
    pthread_mutex_unlock(&store->mu);
    return enabled;
}

void soh_learner_store_set_enabled(SohLearnerStore *store, bool enabled) {
    if (store == NULL) {
        return;
    }
    pthread_mutex_lock(&store->mu);
    store->enabled = enabled;
    pthread_mutex_unlock(&store->mu);
}

void soh_learner_store_note_mutation(SohLearnerStore *store) {
    if (store == NULL || store->learner == NULL) {
        return;
    }
    SohLearnerStats stats = {0, 0, 0};
    if (soh_learner_stats(store->learner, &stats) != SOH_STATUS_OK) {
        return;
    }
    pthread_mutex_lock(&store->mu);
    if (stats.revision != store->last_seen_revision) {
        store->last_seen_revision = stats.revision;
        if (store->path != NULL && !store->pending_delete) {
            store->dirty_save = true;
            compute_deadline_ms(store->debounce_ms, &store->save_deadline);
            pthread_cond_signal(&store->cv);
        }
    }
    pthread_mutex_unlock(&store->mu);
}

bool soh_learner_store_forget_last(SohLearnerStore *store) {
    if (store == NULL || store->learner == NULL) {
        return false;
    }
    uint32_t undid = 0u;
    if (soh_learner_forget_last(store->learner, &undid) != SOH_STATUS_OK) {
        return false;
    }
    if (undid != 0u) {
        soh_learner_store_note_mutation(store);
        return true;
    }
    return false;
}

void soh_learner_store_reset_all(SohLearnerStore *store) {
    if (store == NULL || store->learner == NULL) {
        return;
    }
    (void)soh_learner_clear(store->learner);
    SohLearnerStats stats = {0, 0, 0};
    (void)soh_learner_stats(store->learner, &stats);
    pthread_mutex_lock(&store->mu);
    store->last_seen_revision = stats.revision;
    if (store->path != NULL) {
        store->dirty_save = false;
        store->pending_delete = true;
        store->delete_revision = stats.revision;
        pthread_cond_signal(&store->cv);
    }
    pthread_mutex_unlock(&store->mu);
}

bool soh_learner_store_stats(SohLearnerStore *store, SohLearnerStats *out) {
    if (store == NULL || store->learner == NULL || out == NULL) {
        return false;
    }
    return soh_learner_stats(store->learner, out) == SOH_STATUS_OK;
}
