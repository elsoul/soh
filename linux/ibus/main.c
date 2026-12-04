/*
 * main.c — Entry point for ibus-engine-soh (Ubuntu / Linux IBus host).
 *
 * - Caps OpenBLAS thread count via `openblas_set_num_threads` (in addition to
 *   env defaults) because libopenblas initializes its pool in an ELF
 *   constructor before `main()` runs; honors explicit user env overrides.
 * - Opens system dictionary at startup (falling back to built-in dictionary).
 * - Opens local small LM (`.sohlm`) on a background GThread so startup never
 *   blocks input.
 * - Loads shared M4 personal learner (`learning.sohlearn`, 0600) with debounced
 *   background persistence and flushes synchronously on SIGTERM/SIGINT/ibus exit.
 */
#define _POSIX_C_SOURCE 200809L

#include "soh_core.h"
#include "soh_ibus_engine.h"
#include "soh_ibus_learner.h"
#include "soh_ibus_logic.h"

#include <glib-unix.h>
#include <ibus.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef SOH_USE_CBLAS
extern void openblas_set_num_threads(int num_threads);
extern int openblas_get_num_threads(void);
#endif

#ifndef SOH_DATADIR
#define SOH_DATADIR "/usr/local/share/soh"
#endif

#ifndef SOH_VERSION_STR
#define SOH_VERSION_STR "0.1.0"
#endif

static SohSharedRuntime g_shared = {0};

static char *resolve_data_file(const char *env_override, const char *filename) {
    const char *override = getenv(env_override);
    if (override != NULL && override[0] != '\0') {
        return g_strdup(override);
    }

    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg != NULL && xdg[0] != '\0') {
        char *p = g_build_filename(xdg, "soh", filename, NULL);
        if (g_file_test(p, G_FILE_TEST_IS_REGULAR)) {
            return p;
        }
        g_free(p);
    } else {
        const char *home = getenv("HOME");
        if (home != NULL && home[0] != '\0') {
            char *p = g_build_filename(home, ".local", "share", "soh", filename, NULL);
            if (g_file_test(p, G_FILE_TEST_IS_REGULAR)) {
                return p;
            }
            g_free(p);
        }
    }

    char *sys_local = g_build_filename(SOH_DATADIR, filename, NULL);
    if (g_file_test(sys_local, G_FILE_TEST_IS_REGULAR)) {
        return sys_local;
    }
    g_free(sys_local);

    char *sys_usr = g_build_filename("/usr/share/soh", filename, NULL);
    if (g_file_test(sys_usr, G_FILE_TEST_IS_REGULAR)) {
        return sys_usr;
    }
    g_free(sys_usr);
    return NULL;
}

static char *resolve_learner_path(void) {
    const char *override = getenv("SOH_LEARNER_PATH");
    if (override != NULL && override[0] != '\0') {
        return g_strdup(override);
    }
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg != NULL && xdg[0] != '\0') {
        return g_build_filename(xdg, "soh", "learning.sohlearn", NULL);
    }
    const char *home = getenv("HOME");
    if (home != NULL && home[0] != '\0') {
        return g_build_filename(home, ".local", "share", "soh", "learning.sohlearn", NULL);
    }
    return NULL;
}

typedef struct LmLoadArgs {
    char *path;
    SohSharedRuntime *runtime;
} LmLoadArgs;

static gpointer lm_loader_thread(gpointer data) {
    LmLoadArgs *args = (LmLoadArgs *)data;
    if (args->path != NULL) {
        SohLm *lm = NULL;
        int32_t st = soh_lm_open(SOH_ABI_VERSION,
                                 (const uint8_t *)args->path,
                                 strlen(args->path),
                                 &lm);
        if (st == SOH_STATUS_OK && lm != NULL) {
            g_atomic_pointer_set(&args->runtime->lm_atomic, lm);
            if (args->runtime->debug_logging) {
                SohStr label = {NULL, 0u};
                if (soh_lm_label(lm, &label) == SOH_STATUS_OK && label.ptr != NULL) {
                    fprintf(stderr, "soh-ibus: lm loaded (%.*s)\n",
                            (int)label.len_bytes, (const char *)label.ptr);
                }
            }
        } else if (args->runtime->debug_logging) {
            fprintf(stderr, "soh-ibus: lm open skipped/failed status=%d\n", st);
        }
    }
    g_free(args->path);
    g_free(args);
    return NULL;
}

static void on_bus_disconnected(IBusBus *bus, gpointer user_data) {
    (void)bus;
    (void)user_data;
    ibus_quit();
}

static gboolean on_unix_signal(gpointer user_data) {
    (void)user_data;
    ibus_quit();
    return G_SOURCE_REMOVE;
}

static void print_usage(void) {
    printf("usage: ibus-engine-soh [--ibus] [--debug] [--version] [--help]\n");
}

int main(int argc, char **argv) {
    bool launched_by_ibus = false;
    bool debug = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ibus") == 0 || strcmp(argv[i], "-i") == 0) {
            launched_by_ibus = true;
        } else if (strcmp(argv[i], "--debug") == 0 || strcmp(argv[i], "-d") == 0) {
            debug = true;
        } else if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-V") == 0) {
            printf("ibus-engine-soh %s (soh-core ABI %u)\n",
                   SOH_VERSION_STR, (unsigned)soh_abi_version());
            return 0;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage();
            return 0;
        } else {
            fprintf(stderr, "ibus-engine-soh: unknown option: %s\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    /* Size OpenBLAS thread pool sensibly for low-latency on-device LM scoring
     * (bounded to 1..6 threads to avoid 32-thread barrier contention while
     * keeping Space latency <25 ms on multi-core x86_64 CPUs; honors any
     * explicit user env override). Note: `libopenblas` runs `gotoblas_init` in
     * an ELF constructor BEFORE `main()`, so `setenv()` alone does not reduce
     * OpenBLAS threads when launched by `ibus-daemon`; we MUST also invoke
     * `openblas_set_num_threads()` directly. */
    const bool has_blas_override =
        (getenv("OPENBLAS_NUM_THREADS") != NULL && getenv("OPENBLAS_NUM_THREADS")[0] != '\0') ||
        (getenv("GOTO_NUM_THREADS") != NULL && getenv("GOTO_NUM_THREADS")[0] != '\0') ||
        (getenv("OMP_NUM_THREADS") != NULL && getenv("OMP_NUM_THREADS")[0] != '\0');
    const int blas_threads = soh_ibus_default_blas_threads(sysconf(_SC_NPROCESSORS_ONLN));
    char blas_buf[16];
    snprintf(blas_buf, sizeof(blas_buf), "%d", blas_threads);
    setenv("OPENBLAS_NUM_THREADS", blas_buf, 0);
    setenv("OMP_NUM_THREADS", blas_buf, 0);
    setenv("GOTO_NUM_THREADS", blas_buf, 0);
#ifdef SOH_USE_CBLAS
    if (!has_blas_override) {
        openblas_set_num_threads(blas_threads);
    }
    if (debug) {
        fprintf(stderr, "soh-ibus: openblas threads=%d\n", openblas_get_num_threads());
    }
#else
    (void)has_blas_override;
#endif

    g_shared.debug_logging = debug;

    /* 1. Open system dictionary (fallback to built-in synthetic dictionary). */
    char *dict_path = resolve_data_file("SOH_DICT_PATH", "system.sohdict");
    int32_t dict_st = SOH_STATUS_DICTIONARY;
    if (dict_path != NULL) {
        dict_st = soh_engine_new_with_dictionary(SOH_ABI_VERSION,
                                                 (const uint8_t *)dict_path,
                                                 strlen(dict_path),
                                                 &g_shared.engine);
        g_free(dict_path);
    }
    if (dict_st != SOH_STATUS_OK || g_shared.engine == NULL) {
        if (soh_engine_new(SOH_ABI_VERSION, &g_shared.engine) != SOH_STATUS_OK) {
            fprintf(stderr, "ibus-engine-soh: failed to initialize core engine\n");
            return 1;
        }
    }
    if (debug) {
        SohStr label = {NULL, 0u};
        if (soh_engine_dictionary_label(g_shared.engine, &label) == SOH_STATUS_OK &&
            label.ptr != NULL) {
            fprintf(stderr, "soh-ibus: engine ready (abi=%u dict=%.*s)\n",
                    (unsigned)soh_abi_version(),
                    (int)label.len_bytes,
                    (const char *)label.ptr);
        }
    }

    /* 2. Open personal learner store (debounced 1500 ms background saves). */
    char *learner_path = resolve_learner_path();
    g_shared.learner_store = soh_learner_store_new(learner_path, 1500u);
    g_free(learner_path);

    /* 3. Load local small LM off the main thread so startup never blocks typing. */
    char *lm_path = resolve_data_file("SOH_LM_PATH", "system.sohlm");
    GThread *lm_thread = NULL;
    if (lm_path != NULL) {
        LmLoadArgs *args = g_new0(LmLoadArgs, 1);
        args->path = lm_path;
        args->runtime = &g_shared;
        lm_thread = g_thread_new("soh-lm-load", lm_loader_thread, args);
    }

    soh_ibus_set_shared_runtime(&g_shared);

    /* 4. Connect to IBus and register the Soh engine factory. */
    ibus_init();
    IBusBus *bus = ibus_bus_new();
    if (!ibus_bus_is_connected(bus)) {
        fprintf(stderr, "ibus-engine-soh: cannot connect to IBus daemon\n");
        g_object_unref(bus);
        if (lm_thread != NULL) {
            g_thread_join(lm_thread);
        }
        soh_lm_free((SohLm *)g_atomic_pointer_get(&g_shared.lm_atomic));
        soh_learner_store_shutdown_and_free(g_shared.learner_store);
        soh_engine_free(g_shared.engine);
        return 1;
    }

    g_signal_connect(bus, "disconnected", G_CALLBACK(on_bus_disconnected), NULL);
    g_unix_signal_add(SIGTERM, on_unix_signal, NULL);
    g_unix_signal_add(SIGINT, on_unix_signal, NULL);

    IBusFactory *factory = ibus_factory_new(ibus_bus_get_connection(bus));
    g_object_ref_sink(factory);
    ibus_factory_add_engine(factory, "soh", SOH_TYPE_IBUS_ENGINE);

    if (launched_by_ibus) {
        ibus_bus_request_name(bus, "org.freedesktop.IBus.Soh", 0u);
    } else {
        IBusComponent *component = ibus_component_new(
            "org.freedesktop.IBus.Soh",
            "Soh Japanese Input Method",
            SOH_VERSION_STR,
            "Apache-2.0",
            "ELSOUL LABO",
            "https://github.com/elsoul/soh",
            "",
            "ibus-soh");
        g_object_ref_sink(component);
        ibus_component_add_engine(
            component,
            ibus_engine_desc_new(
                "soh",
                "Soh",
                "Soh Japanese Input Method (On-device local LM)",
                "ja",
                "Apache-2.0",
                "ELSOUL LABO",
                "",
                "default"));
        ibus_bus_register_component(bus, component);
        g_object_unref(component);
    }

    ibus_main();

    /* Clean shutdown: wait for LM loader, flush personal learning synchronously. */
    g_object_unref(factory);
    g_object_unref(bus);

    if (lm_thread != NULL) {
        g_thread_join(lm_thread);
    }
    soh_lm_free((SohLm *)g_atomic_pointer_get(&g_shared.lm_atomic));
    soh_learner_store_shutdown_and_free(g_shared.learner_store);
    soh_engine_free(g_shared.engine);
    return 0;
}
