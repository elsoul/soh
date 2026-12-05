/*
 * soh_win_learner.h — Shared personal learning coordinator for soh-server.exe.
 *
 * Mirrors macOS/Linux M4 persistence: loads `%LOCALAPPDATA%\Soh\personal.sohlearn`
 * at startup, debounces disk writes on a background thread (1.5 s), and flushes
 * synchronously on clean shutdown. Never performs file I/O on key events.
 */
#ifndef SOH_WIN_LEARNER_H
#define SOH_WIN_LEARNER_H

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "soh_core.h"

namespace soh::win {

class WinLearnerStore {
public:
    WinLearnerStore() = default;
    ~WinLearnerStore();

    WinLearnerStore(const WinLearnerStore &) = delete;
    WinLearnerStore &operator=(const WinLearnerStore &) = delete;

    /* Initializes the shared SohLearner from `utf8_path` (or creates empty if absent)
     * and starts the debounced background persistence worker. */
    bool Start(std::string utf8_path);

    /* Flushes any pending revision synchronously and stops the background thread. */
    void Shutdown();

    SohLearner *handle() const { return learner_.load(std::memory_order_acquire); }
    bool enabled() const { return enabled_.load(std::memory_order_acquire); }
    void set_enabled(bool on) { enabled_.store(on, std::memory_order_release); }

    /* Non-blocking signal after a session call that may have incremented revision. */
    void NotifyMaybeMutated();

    /* Clears all learned entries in memory and deletes the backing file off-thread. */
    void ClearAll();

private:
    void WorkerLoop();

    std::string path_utf8_;
    std::atomic<SohLearner *> learner_{nullptr};
    std::atomic<bool> enabled_{true};

    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool pending_save_ = false;
    bool pending_delete_ = false;
    uint64_t saved_revision_ = 0u;
    std::thread worker_;
};

/* Returns `%LOCALAPPDATA%\Soh\personal.sohlearn` as UTF-8, or empty on failure. */
std::string DefaultLearnerPathUtf8();

} /* namespace soh::win */

#endif /* SOH_WIN_LEARNER_H */
