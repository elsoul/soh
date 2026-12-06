/*
 * soh_win_learner.cpp — Debounced background persistence for Windows personal learning.
 */
#include "soh_win_learner.h"

#include <windows.h>
#include <shlobj.h>

#include <chrono>

#include "../common/soh_win_logic.h"

namespace soh::win {

std::string DefaultLearnerPathUtf8() {
    PWSTR local_app_data = nullptr;
    if (FAILED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &local_app_data)) ||
        !local_app_data) {
        return {};
    }
    std::u16string dir_u16(reinterpret_cast<const char16_t *>(local_app_data));
    CoTaskMemFree(local_app_data);
    std::string dir = Utf16ToUtf8(dir_u16);
    if (dir.empty()) return {};
    if (dir.back() != '\\' && dir.back() != '/') {
        dir.push_back('\\');
    }
    return dir + "Soh\\personal.sohlearn";
}

WinLearnerStore::~WinLearnerStore() { Shutdown(); }

bool WinLearnerStore::Start(std::string utf8_path, uint32_t debounce_ms) {
    path_utf8_ = std::move(utf8_path);
    debounce_ms_ = debounce_ms;
    SohLearner *loaded = nullptr;
    if (!path_utf8_.empty()) {
        int32_t rc = soh_learner_open_file(
            SOH_ABI_VERSION,
            reinterpret_cast<const uint8_t *>(path_utf8_.data()),
            path_utf8_.size(),
            &loaded);
        if (rc != SOH_STATUS_OK) {
            loaded = nullptr;
        }
    }
    if (!loaded) {
        if (soh_learner_new(SOH_ABI_VERSION, &loaded) != SOH_STATUS_OK || !loaded) {
            return false;
        }
    }
    learner_.store(loaded, std::memory_order_release);
    SohLearnerStats st{};
    if (soh_learner_stats(loaded, &st) == SOH_STATUS_OK) {
        saved_revision_ = st.revision;
        delete_revision_ = st.revision;
    }
    stop_ = false;
    pending_save_ = false;
    pending_delete_ = false;
    save_deadline_ = std::chrono::steady_clock::time_point{};
    worker_ = std::thread(&WinLearnerStore::WorkerLoop, this);
    return true;
}

void WinLearnerStore::NotifyMaybeMutated() {
    SohLearner *l = learner_.load(std::memory_order_acquire);
    if (!l || path_utf8_.empty()) return;
    SohLearnerStats st{};
    if (soh_learner_stats(l, &st) != SOH_STATUS_OK) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (!stop_ && st.revision != saved_revision_) {
        pending_save_ = true;
        save_deadline_ =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(debounce_ms_);
        cv_.notify_one();
    }
}

bool WinLearnerStore::ForgetLast() {
    SohLearner *l = learner_.load(std::memory_order_acquire);
    if (!l) return false;
    uint32_t removed = 0u;
    if (soh_learner_forget_last(l, &removed) != SOH_STATUS_OK) {
        return false;
    }
    if (removed != 0u) {
        NotifyMaybeMutated();
        return true;
    }
    return false;
}

void WinLearnerStore::ClearAll() {
    SohLearner *l = learner_.load(std::memory_order_acquire);
    if (!l) return;
    soh_learner_clear(l);
    SohLearnerStats st{};
    soh_learner_stats(l, &st);
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) return;
    delete_revision_ = st.revision;
    pending_save_ = false;
    pending_delete_ = true;
    cv_.notify_one();
}

void WinLearnerStore::Shutdown() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        SohLearner *l = learner_.load(std::memory_order_acquire);
        SohLearnerStats st{};
        if (l && !path_utf8_.empty() &&
            soh_learner_stats(l, &st) == SOH_STATUS_OK &&
            st.revision != saved_revision_ &&
            (!pending_delete_ || st.revision != delete_revision_)) {
            pending_save_ = true;
        }
        stop_ = true;
    }
    cv_.notify_one();
    if (worker_.joinable()) {
        worker_.join();
    }
    SohLearner *l = learner_.exchange(nullptr, std::memory_order_acq_rel);
    if (l) {
        soh_learner_free(l);
    }
}

void WinLearnerStore::PerformIoStepLocked(std::unique_lock<std::mutex> &lock, bool exiting) {
    if (path_utf8_.empty()) {
        pending_delete_ = false;
        pending_save_ = false;
        return;
    }

    if (pending_delete_) {
        const uint64_t del_rev = delete_revision_;
        pending_delete_ = false;
        lock.unlock();
        const int32_t rc = soh_learner_delete_file(
            reinterpret_cast<const uint8_t *>(path_utf8_.data()),
            path_utf8_.size());
        lock.lock();
        if (rc == SOH_STATUS_OK) {
            saved_revision_ = del_rev;
        }
        SohLearner *l = learner_.load(std::memory_order_acquire);
        SohLearnerStats after{};
        if (l && soh_learner_stats(l, &after) == SOH_STATUS_OK &&
            after.revision != del_rev && after.revision != saved_revision_ &&
            !pending_delete_) {
            pending_save_ = true;
            if (!exiting) {
                save_deadline_ =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(debounce_ms_);
            }
        } else if (!pending_delete_) {
            pending_save_ = false;
        }
        return;
    }

    if (pending_save_) {
        pending_save_ = false;
        SohLearner *l = learner_.load(std::memory_order_acquire);
        SohLearnerStats before{};
        if (!l || soh_learner_stats(l, &before) != SOH_STATUS_OK) {
            return;
        }
        if (before.revision == saved_revision_) {
            return;
        }
        lock.unlock();
        const int32_t rc = soh_learner_save_file(
            l,
            reinterpret_cast<const uint8_t *>(path_utf8_.data()),
            path_utf8_.size());
        lock.lock();
        if (rc == SOH_STATUS_OK) {
            saved_revision_ = before.revision;
            SohLearnerStats after{};
            if (soh_learner_stats(l, &after) == SOH_STATUS_OK &&
                after.revision != saved_revision_ && !pending_delete_) {
                pending_save_ = true;
                if (!exiting) {
                    save_deadline_ = std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(debounce_ms_);
                }
            }
        }
    }
}

void WinLearnerStore::WorkerLoop() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        if (stop_) {
            /* Drain pending delete and any subsequent pending save in a bounded
             * loop (max 2 passes) so Shutdown() never loses post-reset learning
             * and can never spin on persistent I/O errors. */
            for (int pass = 0; pass < 2 && (pending_delete_ || pending_save_); ++pass) {
                PerformIoStepLocked(lock, /*exiting=*/true);
            }
            break;
        }
        if (pending_delete_) {
            PerformIoStepLocked(lock, /*exiting=*/false);
            continue;
        }
        if (pending_save_) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= save_deadline_) {
                PerformIoStepLocked(lock, /*exiting=*/false);
                continue;
            }
            cv_.wait_until(lock, save_deadline_);
            continue;
        }
        cv_.wait(lock, [this]() { return stop_ || pending_delete_ || pending_save_; });
    }
}

} /* namespace soh::win */
