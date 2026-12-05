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

bool WinLearnerStore::Start(std::string utf8_path) {
    path_utf8_ = std::move(utf8_path);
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
    }
    stop_ = false;
    pending_save_ = false;
    pending_delete_ = false;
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
        cv_.notify_one();
    }
}

void WinLearnerStore::ClearAll() {
    SohLearner *l = learner_.load(std::memory_order_acquire);
    if (!l) return;
    soh_learner_clear(l);
    SohLearnerStats st{};
    soh_learner_stats(l, &st);
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) return;
    saved_revision_ = st.revision;
    pending_save_ = false;
    pending_delete_ = true;
    cv_.notify_one();
}

void WinLearnerStore::Shutdown() {
    {
        std::lock_guard<std::mutex> lock(mu_);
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

void WinLearnerStore::WorkerLoop() {
    using namespace std::chrono_literals;
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        cv_.wait(lock, [this]() { return stop_ || pending_save_ || pending_delete_; });

        if (!stop_ && pending_save_ && !pending_delete_) {
            cv_.wait_for(lock, 1500ms, [this]() { return stop_ || pending_delete_; });
        }

        const bool do_delete = pending_delete_;
        const bool do_save = !do_delete && pending_save_;
        pending_delete_ = false;
        pending_save_ = false;
        const bool exiting = stop_;
        lock.unlock();

        if (!path_utf8_.empty()) {
            if (do_delete) {
                soh_learner_delete_file(
                    reinterpret_cast<const uint8_t *>(path_utf8_.data()),
                    path_utf8_.size());
            } else if (do_save) {
                SohLearner *l = learner_.load(std::memory_order_acquire);
                SohLearnerStats st{};
                if (l && soh_learner_stats(l, &st) == SOH_STATUS_OK) {
                    if (soh_learner_save_file(
                            l,
                            reinterpret_cast<const uint8_t *>(path_utf8_.data()),
                            path_utf8_.size()) == SOH_STATUS_OK) {
                        std::lock_guard<std::mutex> g(mu_);
                        saved_revision_ = st.revision;
                    }
                }
            }
        }

        if (exiting) break;
        lock.lock();
    }
}

} /* namespace soh::win */
