/*
 * soh_server.cpp — Process entrypoint, single-instance mutex, engine/LM/learner
 *                  lifecycle, session attachment state, and Win32 message loop.
 *
 * Links `soh_ffi.lib` via `include/soh_core.h` (ABI v6).
 * Never logs raw user text, reading, candidates, or context.
 */
#include <windows.h>
#include <objbase.h>
#include <shellapi.h>

#include "soh_server_internal.h"

#include <utility>

namespace soh::win {

SessionEntry::~SessionEntry() {
    if (session) {
        soh_session_free(session);
        session = nullptr;
    }
}

SohServer::SohServer(ServerConfig cfg) : cfg_(std::move(cfg)) {}

SohServer::~SohServer() { Shutdown(); }

bool SohServer::Init(HINSTANCE instance) {
    instance_ = instance;
    pipe_name_ = BuildUserPipeName(cfg_.pipe_suffix);

    /* Ensure single instance per user (+ optional test suffix). */
    std::wstring mutex_name = L"Local\\SohImeServer-" + GetCurrentUserSidString();
    if (!cfg_.pipe_suffix.empty()) {
        mutex_name += L"-";
        mutex_name += cfg_.pipe_suffix;
    }
    single_mutex_ = CreateMutexW(nullptr, TRUE, mutex_name.c_str());
    if (!single_mutex_ || GetLastError() == ERROR_ALREADY_EXISTS) {
        if (single_mutex_) {
            CloseHandle(single_mutex_);
            single_mutex_ = nullptr;
        }
        return false;
    }

    /* 1. Open system dictionary (fallback to built-in synthetic dictionary). */
    std::string dict_utf8 = Utf16ToUtf8(std::u16string(
        reinterpret_cast<const char16_t *>(cfg_.dict_path.c_str()),
        cfg_.dict_path.size()));
    if (!dict_utf8.empty()) {
        if (soh_engine_new_with_dictionary(
                SOH_ABI_VERSION,
                reinterpret_cast<const uint8_t *>(dict_utf8.data()),
                dict_utf8.size(),
                &engine_) != SOH_STATUS_OK) {
            engine_ = nullptr;
        }
    }
    if (!engine_) {
        if (soh_engine_new(SOH_ABI_VERSION, &engine_) != SOH_STATUS_OK || !engine_) {
            return false;
        }
    }
    SohStr lbl{};
    if (soh_engine_dictionary_label(engine_, &lbl) == SOH_STATUS_OK && lbl.ptr &&
        lbl.len_bytes > 0) {
        dict_label_.assign(reinterpret_cast<const char *>(lbl.ptr), lbl.len_bytes);
    }

    /* 2. Open personal learning store (off the typing path). */
    if (!cfg_.disable_learner) {
        std::string learn_utf8;
        if (!cfg_.learner_path.empty()) {
            learn_utf8 = Utf16ToUtf8(std::u16string(
                reinterpret_cast<const char16_t *>(cfg_.learner_path.c_str()),
                cfg_.learner_path.size()));
        } else {
            learn_utf8 = DefaultLearnerPathUtf8();
        }
        learner_.Start(std::move(learn_utf8));
    } else {
        learner_.set_enabled(false);
    }

    /* 3. Load local LM asynchronously so typing never blocks at startup. */
    if (!cfg_.lm_path.empty()) {
        std::string lm_utf8 = Utf16ToUtf8(std::u16string(
            reinterpret_cast<const char16_t *>(cfg_.lm_path.c_str()),
            cfg_.lm_path.size()));
        lm_loader_ = std::thread([this, lm_utf8]() {
            SohLm *opened = nullptr;
            if (soh_lm_open(
                    SOH_ABI_VERSION,
                    reinterpret_cast<const uint8_t *>(lm_utf8.data()),
                    lm_utf8.size(),
                    &opened) == SOH_STATUS_OK &&
                opened) {
                if (stopping_.load(std::memory_order_acquire)) {
                    soh_lm_free(opened);
                } else {
                    lm_.store(opened, std::memory_order_release);
                }
            }
        });
    }

    /* 4. Create hidden message/tray window & candidate popup unless headless. */
    if (!CreateControlWindow()) {
        return false;
    }
    if (!cfg_.headless) {
        popup_.Create(instance_);
        InstallTrayIcon();
    }

    /* 5. Create manual-reset stop event & start Named Pipe accept thread. */
    stop_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!stop_event_) {
        return false;
    }
    accept_thread_ = std::thread(&SohServer::AcceptLoop, this);
    return true;
}

int SohServer::RunMessageLoop() {
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    Shutdown();
    return 0;
}

void SohServer::Shutdown() {
    bool expected = false;
    if (!stopping_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    /* Signal stop_event_ so overlapped ConnectNamedPipe, ReadFile, and WriteFile
     * abort immediately without stalling or risking UAF on detached threads. */
    if (stop_event_) {
        SetEvent(stop_event_);
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    std::vector<ClientWorker> to_join;
    {
        std::lock_guard<std::mutex> lock(clients_mu_);
        to_join = std::move(client_workers_);
        client_workers_.clear();
    }
    for (auto &w : to_join) {
        if (w.thread.joinable()) {
            w.thread.join();
        }
    }
    if (lm_loader_.joinable()) {
        lm_loader_.join();
    }
    {
        std::lock_guard<std::mutex> lock(sessions_mu_);
        sessions_.clear();
    }
    learner_.Shutdown();
    SohLm *m = lm_.exchange(nullptr, std::memory_order_acq_rel);
    if (m) soh_lm_free(m);
    if (engine_) {
        soh_engine_free(engine_);
        engine_ = nullptr;
    }
    RemoveTrayIcon();
    popup_.Destroy();
    if (ctrl_hwnd_) {
        SetWindowLongPtrW(ctrl_hwnd_, GWLP_USERDATA, 0);
        DestroyWindow(ctrl_hwnd_);
        ctrl_hwnd_ = nullptr;
    }
    if (stop_event_) {
        CloseHandle(stop_event_);
        stop_event_ = nullptr;
    }
    if (single_mutex_) {
        ReleaseMutex(single_mutex_);
        CloseHandle(single_mutex_);
        single_mutex_ = nullptr;
    }
}

std::shared_ptr<SessionEntry> SohServer::GetOrCreateSession(uint64_t sid) {
    std::lock_guard<std::mutex> lock(sessions_mu_);
    auto it = sessions_.find(sid);
    if (it != sessions_.end()) return it->second;
    auto entry = std::make_shared<SessionEntry>();
    if (soh_session_new(engine_, &entry->session) != SOH_STATUS_OK || !entry->session) {
        return nullptr;
    }
    sessions_[sid] = entry;
    return entry;
}

void SohServer::CloseSession(uint64_t sid) {
    {
        std::lock_guard<std::mutex> lock(sessions_mu_);
        sessions_.erase(sid);
    }
    PostHidePopup(sid);
}

bool SohServer::EnsureSessionInitializedLocked(SessionEntry &e) {
    if (e.session) return true;
    SohSession *fresh = nullptr;
    if (soh_session_new(engine_, &fresh) != SOH_STATUS_OK || !fresh) {
        return false;
    }
    e.session = fresh;
    e.applied_features = UINT32_MAX;
    e.attached_lm = nullptr;
    e.attached_learner = false;
    return true;
}

void SohServer::RecoverSessionLocked(SessionEntry &e, SohResponse *sr) {
    if (e.session) {
        /* Cancel first to unpoison the session before clearing context/attachments. */
        const int32_t cancel_rc = soh_session_cancel(e.session, sr);
        if (cancel_rc == SOH_STATUS_OK) {
            soh_session_clear_context(e.session);
            soh_session_clear_adaptation(e.session);
            soh_session_set_lm(e.session, nullptr);
            soh_session_set_learner(e.session, nullptr);
        } else {
            soh_session_free(e.session);
            e.session = nullptr;
            SohSession *fresh = nullptr;
            if (soh_session_new(engine_, &fresh) == SOH_STATUS_OK && fresh) {
                e.session = fresh;
                soh_session_snapshot(e.session, sr);
            } else if (sr) {
                *sr = SohResponse{};
            }
        }
    }
    e.applied_features = UINT32_MAX;
    e.attached_lm = nullptr;
    e.attached_learner = false;
}

void SohServer::SyncSessionSecurityAndAttachments(SessionEntry &e, bool secure) {
    e.secure = secure;
    if (secure) {
        /* 5-layer secure input cutoff. */
        soh_session_set_features(e.session, 0u);
        soh_session_clear_context(e.session);
        soh_session_clear_adaptation(e.session);
        soh_session_set_lm(e.session, nullptr);
        soh_session_set_learner(e.session, nullptr);
        e.applied_features = 0u;
        e.attached_lm = nullptr;
        e.attached_learner = false;
        return;
    }

    const uint32_t want_features = EffectiveFeatureMask(false, learner_.enabled());
    if (e.applied_features != want_features) {
        soh_session_set_features(e.session, want_features);
        e.applied_features = want_features;
    }
    const SohLm *cur_lm = lm_.load(std::memory_order_acquire);
    if (cur_lm && e.attached_lm != cur_lm) {
        soh_session_set_lm(e.session, cur_lm);
        e.attached_lm = cur_lm;
    }
    if (learner_.enabled() && learner_.handle()) {
        if (!e.attached_learner) {
            soh_session_set_learner(e.session, learner_.handle());
            e.attached_learner = true;
        }
    } else if (e.attached_learner) {
        soh_session_set_learner(e.session, nullptr);
        e.attached_learner = false;
    }
}

void SohServer::ReapFinishedClients() {
    std::vector<std::thread> finished;
    {
        std::lock_guard<std::mutex> lock(clients_mu_);
        auto it = client_workers_.begin();
        while (it != client_workers_.end()) {
            if (it->done && it->done->load(std::memory_order_acquire)) {
                finished.push_back(std::move(it->thread));
                it = client_workers_.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto &t : finished) {
        if (t.joinable()) t.join();
    }
}

namespace {

std::wstring ExeDirectory() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L".";
    std::wstring s(buf, n);
    size_t slash = s.find_last_of(L"\\/");
    return (slash == std::wstring::npos) ? L"." : s.substr(0, slash);
}

ServerConfig ParseArgs() {
    ServerConfig cfg{};
    const std::wstring dir = ExeDirectory();
    cfg.dict_path = dir + L"\\system.sohdict";
    cfg.lm_path = dir + L"\\system.sohlm";

    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return cfg;
    for (int i = 1; i < argc; ++i) {
        std::wstring arg = argv[i];
        if (arg == L"--dict" && i + 1 < argc) {
            cfg.dict_path = argv[++i];
        } else if (arg == L"--lm" && i + 1 < argc) {
            cfg.lm_path = argv[++i];
        } else if (arg == L"--learner" && i + 1 < argc) {
            cfg.learner_path = argv[++i];
        } else if (arg == L"--pipe-suffix" && i + 1 < argc) {
            cfg.pipe_suffix = argv[++i];
        } else if (arg == L"--no-learner") {
            cfg.disable_learner = true;
        } else if (arg == L"--headless") {
            cfg.headless = true;
        }
    }
    LocalFree(argv);
    return cfg;
}

} /* namespace */

} /* namespace soh::win */

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    soh::win::ServerConfig cfg = soh::win::ParseArgs();
    soh::win::SohServer server(std::move(cfg));
    int rc = 0;
    if (server.Init(instance)) {
        rc = server.RunMessageLoop();
    }
    CoUninitialize();
    return rc;
}
