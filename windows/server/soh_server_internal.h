/*
 * soh_server_internal.h — Shared internal types and SohServer class declaration
 *                         for `soh-server.exe` (`soh_server.cpp`, `soh_server_ipc.cpp`,
 *                         `soh_server_tray.cpp`).
 */
#pragma once
#ifndef SOH_SERVER_INTERNAL_H
#define SOH_SERVER_INTERNAL_H

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "soh_core.h"
#include "../common/soh_win_ipc.h"
#include "../common/soh_win_logic.h"
#include "soh_candidate_window.h"
#include "soh_win_learner.h"

#define SOH_WIDEN2(x) L##x
#define SOH_WIDEN(x) SOH_WIDEN2(x)
#define SOH_STR2(x) #x
#define SOH_STR(x) SOH_STR2(x)

#ifdef SOH_VERSION
#define SOH_VERSION_STR SOH_WIDEN(SOH_STR(SOH_VERSION))
#endif
#ifndef SOH_VERSION_STR
#define SOH_VERSION_STR L"0.8.2"
#endif

namespace soh::win {

inline constexpr UINT kWmTrayIcon = WM_APP + 0x10;
inline constexpr UINT kWmUpdatePopup = WM_APP + 0x11;
inline constexpr UINT kWmServerShutdown = WM_APP + 0x12;

inline constexpr UINT kTrayId = 1u;
inline constexpr UINT kCmdToggleLearning = 1001u;
inline constexpr UINT kCmdForgetLast = 1002u;
inline constexpr UINT kCmdClearLearning = 1003u;
inline constexpr UINT kCmdExit = 1004u;

struct ServerConfig {
    std::wstring dict_path;
    std::wstring lm_path;
    std::wstring learner_path;
    std::wstring pipe_suffix;
    bool disable_learner = false;
    bool headless = false;
};

struct SessionEntry {
    std::mutex mu;
    SohSession *session = nullptr;
    bool secure = false;
    const SohLm *attached_lm = nullptr;
    bool attached_learner = false;
    uint32_t applied_features = UINT32_MAX;
    IpcRect last_caret{};
    bool has_caret = false;
    uint64_t notify_hwnd = 0u;

    ~SessionEntry();
};

class SohServer {
public:
    explicit SohServer(ServerConfig cfg);
    ~SohServer();

    SohServer(const SohServer &) = delete;
    SohServer &operator=(const SohServer &) = delete;

    bool Init(HINSTANCE instance);
    int RunMessageLoop();
    void Shutdown();

private:
    struct ClientWorker {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> done;
    };

    /* Tray & UI control window (soh_server_tray.cpp) */
    bool CreateControlWindow();
    void InstallTrayIcon();
    void RemoveTrayIcon();
    void ShowTrayMenu();
    static LRESULT CALLBACK CtrlWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    LRESULT HandleCtrlMessage(UINT msg, WPARAM wParam, LPARAM lParam);
    void ResetAllLearning();
    void PostPopupFromReply(uint64_t sid, const SessionEntry &e, const IpcResponse &resp);
    void PostHidePopup(uint64_t sid);
    void PostServerShutdown();

    /* Session lifecycle & attachment management (soh_server.cpp) */
    std::shared_ptr<SessionEntry> GetOrCreateSession(uint64_t sid);
    void CloseSession(uint64_t sid);
    bool EnsureSessionInitializedLocked(SessionEntry &e);
    void RecoverSessionLocked(SessionEntry &e, SohResponse *sr);
    void SyncSessionSecurityAndAttachments(SessionEntry &e, bool secure);
    void ReapFinishedClients();

    /* Named Pipe listener & session RPC dispatch (soh_server_ipc.cpp) */
    void FillIpcResponse(SessionEntry &e, const SohResponse &sr, int32_t status, IpcResponse *out);
    IpcResponse Dispatch(const IpcRequest &req);
    void HandleClientPipe(HANDLE pipe, std::shared_ptr<std::atomic<bool>> done);
    void AcceptLoop();

    ServerConfig cfg_;
    HINSTANCE instance_ = nullptr;
    HANDLE single_mutex_ = nullptr;
    HANDLE stop_event_ = nullptr;
    HWND ctrl_hwnd_ = nullptr;
    bool tray_installed_ = false;
    std::wstring pipe_name_;

    SohEngine *engine_ = nullptr;
    std::string dict_label_;
    std::atomic<SohLm *> lm_{nullptr};
    WinLearnerStore learner_;
    CandidateWindow popup_;

    std::atomic<bool> stopping_{false};
    std::thread lm_loader_;
    std::thread accept_thread_;

    std::mutex clients_mu_;
    std::vector<ClientWorker> client_workers_;

    std::mutex sessions_mu_;
    std::unordered_map<uint64_t, std::shared_ptr<SessionEntry>> sessions_;
};

} /* namespace soh::win */

#endif /* SOH_SERVER_INTERNAL_H */
