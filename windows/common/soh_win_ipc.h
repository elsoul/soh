/*
 * soh_win_ipc.h — Per-user Windows Named Pipe transport (`soh_tsf.dll` <-> `soh-server.exe`).
 */
#pragma once
#ifndef SOH_WIN_IPC_H
#define SOH_WIN_IPC_H

#include <windows.h>

#include <cstdint>
#include <string>
#include <vector>

#include "soh_win_logic.h"

namespace soh::win {

/* Custom window message posted by `soh-server.exe` to a TSF client's hidden
 * message-only window when the user clicks a candidate row in the popup.
 * wParam = candidate 0-based absolute index in the focused list;
 * lParam = 64-bit candidate_list_id (prevents stale-list commits). */
constexpr UINT kWmSohCandidateClick = WM_APP + 0x51;

/* Returns true when the current process token is an AppContainer sandbox token. */
bool IsRunningInAppContainer();

/* Returns the current user's SID string (e.g. L"S-1-5-21-..."), or empty on failure. */
std::wstring GetCurrentUserSidString();

/* Returns the user-private pipe name `\\.\pipe\soh-ime-<SID>` (with optional custom suffix for tests). */
std::wstring BuildUserPipeName(const std::wstring &suffix = L"");

/* Creates a SECURITY_ATTRIBUTES + PSECURITY_DESCRIPTOR allowing SYSTEM, Administrators,
 * the current user SID, and AppContainer (`AC`) packages, denying all other users.
 * Caller must free `*out_sd` with `LocalFree`. */
bool CreateUserAndAppContainerSecurityDescriptor(PSECURITY_DESCRIPTOR *out_sd);

/* Verifies that the client connected to `pipe` belongs to the same Windows user SID
 * as the current process (including same-user AppContainer clients). Must be called
 * after at least one byte has been read from `pipe` so ImpersonateNamedPipeClient
 * has a message security context. Fail-closed on any API error. */
bool VerifyNamedPipeClientSameUser(HANDLE pipe);

/* Overlapped framed read/write helpers over a FILE_FLAG_OVERLAPPED pipe HANDLE.
 * Enforces `timeout_ms` (or `INFINITE`) and aborts cleanly if `cancel_event` is signaled. */
bool WriteFramedMessageOverlapped(HANDLE pipe,
                                  const std::vector<uint8_t> &frame,
                                  DWORD timeout_ms,
                                  HANDLE cancel_event = nullptr);
bool ReadFramedMessageOverlapped(HANDLE pipe,
                                 std::vector<uint8_t> *out_payload,
                                 DWORD timeout_ms,
                                 HANDLE cancel_event = nullptr);

/* Persistent per-thread Named Pipe client with strict overlapped deadline timeout
 * and optional automatic `soh-server.exe` launch on first connection (skipped in AppContainer). */
class PipeClient {
public:
    explicit PipeClient(std::wstring pipe_name = L"");
    ~PipeClient();

    PipeClient(const PipeClient &) = delete;
    PipeClient &operator=(const PipeClient &) = delete;

    bool is_connected() const { return pipe_ != INVALID_HANDLE_VALUE; }

    /* Sends `req` and reads `resp` within a strict total deadline of `timeout_ms`.
     * Never blocks indefinitely; on timeout or transport error cancels pending I/O,
     * closes the handle, and returns false (fail-open). */
    bool Call(const IpcRequest &req,
              IpcResponse *resp,
              DWORD timeout_ms = 150u,
              bool allow_launch = true);

    /* Non-blocking warm-up launch of `soh-server.exe` when outside AppContainer
     * and the per-user pipe is not already listening. Never waits for readiness. */
    void WarmUpServer();

    void Close();

private:
    bool EnsureConnected(ULONGLONG deadline_ms, bool allow_launch);
    void TryAutoLaunchServer();

    std::wstring pipe_name_;
    HANDLE pipe_ = INVALID_HANDLE_VALUE;
    ULONGLONG last_launch_attempt_ms_ = 0u;
};

} /* namespace soh::win */

#endif /* SOH_WIN_IPC_H */
