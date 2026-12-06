/*
 * soh_win_ipc.cpp — User-private Named Pipe + AppContainer SDDL + Overlapped I/O transport.
 */
#include "soh_win_ipc.h"

#include <sddl.h>

#include <algorithm>
#include <vector>

namespace soh::win {

namespace {

bool IsRunningInAppContainer() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        return false;
    }
    DWORD is_ac = 0;
    DWORD ret_len = 0;
    bool ok = GetTokenInformation(token, TokenIsAppContainer, &is_ac, sizeof(is_ac), &ret_len) != 0;
    CloseHandle(token);
    return ok && is_ac != 0;
}

DWORD RemainingWaitMs(ULONGLONG deadline_ms, bool has_deadline) {
    if (!has_deadline) return INFINITE;
    const ULONGLONG now = GetTickCount64();
    if (now >= deadline_ms) return 0u;
    const ULONGLONG rem = deadline_ms - now;
    return static_cast<DWORD>(std::min<ULONGLONG>(rem, 0x7FFFFFFFull));
}

bool WaitOverlappedResult(HANDLE h,
                          OVERLAPPED *ov,
                          DWORD *out_bytes,
                          ULONGLONG deadline_ms,
                          bool has_deadline,
                          HANDLE cancel_event) {
    const DWORD wait_ms = RemainingWaitMs(deadline_ms, has_deadline);
    DWORD wr = WAIT_FAILED;
    if (cancel_event != nullptr) {
        HANDLE handles[2] = {ov->hEvent, cancel_event};
        wr = WaitForMultipleObjects(2u, handles, FALSE, wait_ms);
    } else {
        wr = WaitForSingleObject(ov->hEvent, wait_ms);
    }
    if (wr != WAIT_OBJECT_0) {
        /* Mandatory Win32 contract: cancel pending I/O and wait until kernel releases `ov`
         * before stack frame unwinds. */
        CancelIoEx(h, ov);
        DWORD ignored = 0;
        GetOverlappedResult(h, ov, &ignored, TRUE);
        return false;
    }
    return GetOverlappedResult(h, ov, out_bytes, FALSE) != FALSE;
}

bool ReadExactOverlapped(HANDLE h,
                         uint8_t *buf,
                         size_t n,
                         HANDLE ev,
                         ULONGLONG deadline_ms,
                         bool has_deadline,
                         HANDLE cancel_event) {
    size_t got = 0;
    while (got < n) {
        if (cancel_event != nullptr && WaitForSingleObject(cancel_event, 0u) == WAIT_OBJECT_0) {
            return false;
        }
        ResetEvent(ev);
        OVERLAPPED ov{};
        ov.hEvent = ev;
        DWORD chunk = 0;
        const DWORD want = static_cast<DWORD>(std::min<size_t>(n - got, 65536u));
        BOOL ok = ReadFile(h, buf + got, want, &chunk, &ov);
        if (!ok) {
            if (GetLastError() != ERROR_IO_PENDING) {
                return false;
            }
            if (!WaitOverlappedResult(h, &ov, &chunk, deadline_ms, has_deadline, cancel_event)) {
                return false;
            }
        } else {
            if (!GetOverlappedResult(h, &ov, &chunk, FALSE)) {
                return false;
            }
        }
        if (chunk == 0) {
            return false;
        }
        got += chunk;
    }
    return true;
}

bool WriteExactOverlapped(HANDLE h,
                          const uint8_t *buf,
                          size_t n,
                          HANDLE ev,
                          ULONGLONG deadline_ms,
                          bool has_deadline,
                          HANDLE cancel_event) {
    size_t sent = 0;
    while (sent < n) {
        if (cancel_event != nullptr && WaitForSingleObject(cancel_event, 0u) == WAIT_OBJECT_0) {
            return false;
        }
        ResetEvent(ev);
        OVERLAPPED ov{};
        ov.hEvent = ev;
        DWORD chunk = 0;
        const DWORD want = static_cast<DWORD>(std::min<size_t>(n - sent, 65536u));
        BOOL ok = WriteFile(h, buf + sent, want, &chunk, &ov);
        if (!ok) {
            if (GetLastError() != ERROR_IO_PENDING) {
                return false;
            }
            if (!WaitOverlappedResult(h, &ov, &chunk, deadline_ms, has_deadline, cancel_event)) {
                return false;
            }
        } else {
            if (!GetOverlappedResult(h, &ov, &chunk, FALSE)) {
                return false;
            }
        }
        if (chunk == 0) {
            return false;
        }
        sent += chunk;
    }
    return true;
}

bool ReadTokenUserSid(HANDLE token, std::vector<uint8_t> *out_buf, PSID *out_sid) {
    if (!token || !out_buf || !out_sid) return false;
    DWORD needed = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &needed);
    if (needed == 0) return false;
    out_buf->resize(needed);
    if (!GetTokenInformation(token, TokenUser, out_buf->data(), needed, &needed)) {
        return false;
    }
    *out_sid = reinterpret_cast<TOKEN_USER *>(out_buf->data())->User.Sid;
    return (*out_sid != nullptr) && (IsValidSid(*out_sid) != FALSE);
}

bool IsNonIdempotentOp(IpcOp op) {
    switch (op) {
        case IpcOp::Key:
        case IpcOp::ToggleMode:
        case IpcOp::PickDigit:
        case IpcOp::PageMove:
        case IpcOp::ChooseCandidate:
            return true;
        default:
            return false;
    }
}

} /* namespace */

std::wstring GetCurrentUserSidString() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        return L"";
    }
    DWORD needed = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &needed);
    if (needed == 0) {
        CloseHandle(token);
        return L"";
    }
    std::vector<uint8_t> buf(needed);
    if (!GetTokenInformation(token, TokenUser, buf.data(), needed, &needed)) {
        CloseHandle(token);
        return L"";
    }
    CloseHandle(token);
    auto *tu = reinterpret_cast<TOKEN_USER *>(buf.data());
    LPWSTR sid_str = nullptr;
    if (!ConvertSidToStringSidW(tu->User.Sid, &sid_str) || !sid_str) {
        return L"";
    }
    std::wstring result(sid_str);
    LocalFree(sid_str);
    return result;
}

std::wstring BuildUserPipeName(const std::wstring &suffix) {
    std::wstring sid = GetCurrentUserSidString();
    if (sid.empty()) {
        sid = L"local";
    }
    std::wstring name = L"\\\\.\\pipe\\soh-ime-" + sid;
    if (!suffix.empty()) {
        name += L"-";
        name += suffix;
    }
    return name;
}

bool CreateUserAndAppContainerSecurityDescriptor(PSECURITY_DESCRIPTOR *out_sd) {
    if (!out_sd) return false;
    *out_sd = nullptr;
    const std::wstring sid = GetCurrentUserSidString();
    if (sid.empty()) return false;

    /* Grant full control to SYSTEM & Administrators, read/write to current user SID
     * and ALL APPLICATION PACKAGES (AC) so Windows 11 AppContainer apps (Notepad,
     * Edge, Terminal, UWP) can connect, while denying other local users.
     * Include low mandatory label (S:(ML;;NW;;;LW)) for AppContainer write access. */
    std::wstring sddl =
        L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;" + sid + L")(A;;GRGW;;;AC)"
        L"S:(ML;;NW;;;LW)";

    return ConvertStringSecurityDescriptorToSecurityDescriptorW(
               sddl.c_str(), SDDL_REVISION_1, out_sd, nullptr) != 0;
}

bool VerifyNamedPipeClientSameUser(HANDLE pipe) {
    if (pipe == INVALID_HANDLE_VALUE || pipe == nullptr) {
        return false;
    }
    HANDLE self_token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &self_token)) {
        return false;
    }
    std::vector<uint8_t> self_buf;
    PSID self_sid = nullptr;
    const bool have_self = ReadTokenUserSid(self_token, &self_buf, &self_sid);
    CloseHandle(self_token);
    if (!have_self) {
        return false;
    }

    if (!ImpersonateNamedPipeClient(pipe)) {
        return false;
    }
    HANDLE client_token = nullptr;
    /* OpenAsSelf = TRUE performs the access check under soh-server.exe's token so
     * same-user AppContainer client tokens can always be inspected with TOKEN_QUERY. */
    const BOOL opened = OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &client_token);
    /* Always revert immediately before inspecting the token or returning. */
    const BOOL reverted = RevertToSelf();
    if (!reverted) {
        if (opened && client_token) CloseHandle(client_token);
        return false;
    }
    if (!opened || !client_token) {
        return false;
    }

    std::vector<uint8_t> client_buf;
    PSID client_sid = nullptr;
    const bool have_client = ReadTokenUserSid(client_token, &client_buf, &client_sid);
    CloseHandle(client_token);
    if (!have_client) {
        return false;
    }
    return EqualSid(client_sid, self_sid) != FALSE;
}

bool WriteFramedMessageOverlapped(HANDLE pipe,
                                  const std::vector<uint8_t> &frame,
                                  DWORD timeout_ms,
                                  HANDLE cancel_event) {
    if (pipe == INVALID_HANDLE_VALUE || frame.size() < 4) return false;
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) return false;
    const bool has_deadline = (timeout_ms != INFINITE);
    const ULONGLONG deadline = has_deadline ? (GetTickCount64() + timeout_ms) : 0u;
    const bool ok =
        WriteExactOverlapped(pipe, frame.data(), frame.size(), ev, deadline, has_deadline, cancel_event);
    CloseHandle(ev);
    return ok;
}

bool ReadFramedMessageOverlapped(HANDLE pipe,
                                 std::vector<uint8_t> *out_payload,
                                 DWORD timeout_ms,
                                 HANDLE cancel_event) {
    if (pipe == INVALID_HANDLE_VALUE || !out_payload) return false;
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) return false;
    const bool has_deadline = (timeout_ms != INFINITE);
    const ULONGLONG deadline = has_deadline ? (GetTickCount64() + timeout_ms) : 0u;

    uint8_t hdr[4] = {};
    bool ok = ReadExactOverlapped(pipe, hdr, 4u, ev, deadline, has_deadline, cancel_event);
    if (ok) {
        const uint32_t len = static_cast<uint32_t>(hdr[0]) |
                             (static_cast<uint32_t>(hdr[1]) << 8) |
                             (static_cast<uint32_t>(hdr[2]) << 16) |
                             (static_cast<uint32_t>(hdr[3]) << 24);
        if (len == 0 || len > kIpcMaxPayloadBytes) {
            ok = false;
        } else {
            out_payload->resize(len);
            ok = ReadExactOverlapped(
                pipe, out_payload->data(), len, ev, deadline, has_deadline, cancel_event);
        }
    }
    CloseHandle(ev);
    return ok;
}

PipeClient::PipeClient(std::wstring pipe_name)
    : pipe_name_(pipe_name.empty() ? BuildUserPipeName() : std::move(pipe_name)) {}

PipeClient::~PipeClient() { Close(); }

void PipeClient::WarmUpServer() {
    if (pipe_ != INVALID_HANDLE_VALUE || IsRunningInAppContainer()) {
        return;
    }
    /* Fast non-blocking probe: pass 1 ms (never 0, which means NMPWAIT_USE_DEFAULT_WAIT).
     * When the pipe does not exist, WaitNamedPipeW returns FALSE/ERROR_FILE_NOT_FOUND immediately. */
    if (WaitNamedPipeW(pipe_name_.c_str(), 1u) || GetLastError() != ERROR_FILE_NOT_FOUND) {
        return;
    }
    /* Also check the single-instance server mutex so we do not spawn a duplicate
     * process while soh-server.exe is still initializing its dictionary. */
    const std::wstring sid = GetCurrentUserSidString();
    if (!sid.empty()) {
        const std::wstring mutex_name = L"Local\\SohImeServer-" + sid;
        HANDLE m = OpenMutexW(SYNCHRONIZE, FALSE, mutex_name.c_str());
        if (m != nullptr) {
            CloseHandle(m);
            return;
        }
    }
    TryAutoLaunchServer();
}

void PipeClient::Close() {
    if (pipe_ != INVALID_HANDLE_VALUE) {
        CloseHandle(pipe_);
        pipe_ = INVALID_HANDLE_VALUE;
    }
}

void PipeClient::TryAutoLaunchServer() {
    if (IsRunningInAppContainer()) {
        return;
    }
    const ULONGLONG now = GetTickCount64();
    if (last_launch_attempt_ms_ != 0 && (now - last_launch_attempt_ms_) < 3000u) {
        return;
    }
    last_launch_attempt_ms_ = now;

    /* Locate soh-server.exe alongside soh_tsf.dll (or the current module). */
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&BuildUserPipeName),
            &mod)) {
        return;
    }
    wchar_t path[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(mod, path, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return;

    std::wstring dir(path, len);
    size_t slash = dir.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return;
    std::wstring exe = dir.substr(0, slash + 1) + L"soh-server.exe";
    if (GetFileAttributesW(exe.c_str()) == INVALID_FILE_ATTRIBUTES) {
        return;
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + exe + L"\"";
    if (CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE,
                       DETACHED_PROCESS | CREATE_NO_WINDOW, nullptr,
                       dir.substr(0, slash).c_str(), &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
}

bool PipeClient::EnsureConnected(ULONGLONG deadline_ms, bool allow_launch) {
    if (pipe_ != INVALID_HANDLE_VALUE) {
        return true;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        HANDLE h = CreateFileW(pipe_name_.c_str(),
                               GENERIC_READ | GENERIC_WRITE,
                               0,
                               nullptr,
                               OPEN_EXISTING,
                               FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                               nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD mode = PIPE_READMODE_BYTE;
            SetNamedPipeHandleState(h, &mode, nullptr, nullptr);
            pipe_ = h;
            return true;
        }
        const DWORD err = GetLastError();
        const DWORD rem = RemainingWaitMs(deadline_ms, true);
        if (rem == 0u) {
            return false;
        }
        if (err == ERROR_PIPE_BUSY) {
            if (!WaitNamedPipeW(pipe_name_.c_str(), rem)) {
                return false;
            }
            continue;
        }
        if (err == ERROR_FILE_NOT_FOUND && attempt == 0 && allow_launch) {
            TryAutoLaunchServer();
            WaitNamedPipeW(pipe_name_.c_str(), rem);
            continue;
        }
        return false;
    }
    return false;
}

bool PipeClient::Call(const IpcRequest &req,
                      IpcResponse *resp,
                      DWORD timeout_ms,
                      bool allow_launch) {
    if (!resp) return false;
    std::vector<uint8_t> frame;
    if (!EncodeIpcRequest(req, &frame)) return false;

    const ULONGLONG deadline = GetTickCount64() + timeout_ms;
    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool had_existing = (pipe_ != INVALID_HANDLE_VALUE);
        if (!EnsureConnected(deadline, allow_launch)) {
            return false;
        }
        DWORD rem = RemainingWaitMs(deadline, true);
        bool write_ok = false;
        if (rem > 0u) {
            write_ok = WriteFramedMessageOverlapped(pipe_, frame, rem);
            if (write_ok) {
                rem = RemainingWaitMs(deadline, true);
                std::vector<uint8_t> payload;
                if (rem > 0u &&
                    ReadFramedMessageOverlapped(pipe_, &payload, rem) &&
                    DecodeIpcResponse(payload.data(), payload.size(), resp)) {
                    return true;
                }
            }
        }
        Close();
        /* Do NOT retry mutating/non-idempotent requests (e.g. IpcOp::Key) once the
         * write succeeded, preventing duplicate keystrokes on mid-reply disconnect. */
        if (write_ok && IsNonIdempotentOp(req.op)) {
            break;
        }
        /* Only retry once if we failed on a previously cached pipe and still have time left. */
        if (!had_existing || RemainingWaitMs(deadline, true) == 0u) {
            break;
        }
    }
    return false;
}

} /* namespace soh::win */
