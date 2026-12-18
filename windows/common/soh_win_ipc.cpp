/*
 * soh_win_ipc.cpp — Overlapped Named Pipe framed message I/O and PipeClient.
 */
#include <windows.h>

#include "soh_win_ipc.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace soh::win {

namespace {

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

void PipeClient::Close() {
    if (pipe_ != INVALID_HANDLE_VALUE) {
        CloseHandle(pipe_);
        pipe_ = INVALID_HANDLE_VALUE;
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
