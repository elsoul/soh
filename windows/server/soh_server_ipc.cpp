/*
 * soh_server_ipc.cpp — User-private Named Pipe listener, peer SID verification,
 *                      and session RPC request dispatch for `soh-server.exe`.
 */
#include <windows.h>

#include "soh_server_internal.h"

#include <utility>

namespace soh::win {

namespace {

void AssignSohStr(std::string *dst, const SohStr &s) {
    if (s.ptr && s.len_bytes > 0) {
        dst->assign(reinterpret_cast<const char *>(s.ptr), s.len_bytes);
    }
}

} /* namespace */

void SohServer::FillIpcResponse(SessionEntry &e, const SohResponse &sr, int32_t status, IpcResponse *out) {
    out->status = status;
    out->handled = sr.handled;
    out->state = sr.state;
    out->input_mode = sr.input_mode;
    out->flags = sr.flags;
    out->generation = sr.generation;
    out->preedit_len_utf16 = sr.preedit_len_utf16;
    out->caret_utf16 = sr.caret_utf16;
    out->focus_start_utf16 = sr.focus_start_utf16;
    out->focus_len_utf16 = sr.focus_len_utf16;
    out->candidate_list_id = sr.candidate_list_id;
    out->candidate_count = sr.candidate_count;
    out->selected_index = sr.selected_index;
    out->segment_count = sr.segment_count;
    out->focused_segment = sr.focused_segment;
    out->server_abi = soh_abi_version();
    out->lm_loaded = lm_.load(std::memory_order_acquire) != nullptr ? 1u : 0u;
    AssignSohStr(&out->commit_utf8, sr.commit);
    AssignSohStr(&out->preedit_utf8, sr.preedit);

    if (e.session && sr.state == SOH_STATE_CONVERTING && sr.segment_count > 0) {
        out->segments.reserve(sr.segment_count);
        for (uint32_t i = 0; i < sr.segment_count; ++i) {
            SohSegment seg{};
            if (soh_session_segment(e.session, i, &seg) == SOH_STATUS_OK) {
                IpcSegment iseg{};
                AssignSohStr(&iseg.text_utf8, seg.text);
                iseg.start_utf16 = seg.start_utf16;
                iseg.len_utf16 = seg.len_utf16;
                out->segments.push_back(std::move(iseg));
            }
        }
    }
    if (e.session && sr.state == SOH_STATE_CONVERTING && sr.candidate_count > 0) {
        const CandidatePageWindow pw = ComputePageWindow(sr.candidate_count, sr.selected_index);
        out->page_start = pw.start;
        out->page_candidates.reserve(pw.end - pw.start);
        for (uint32_t i = pw.start; i < pw.end; ++i) {
            SohCandidate c{};
            if (soh_session_candidate(e.session, i, &c) == SOH_STATUS_OK) {
                IpcCandidate ic{c.id, {}, c.source};
                AssignSohStr(&ic.text_utf8, c.text);
                out->page_candidates.push_back(std::move(ic));
            }
        }
    }
}

IpcResponse SohServer::Dispatch(const IpcRequest &req) {
    IpcResponse resp{};
    resp.server_abi = soh_abi_version();
    resp.lm_loaded = lm_.load(std::memory_order_acquire) != nullptr ? 1u : 0u;
    resp.dict_label = dict_label_;

    if (req.op == IpcOp::Hello || req.op == IpcOp::Shutdown || req.op == IpcOp::CloseSession) {
        if (req.op == IpcOp::CloseSession) CloseSession(req.session_id);
        resp.status = SOH_STATUS_OK;
        resp.handled = 1u;
        return resp;
    }

    auto entry = GetOrCreateSession(req.session_id);
    if (!entry) {
        resp.status = SOH_STATUS_INVALID_ARGUMENT;
        return resp;
    }

    std::lock_guard<std::mutex> lock(entry->mu);
    if (!EnsureSessionInitializedLocked(*entry)) {
        resp.status = SOH_STATUS_INVALID_ARGUMENT;
        return resp;
    }
    if (req.notify_hwnd != 0u) entry->notify_hwnd = req.notify_hwnd;
    if (req.has_caret_rect) {
        entry->last_caret = req.caret_rect;
        entry->has_caret = true;
    }

    const bool target_secure =
        (req.op == IpcOp::SetSecure) ? (req.u32_arg != 0u)
                                     : (req.has_secure ? req.secure : (entry->secure || req.secure));
    SyncSessionSecurityAndAttachments(*entry, target_secure);

    SohResponse sr{};
    int32_t rc = SOH_STATUS_OK;

    switch (req.op) {
        case IpcOp::SetSecure:
        case IpcOp::UpdateCaret:
            rc = soh_session_snapshot(entry->session, &sr);
            break;
        case IpcOp::FocusChanged: {
            entry->has_caret = false;
            SohResponse snap{};
            rc = soh_session_snapshot(entry->session, &snap);
            if (rc == SOH_STATUS_OK && snap.state != SOH_STATE_IDLE) {
                SohResponse commit_sr{};
                rc = soh_session_commit(entry->session, &commit_sr);
            }
            if (rc == SOH_STATUS_OK) {
                soh_session_clear_context(entry->session);
                /* Idle cancel unconditionally clears recent_committed while
                 * preserving input_mode across field focus switches. */
                rc = soh_session_cancel(entry->session, &sr);
            }
            break;
        }
        case IpcOp::Key: {
            if (!entry->secure && req.has_context) {
                soh_session_set_context(
                    entry->session,
                    req.scope_id,
                    reinterpret_cast<const uint8_t *>(req.context_utf8.data()),
                    req.context_utf8.size());
            }
            rc = soh_session_handle_key(entry->session, &req.key_event, &sr);
            break;
        }
        case IpcOp::Commit:
            rc = soh_session_commit(entry->session, &sr);
            break;
        case IpcOp::Cancel:
            rc = soh_session_cancel(entry->session, &sr);
            break;
        case IpcOp::SetMode:
            rc = soh_session_set_input_mode(entry->session, req.u32_arg, &sr);
            break;
        case IpcOp::ToggleMode: {
            SohResponse snap{};
            soh_session_snapshot(entry->session, &snap);
            uint32_t next_mode = (snap.input_mode == SOH_INPUT_MODE_HIRAGANA)
                                     ? SOH_INPUT_MODE_DIRECT
                                     : SOH_INPUT_MODE_HIRAGANA;
            rc = soh_session_set_input_mode(entry->session, next_mode, &sr);
            break;
        }
        case IpcOp::SelectCandidate:
        case IpcOp::ChooseCandidate: {
            SohResponse snap{};
            rc = soh_session_snapshot(entry->session, &snap);
            if (rc != SOH_STATUS_OK) break;
            /* Strictly enforce candidate_list_id equality so stale mouse clicks
             * racing with Space/Arrow/Escape can never act on a newer list. */
            if (req.list_id == 0u || snap.state != SOH_STATE_CONVERTING ||
                snap.candidate_list_id != req.list_id) {
                sr = snap;
                sr.handled = 0u;
                break;
            }
            uint64_t cand_id = req.candidate_id;
            if (cand_id == 0u) {
                SohCandidate c{};
                if (req.u32_arg >= snap.candidate_count ||
                    soh_session_candidate(entry->session, req.u32_arg, &c) != SOH_STATUS_OK) {
                    sr = snap;
                    sr.handled = 0u;
                    break;
                }
                cand_id = c.id;
            }
            rc = (req.op == IpcOp::ChooseCandidate)
                     ? soh_session_choose_candidate(entry->session, req.list_id, cand_id, &sr)
                     : soh_session_select_candidate(entry->session, req.list_id, cand_id, &sr);
            break;
        }
        case IpcOp::PickDigit: {
            SohResponse snap{};
            rc = soh_session_snapshot(entry->session, &snap);
            bool chosen = false;
            if (rc == SOH_STATUS_OK && snap.state == SOH_STATE_CONVERTING &&
                req.u32_arg >= 1u && req.u32_arg <= kCandidatePageSize) {
                const CandidatePageWindow pw =
                    ComputePageWindow(snap.candidate_count, snap.selected_index);
                const uint32_t abs_idx = pw.start + (req.u32_arg - 1u);
                SohCandidate c{};
                if (abs_idx < pw.end &&
                    soh_session_candidate(entry->session, abs_idx, &c) == SOH_STATUS_OK) {
                    rc = soh_session_choose_candidate(
                        entry->session, snap.candidate_list_id, c.id, &sr);
                    chosen = (rc != SOH_STATUS_STALE);
                }
            }
            if (!chosen && (rc == SOH_STATUS_OK || rc == SOH_STATUS_STALE)) {
                SohKeyEvent fallback_ev = req.key_event;
                if ((fallback_ev.kind != SOH_KEY_CHAR || fallback_ev.codepoint == 0u) &&
                    req.u32_arg >= 1u && req.u32_arg <= 9u) {
                    fallback_ev = {SOH_KEY_CHAR, static_cast<uint32_t>('0') + req.u32_arg, 0u};
                }
                if (fallback_ev.kind == SOH_KEY_CHAR && fallback_ev.codepoint != 0u) {
                    rc = soh_session_handle_key(entry->session, &fallback_ev, &sr);
                } else {
                    sr = snap;
                }
            }
            break;
        }
        case IpcOp::PageMove: {
            SohResponse snap{};
            rc = soh_session_snapshot(entry->session, &snap);
            if (rc == SOH_STATUS_OK && snap.state == SOH_STATE_CONVERTING &&
                snap.candidate_count > 0) {
                const int32_t delta = static_cast<int32_t>(req.u32_arg);
                const CandidatePageWindow pw =
                    ComputePageWindow(snap.candidate_count, snap.selected_index);
                uint32_t target_page = pw.page_index;
                if (delta > 0) {
                    target_page = (pw.page_index + 1u) % pw.page_count;
                } else if (delta < 0) {
                    target_page = (pw.page_index == 0u) ? (pw.page_count - 1u) : (pw.page_index - 1u);
                }
                SohCandidate c{};
                if (soh_session_candidate(entry->session, target_page * kCandidatePageSize, &c) ==
                    SOH_STATUS_OK) {
                    rc = soh_session_select_candidate(
                        entry->session, snap.candidate_list_id, c.id, &sr);
                }
            }
            break;
        }
        default:
            rc = SOH_STATUS_INVALID_ARGUMENT;
            break;
    }

    if (rc == SOH_STATUS_PANIC || rc == SOH_STATUS_POISONED) {
        RecoverSessionLocked(*entry, &sr);
    }
    FillIpcResponse(*entry, sr, rc, &resp);
    PostPopupFromReply(req.session_id, *entry, resp);
    if (!entry->secure && !resp.commit_utf8.empty()) {
        learner_.NotifyMaybeMutated();
    }
    return resp;
}

void SohServer::HandleClientPipe(HANDLE pipe, std::shared_ptr<std::atomic<bool>> done) {
    struct DoneGuard {
        std::shared_ptr<std::atomic<bool>> flag;
        ~DoneGuard() {
            if (flag) flag->store(true, std::memory_order_release);
        }
    } guard{std::move(done)};

    std::vector<uint8_t> payload;
    std::vector<uint8_t> frame;
    uint64_t last_sid = 0u;
    bool peer_verified = false;
    while (!stopping_.load(std::memory_order_acquire)) {
        if (!ReadFramedMessageOverlapped(pipe, &payload, INFINITE, stop_event_)) break;
        if (!peer_verified) {
            /* Verify connecting client's TokenUser SID matches current user SID
             * right after the first read (required by ImpersonateNamedPipeClient)
             * and before decoding or dispatching any request. */
            if (!VerifyNamedPipeClientSameUser(pipe)) break;
            peer_verified = true;
        }
        IpcRequest req{};
        if (!DecodeIpcRequest(payload.data(), payload.size(), &req)) break;
        if (req.session_id != 0u) last_sid = req.session_id;
        IpcResponse resp = Dispatch(req);
        const bool is_shutdown = (req.op == IpcOp::Shutdown);
        if (!EncodeIpcResponse(resp, &frame) ||
            !WriteFramedMessageOverlapped(
                pipe, frame, is_shutdown ? 500u : 5000u, is_shutdown ? nullptr : stop_event_)) {
            if (is_shutdown) PostServerShutdown();
            break;
        }
        if (is_shutdown) {
            FlushFileBuffers(pipe);
            PostServerShutdown();
            break;
        }
    }
    DisconnectNamedPipe(pipe);
    CloseHandle(pipe);
    if (last_sid != 0u && !stopping_.load(std::memory_order_acquire)) {
        CloseSession(last_sid);
    }
}

void SohServer::AcceptLoop() {
    PSECURITY_DESCRIPTOR sd = nullptr;
    SECURITY_ATTRIBUTES sa{};
    SECURITY_ATTRIBUTES *sa_ptr = nullptr;
    if (CreateUserAndAppContainerSecurityDescriptor(&sd) && sd) {
        sa.nLength = sizeof(sa);
        sa.lpSecurityDescriptor = sd;
        sa.bInheritHandle = FALSE;
        sa_ptr = &sa;
    }

    HANDLE conn_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    while (conn_event && !stopping_.load(std::memory_order_acquire)) {
        ReapFinishedClients();
        HANDLE pipe = CreateNamedPipeW(
            pipe_name_.c_str(), PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_UNLIMITED_INSTANCES, 65536u, 65536u, 0u, sa_ptr);
        if (pipe == INVALID_HANDLE_VALUE) {
            WaitForSingleObject(stop_event_, 50u);
            continue;
        }

        ResetEvent(conn_event);
        OVERLAPPED ov{};
        ov.hEvent = conn_event;
        BOOL connected = ConnectNamedPipe(pipe, &ov);
        if (!connected) {
            const DWORD err = GetLastError();
            if (err == ERROR_PIPE_CONNECTED) {
                connected = TRUE;
            } else if (err == ERROR_IO_PENDING) {
                HANDLE handles[2] = {conn_event, stop_event_};
                const DWORD wr = WaitForMultipleObjects(2u, handles, FALSE, INFINITE);
                DWORD dummy = 0;
                if (wr == WAIT_OBJECT_0) {
                    connected = GetOverlappedResult(pipe, &ov, &dummy, FALSE);
                } else {
                    CancelIoEx(pipe, &ov);
                    GetOverlappedResult(pipe, &ov, &dummy, TRUE);
                    connected = FALSE;
                }
            }
        }

        if (!connected || stopping_.load(std::memory_order_acquire)) {
            CloseHandle(pipe);
            continue;
        }
        auto done = std::make_shared<std::atomic<bool>>(false);
        std::lock_guard<std::mutex> lock(clients_mu_);
        if (stopping_.load(std::memory_order_acquire)) {
            CloseHandle(pipe);
            break;
        }
        client_workers_.push_back(
            ClientWorker{std::thread(&SohServer::HandleClientPipe, this, pipe, done), done});
    }

    if (conn_event) CloseHandle(conn_event);
    if (sd) LocalFree(sd);
}

} /* namespace soh::win */
