/*
 * soh_server.cpp — Single-instance per-user Soh IME engine & UI server for Windows.
 *
 * Links `soh_ffi.lib` via `include/soh_core.h` (ABI v6).
 * - Loads `system.sohdict` once; opens `system.sohlm` (Soh-LM v5 default) asynchronously.
 * - Serves thin in-process `soh_tsf.dll` clients over user-private Named Pipe
 *   `\\.\pipe\soh-ime-<SID>` (with AppContainer-accessible SDDL DACL).
 * - Renders HiDPI native candidate popup (`CandidateWindow`) and System Tray menu.
 * - Never logs raw user text, reading, candidates, or context.
 */
#include <windows.h>
#include <objbase.h>
#include <shellapi.h>

#include <atomic>
#include <cstdint>
#include <cstring>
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
#define SOH_VERSION_STR L"0.7.0"
#endif

namespace {

using namespace soh::win;

constexpr UINT kWmTrayIcon = WM_APP + 0x10;
constexpr UINT kWmUpdatePopup = WM_APP + 0x11;
constexpr UINT kWmServerShutdown = WM_APP + 0x12;

constexpr UINT kTrayId = 1u;
constexpr UINT kCmdToggleLearning = 1001u;
constexpr UINT kCmdForgetLast = 1002u;
constexpr UINT kCmdClearLearning = 1003u;
constexpr UINT kCmdExit = 1004u;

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

    ~SessionEntry() {
        if (session) {
            soh_session_free(session);
            session = nullptr;
        }
    }
};

class SohServer {
public:
    explicit SohServer(ServerConfig cfg) : cfg_(std::move(cfg)) {}
    ~SohServer() { Shutdown(); }

    bool Init(HINSTANCE instance) {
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

    int RunMessageLoop() {
        MSG msg{};
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        Shutdown();
        return 0;
    }

    void Shutdown() {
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

private:
    bool CreateControlWindow() {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &SohServer::CtrlWndProc;
        wc.hInstance = instance_;
        wc.lpszClassName = L"SohServerControlWindow";
        RegisterClassExW(&wc);

        ctrl_hwnd_ = CreateWindowExW(
            0, wc.lpszClassName, L"SohServer", 0,
            0, 0, 0, 0, nullptr, nullptr, instance_, this);
        return ctrl_hwnd_ != nullptr;
    }

    void InstallTrayIcon() {
        if (!ctrl_hwnd_) return;
        NOTIFYICONDATAW nid{};
        nid.cbSize = sizeof(nid);
        nid.hWnd = ctrl_hwnd_;
        nid.uID = kTrayId;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = kWmTrayIcon;
        nid.hIcon = LoadIconW(instance_, MAKEINTRESOURCEW(1));
        if (!nid.hIcon) {
            nid.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        }
        lstrcpynW(nid.szTip, L"Soh — 日本語入力 (v" SOH_VERSION_STR L")", ARRAYSIZE(nid.szTip));
        tray_installed_ = Shell_NotifyIconW(NIM_ADD, &nid) != FALSE;
    }

    void RemoveTrayIcon() {
        if (!tray_installed_ || !ctrl_hwnd_) return;
        NOTIFYICONDATAW nid{};
        nid.cbSize = sizeof(nid);
        nid.hWnd = ctrl_hwnd_;
        nid.uID = kTrayId;
        Shell_NotifyIconW(NIM_DELETE, &nid);
        tray_installed_ = false;
    }

    void ShowTrayMenu() {
        HMENU menu = CreatePopupMenu();
        if (!menu) return;
        AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, L"Soh v" SOH_VERSION_STR L" (ELSOUL LABO B.V.)");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        UINT learn_flags = MF_STRING | (learner_.enabled() ? MF_CHECKED : MF_UNCHECKED);
        AppendMenuW(menu, learn_flags, kCmdToggleLearning, L"個人学習を有効にする");
        AppendMenuW(menu, MF_STRING, kCmdForgetLast, L"直前の学習を取り消す");
        AppendMenuW(menu, MF_STRING, kCmdClearLearning, L"個人学習履歴を消去");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, kCmdExit, L"Soh エンジンを終了");

        POINT pt{};
        GetCursorPos(&pt);
        SetForegroundWindow(ctrl_hwnd_);
        TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_BOTTOMALIGN, pt.x, pt.y, 0, ctrl_hwnd_, nullptr);
        PostMessageW(ctrl_hwnd_, WM_NULL, 0, 0);
        DestroyMenu(menu);
    }

    static LRESULT CALLBACK CtrlWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        SohServer *self = nullptr;
        if (msg == WM_NCCREATE) {
            auto *cs = reinterpret_cast<CREATESTRUCTW *>(lParam);
            self = static_cast<SohServer *>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->ctrl_hwnd_ = hwnd;
        } else {
            self = reinterpret_cast<SohServer *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        if (self) return self->HandleCtrlMessage(msg, wParam, lParam);
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }

    LRESULT HandleCtrlMessage(UINT msg, WPARAM wParam, LPARAM lParam) {
        switch (msg) {
            case kWmTrayIcon:
                if (LOWORD(lParam) == WM_RBUTTONUP || LOWORD(lParam) == WM_CONTEXTMENU) {
                    ShowTrayMenu();
                }
                return 0;
            case WM_COMMAND:
                switch (LOWORD(wParam)) {
                    case kCmdToggleLearning:
                        learner_.set_enabled(!learner_.enabled());
                        return 0;
                    case kCmdForgetLast:
                        learner_.ForgetLast();
                        return 0;
                    case kCmdClearLearning:
                        ResetAllLearning();
                        return 0;
                    case kCmdExit:
                        PostQuitMessage(0);
                        return 0;
                    default:
                        break;
                }
                return 0;
            case kWmUpdatePopup: {
                std::unique_ptr<CandidatePopupModel> model(
                    reinterpret_cast<CandidatePopupModel *>(lParam));
                if (!cfg_.headless && model) {
                    popup_.Update(*model);
                }
                return 0;
            }
            case WM_CLOSE:
            case kWmServerShutdown:
                PostQuitMessage(0);
                return 0;
            case WM_QUERYENDSESSION:
                return TRUE;
            case WM_ENDSESSION:
                if (wParam) {
                    Shutdown();
                }
                return 0;
            default:
                return DefWindowProcW(ctrl_hwnd_, msg, wParam, lParam);
        }
    }

    std::shared_ptr<SessionEntry> GetOrCreateSession(uint64_t sid) {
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

    void ResetAllLearning() {
        learner_.ClearAll();
        std::vector<std::shared_ptr<SessionEntry>> snapshot;
        {
            std::lock_guard<std::mutex> lock(sessions_mu_);
            snapshot.reserve(sessions_.size());
            for (const auto &kv : sessions_) {
                snapshot.push_back(kv.second);
            }
        }
        for (const auto &entry : snapshot) {
            if (!entry) continue;
            std::lock_guard<std::mutex> elock(entry->mu);
            if (entry->session) {
                soh_session_clear_adaptation(entry->session);
            }
        }
    }

    void CloseSession(uint64_t sid) {
        {
            std::lock_guard<std::mutex> lock(sessions_mu_);
            sessions_.erase(sid);
        }
        PostHidePopup(sid);
    }

    void RecoverSessionLocked(SessionEntry &e, SohResponse *sr) {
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

    void SyncSessionSecurityAndAttachments(SessionEntry &e, bool secure) {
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

    void FillIpcResponse(SessionEntry &e, const SohResponse &sr, int32_t status, IpcResponse *out) {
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

        if (sr.commit.ptr && sr.commit.len_bytes > 0) {
            out->commit_utf8.assign(reinterpret_cast<const char *>(sr.commit.ptr),
                                    sr.commit.len_bytes);
        }
        if (sr.preedit.ptr && sr.preedit.len_bytes > 0) {
            out->preedit_utf8.assign(reinterpret_cast<const char *>(sr.preedit.ptr),
                                     sr.preedit.len_bytes);
        }
        if (e.session && sr.state == SOH_STATE_CONVERTING && sr.segment_count > 0) {
            out->segments.reserve(sr.segment_count);
            for (uint32_t i = 0; i < sr.segment_count; ++i) {
                SohSegment seg{};
                if (soh_session_segment(e.session, i, &seg) == SOH_STATUS_OK) {
                    IpcSegment iseg{};
                    if (seg.text.ptr && seg.text.len_bytes > 0) {
                        iseg.text_utf8.assign(reinterpret_cast<const char *>(seg.text.ptr),
                                              seg.text.len_bytes);
                    }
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
                    IpcCandidate ic{};
                    ic.id = c.id;
                    if (c.text.ptr && c.text.len_bytes > 0) {
                        ic.text_utf8.assign(reinterpret_cast<const char *>(c.text.ptr),
                                            c.text.len_bytes);
                    }
                    ic.source = c.source;
                    out->page_candidates.push_back(std::move(ic));
                }
            }
        }
    }

    void PostPopupFromReply(uint64_t sid, const SessionEntry &e, const IpcResponse &resp) {
        if (cfg_.headless || !ctrl_hwnd_) return;
        auto *model = new CandidatePopupModel();
        const bool show = (resp.state == SOH_STATE_CONVERTING) &&
                          ((resp.flags & SOH_RESPONSE_SHOW_CANDIDATES) != 0u) &&
                          !resp.page_candidates.empty() && e.has_caret;
        model->visible = show;
        model->owner_session_id = sid;
        if (show) {
            model->notify_hwnd = e.notify_hwnd;
            model->candidate_list_id = resp.candidate_list_id;
            model->total_count = resp.candidate_count;
            model->page_start = resp.page_start;
            model->selected_index = resp.selected_index;
            model->caret_rect = e.last_caret;
            model->rows.reserve(resp.page_candidates.size());
            for (const auto &c : resp.page_candidates) {
                std::u16string u16 = Utf8ToUtf16(c.text_utf8);
                model->rows.emplace_back(reinterpret_cast<const wchar_t *>(u16.c_str()), u16.size());
            }
        }
        if (!PostMessageW(ctrl_hwnd_, kWmUpdatePopup, 0, reinterpret_cast<LPARAM>(model))) {
            delete model;
        }
    }

    void PostHidePopup(uint64_t sid) {
        if (cfg_.headless || !ctrl_hwnd_) return;
        auto *model = new CandidatePopupModel();
        model->visible = false;
        model->owner_session_id = sid;
        if (!PostMessageW(ctrl_hwnd_, kWmUpdatePopup, 0, reinterpret_cast<LPARAM>(model))) {
            delete model;
        }
    }

    IpcResponse Dispatch(const IpcRequest &req) {
        IpcResponse resp{};
        resp.server_abi = soh_abi_version();
        resp.lm_loaded = lm_.load(std::memory_order_acquire) != nullptr ? 1u : 0u;
        resp.dict_label = dict_label_;

        if (req.op == IpcOp::Hello) {
            resp.status = SOH_STATUS_OK;
            resp.handled = 1u;
            return resp;
        }
        if (req.op == IpcOp::Shutdown) {
            resp.status = SOH_STATUS_OK;
            resp.handled = 1u;
            return resp;
        }
        if (req.op == IpcOp::CloseSession) {
            CloseSession(req.session_id);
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
        if (!entry->session) {
            SohSession *fresh = nullptr;
            if (soh_session_new(engine_, &fresh) != SOH_STATUS_OK || !fresh) {
                resp.status = SOH_STATUS_INVALID_ARGUMENT;
                return resp;
            }
            entry->session = fresh;
            entry->applied_features = UINT32_MAX;
            entry->attached_lm = nullptr;
            entry->attached_learner = false;
        }
        if (req.notify_hwnd != 0u) entry->notify_hwnd = req.notify_hwnd;
        if (req.has_caret_rect) {
            entry->last_caret = req.caret_rect;
            entry->has_caret = true;
        }

        bool target_secure = entry->secure;
        if (req.op == IpcOp::SetSecure) {
            target_secure = (req.u32_arg != 0u);
        } else if (req.has_secure) {
            target_secure = req.secure;
        } else if (req.secure) {
            target_secure = true;
        }
        SyncSessionSecurityAndAttachments(*entry, target_secure);

        SohResponse sr{};
        int32_t rc = SOH_STATUS_OK;

        switch (req.op) {
            case IpcOp::SetSecure: {
                rc = soh_session_snapshot(entry->session, &sr);
                break;
            }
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
            case IpcOp::UpdateCaret: {
                rc = soh_session_snapshot(entry->session, &sr);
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
                if (rc != SOH_STATUS_OK) {
                    break;
                }
                /* Strictly enforce candidate_list_id equality so stale mouse clicks
                 * racing with Space/Arrow/Escape can never act on a newer list. */
                if (req.list_id == 0u ||
                    snap.state != SOH_STATE_CONVERTING ||
                    snap.candidate_list_id != req.list_id) {
                    sr = snap;
                    sr.handled = 0u;
                    break;
                }
                uint64_t cand_id = req.candidate_id;
                if (cand_id == 0u) {
                    if (req.u32_arg >= snap.candidate_count) {
                        sr = snap;
                        sr.handled = 0u;
                        break;
                    }
                    SohCandidate c{};
                    if (soh_session_candidate(entry->session, req.u32_arg, &c) != SOH_STATUS_OK) {
                        sr = snap;
                        sr.handled = 0u;
                        break;
                    }
                    cand_id = c.id;
                }
                if (req.op == IpcOp::ChooseCandidate) {
                    rc = soh_session_choose_candidate(entry->session, req.list_id, cand_id, &sr);
                } else {
                    rc = soh_session_select_candidate(entry->session, req.list_id, cand_id, &sr);
                }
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
                    if (abs_idx < pw.end) {
                        SohCandidate c{};
                        if (soh_session_candidate(entry->session, abs_idx, &c) == SOH_STATUS_OK) {
                            rc = soh_session_choose_candidate(
                                entry->session, snap.candidate_list_id, c.id, &sr);
                            if (rc != SOH_STATUS_STALE) {
                                chosen = true;
                            }
                        }
                    }
                }
                if (!chosen && (rc == SOH_STATUS_OK || rc == SOH_STATUS_STALE)) {
                    SohKeyEvent fallback_ev = req.key_event;
                    if (fallback_ev.kind != SOH_KEY_CHAR || fallback_ev.codepoint == 0u) {
                        if (req.u32_arg >= 1u && req.u32_arg <= 9u) {
                            fallback_ev = {
                                SOH_KEY_CHAR,
                                static_cast<uint32_t>('0') + req.u32_arg,
                                0u,
                            };
                        }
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
                    const uint32_t target_idx = target_page * kCandidatePageSize;
                    SohCandidate c{};
                    if (soh_session_candidate(entry->session, target_idx, &c) == SOH_STATUS_OK) {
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

    struct ClientWorker {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> done;
    };

    void ReapFinishedClients() {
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

    void HandleClientPipe(HANDLE pipe, std::shared_ptr<std::atomic<bool>> done) {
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
                if (!VerifyNamedPipeClientSameUser(pipe)) {
                    break;
                }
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
                if (is_shutdown && ctrl_hwnd_) {
                    PostMessageW(ctrl_hwnd_, kWmServerShutdown, 0, 0);
                }
                break;
            }
            if (is_shutdown) {
                FlushFileBuffers(pipe);
                if (ctrl_hwnd_) {
                    PostMessageW(ctrl_hwnd_, kWmServerShutdown, 0, 0);
                }
                break;
            }
        }
        DisconnectNamedPipe(pipe);
        CloseHandle(pipe);
        if (last_sid != 0u && !stopping_.load(std::memory_order_acquire)) {
            CloseSession(last_sid);
        }
    }

    void AcceptLoop() {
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
                pipe_name_.c_str(),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                65536u,
                65536u,
                0u,
                sa_ptr);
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
                    if (wr == WAIT_OBJECT_0) {
                        DWORD dummy = 0;
                        connected = GetOverlappedResult(pipe, &ov, &dummy, FALSE);
                    } else {
                        CancelIoEx(pipe, &ov);
                        DWORD dummy = 0;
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

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    ServerConfig cfg = ParseArgs();
    SohServer server(std::move(cfg));
    int rc = 0;
    if (server.Init(instance)) {
        rc = server.RunMessageLoop();
    }
    CoUninitialize();
    return rc;
}
