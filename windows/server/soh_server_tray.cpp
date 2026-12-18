/*
 * soh_server_tray.cpp — Win32 hidden control window, System Tray icon & context menu,
 *                       learning reset commands, and UI-thread popup marshaling.
 */
#include <windows.h>
#include <shellapi.h>

#include "soh_server_internal.h"

namespace soh::win {

bool SohServer::CreateControlWindow() {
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

void SohServer::InstallTrayIcon() {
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

void SohServer::RemoveTrayIcon() {
    if (!tray_installed_ || !ctrl_hwnd_) return;
    NOTIFYICONDATAW nid{};
    nid.cbSize = sizeof(nid);
    nid.hWnd = ctrl_hwnd_;
    nid.uID = kTrayId;
    Shell_NotifyIconW(NIM_DELETE, &nid);
    tray_installed_ = false;
}

void SohServer::ShowTrayMenu() {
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

LRESULT CALLBACK SohServer::CtrlWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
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

LRESULT SohServer::HandleCtrlMessage(UINT msg, WPARAM wParam, LPARAM lParam) {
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

void SohServer::ResetAllLearning() {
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

void SohServer::PostPopupFromReply(uint64_t sid, const SessionEntry &e, const IpcResponse &resp) {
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

void SohServer::PostHidePopup(uint64_t sid) {
    if (cfg_.headless || !ctrl_hwnd_) return;
    auto *model = new CandidatePopupModel();
    model->visible = false;
    model->owner_session_id = sid;
    if (!PostMessageW(ctrl_hwnd_, kWmUpdatePopup, 0, reinterpret_cast<LPARAM>(model))) {
        delete model;
    }
}

void SohServer::PostServerShutdown() {
    if (ctrl_hwnd_) {
        PostMessageW(ctrl_hwnd_, kWmServerShutdown, 0, 0);
    }
}

} /* namespace soh::win */
