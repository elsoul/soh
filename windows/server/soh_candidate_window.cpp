/*
 * soh_candidate_window.cpp — Crisp HiDPI Windows 10/11 candidate popup renderer.
 */
#include "soh_candidate_window.h"

#include <dwmapi.h>
#include <windowsx.h>

#include <algorithm>

#include "../common/soh_win_ipc.h"

#ifndef DWMWA_WINDOW_CORNER_PREFERENCE
#define DWMWA_WINDOW_CORNER_PREFERENCE 33
#endif
#ifndef DWMWCP_ROUND
#define DWMWCP_ROUND 2
#endif

namespace soh::win {

namespace {

constexpr wchar_t kCandidateWndClass[] = L"SohCandidatePopupWindow";

int MeasureTextWidth(HDC hdc, const std::wstring &s) {
    SIZE sz{};
    if (!s.empty() && GetTextExtentPoint32W(hdc, s.c_str(), static_cast<int>(s.size()), &sz)) {
        return sz.cx;
    }
    return 0;
}

} /* namespace */

CandidateWindow::~CandidateWindow() { Destroy(); }

int CandidateWindow::Scale(int px) const {
    return MulDiv(px, static_cast<int>(dpi_), 96);
}

bool CandidateWindow::IsDarkTheme() const {
    DWORD val = 1;
    DWORD sz = sizeof(val);
    if (RegGetValueW(HKEY_CURRENT_USER,
                     L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                     L"AppsUseLightTheme",
                     RRF_RT_REG_DWORD,
                     nullptr,
                     &val,
                     &sz) == ERROR_SUCCESS) {
        return val == 0;
    }
    return false;
}

bool CandidateWindow::Create(HINSTANCE instance) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW | CS_DROPSHADOW;
    wc.lpfnWndProc = &CandidateWindow::WndProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kCandidateWndClass;
    RegisterClassExW(&wc);

    hwnd_ = CreateWindowExW(
        WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
        kCandidateWndClass,
        L"",
        WS_POPUP,
        0, 0, 220, 120,
        nullptr,
        nullptr,
        instance,
        this);
    if (!hwnd_) return false;

    /* Enable Windows 11 native rounded corners when supported (ignored safely on Win10). */
    const DWORD pref = DWMWCP_ROUND;
    DwmSetWindowAttribute(hwnd_, DWMWA_WINDOW_CORNER_PREFERENCE, &pref, sizeof(pref));
    return true;
}

void CandidateWindow::Destroy() {
    Hide(0u);
    if (hwnd_) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
}

void CandidateWindow::Hide(uint64_t owner_session_id) {
    if (owner_session_id != 0u && owner_session_id != model_.owner_session_id) {
        return;
    }
    model_.visible = false;
    model_.owner_session_id = 0u;
    model_.notify_hwnd = 0u;
    model_.candidate_list_id = 0u;
    model_.total_count = 0u;
    model_.page_start = 0u;
    model_.selected_index = 0u;
    model_.rows.clear();
    model_.rows.shrink_to_fit();
    hover_row_ = -1;
    if (hwnd_ && IsWindowVisible(hwnd_)) {
        ShowWindow(hwnd_, SW_HIDE);
    }
}

void CandidateWindow::Update(const CandidatePopupModel &model) {
    if (!model.visible || model.rows.empty()) {
        Hide(model.owner_session_id);
        return;
    }
    model_ = model;
    hover_row_ = -1;
    if (!hwnd_) return;
    PositionAndResize();
    ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
    InvalidateRect(hwnd_, nullptr, TRUE);
    UpdateWindow(hwnd_);
}

void CandidateWindow::PositionAndResize() {
    POINT anchor{model_.caret_rect.left, model_.caret_rect.bottom};
    HMONITOR mon = MonitorFromPoint(anchor, MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(mon, &mi);

    /* Query monitor DPI via GetDpiForWindow when available. */
    using GetDpiForWindowFn = UINT(WINAPI *)(HWND);
    auto fn = reinterpret_cast<GetDpiForWindowFn>(
        GetProcAddress(GetModuleHandleW(L"user32.dll"), "GetDpiForWindow"));
    if (fn && hwnd_) {
        UINT d = fn(hwnd_);
        if (d >= 96u) dpi_ = d;
    }

    row_height_ = Scale(30);
    header_pad_ = Scale(6);
    footer_height_ = Scale(22);

    int max_text_w = Scale(140);
    HDC hdc = GetDC(hwnd_);
    if (hdc) {
        HFONT font = CreateFontW(
            -Scale(14), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
        HGDIOBJ old = SelectObject(hdc, font);
        for (const auto &row : model_.rows) {
            max_text_w = std::max(max_text_w, MeasureTextWidth(hdc, row));
        }
        SelectObject(hdc, old);
        DeleteObject(font);
        ReleaseDC(hwnd_, hdc);
    }

    const int width = std::clamp(max_text_w + Scale(64), Scale(180), Scale(480));
    const int height = header_pad_ * 2 +
                       static_cast<int>(model_.rows.size()) * row_height_ +
                       footer_height_;

    int x = model_.caret_rect.left;
    int y = model_.caret_rect.bottom + Scale(4);
    const RECT &work = mi.rcWork;
    if (x + width > work.right) {
        x = std::max<int>(work.left, work.right - width);
    }
    if (x < work.left) x = work.left;
    if (y + height > work.bottom) {
        int above = model_.caret_rect.top - height - Scale(4);
        y = (above >= work.top) ? above : std::max<int>(work.top, work.bottom - height);
    }
    if (y < work.top) y = work.top;

    SetWindowPos(hwnd_, HWND_TOPMOST, x, y, width, height,
                 SWP_NOACTIVATE | SWP_NOOWNERZORDER);
}

int CandidateWindow::HitTestRow(int y) const {
    if (y < header_pad_) return -1;
    int idx = (y - header_pad_) / row_height_;
    if (idx < 0 || static_cast<size_t>(idx) >= model_.rows.size()) return -1;
    return idx;
}

void CandidateWindow::Paint(HDC hdc) {
    RECT rc{};
    GetClientRect(hwnd_, &rc);
    const bool dark = IsDarkTheme();

    const COLORREF bg = dark ? RGB(30, 32, 38) : RGB(252, 252, 254);
    const COLORREF border = dark ? RGB(64, 68, 82) : RGB(212, 216, 226);
    const COLORREF text_fg = dark ? RGB(238, 240, 246) : RGB(24, 27, 34);
    const COLORREF muted_fg = dark ? RGB(148, 155, 174) : RGB(114, 122, 140);
    const COLORREF sel_bg = dark ? RGB(45, 95, 196) : RGB(224, 236, 255);
    const COLORREF sel_fg = dark ? RGB(255, 255, 255) : RGB(15, 42, 102);
    const COLORREF hover_bg = dark ? RGB(44, 48, 58) : RGB(240, 243, 250);

    HBRUSH bg_brush = CreateSolidBrush(bg);
    FillRect(hdc, &rc, bg_brush);
    DeleteObject(bg_brush);

    HPEN border_pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_pen = SelectObject(hdc, border_pen);
    HGDIOBJ old_brush = SelectObject(hdc, GetStockObject(HOLLOW_BRUSH));
    Rectangle(hdc, rc.left, rc.top, rc.right, rc.bottom);
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(border_pen);

    HFONT font = CreateFontW(
        -Scale(14), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
    HFONT small_font = CreateFontW(
        -Scale(11), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");

    SetBkMode(hdc, TRANSPARENT);
    HGDIOBJ old_font = SelectObject(hdc, font);

    const uint32_t sel_rel =
        (model_.selected_index >= model_.page_start)
            ? (model_.selected_index - model_.page_start)
            : UINT32_MAX;

    for (size_t i = 0; i < model_.rows.size(); ++i) {
        const bool is_sel = (i == sel_rel);
        const bool is_hover = (static_cast<int>(i) == hover_row_);
        RECT row_rc{
            Scale(4),
            header_pad_ + static_cast<int>(i) * row_height_,
            rc.right - Scale(4),
            header_pad_ + static_cast<int>(i + 1) * row_height_,
        };
        if (is_sel || is_hover) {
            HBRUSH rb = CreateSolidBrush(is_sel ? sel_bg : hover_bg);
            FillRect(hdc, &row_rc, rb);
            DeleteObject(rb);
        }

        wchar_t num_buf[4] = {static_cast<wchar_t>(L'1' + i), L'\0'};
        RECT num_rc = row_rc;
        num_rc.left += Scale(8);
        num_rc.right = num_rc.left + Scale(20);
        SetTextColor(hdc, is_sel ? sel_fg : muted_fg);
        DrawTextW(hdc, num_buf, 1, &num_rc, DT_SINGLELINE | DT_VCENTER | DT_LEFT);

        RECT txt_rc = row_rc;
        txt_rc.left = num_rc.right + Scale(4);
        txt_rc.right -= Scale(10);
        SetTextColor(hdc, is_sel ? sel_fg : text_fg);
        DrawTextW(hdc, model_.rows[i].c_str(), static_cast<int>(model_.rows[i].size()),
                  &txt_rc, DT_SINGLELINE | DT_VCENTER | DT_LEFT | DT_END_ELLIPSIS | DT_NOPREFIX);
    }

    /* Footer: page indicator + Soh badge. */
    SelectObject(hdc, small_font);
    const CandidatePageWindow pw = ComputePageWindow(model_.total_count, model_.selected_index);
    wchar_t foot[64] = {};
    wsprintfW(foot, L"Soh  %u / %u", pw.page_index + 1u, std::max(1u, pw.page_count));
    RECT foot_rc{Scale(10), rc.bottom - footer_height_, rc.right - Scale(10), rc.bottom - Scale(2)};
    SetTextColor(hdc, muted_fg);
    DrawTextW(hdc, foot, -1, &foot_rc, DT_SINGLELINE | DT_VCENTER | DT_RIGHT);

    SelectObject(hdc, old_font);
    DeleteObject(font);
    DeleteObject(small_font);
}

LRESULT CALLBACK CandidateWindow::WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    CandidateWindow *self = nullptr;
    if (msg == WM_NCCREATE) {
        auto *cs = reinterpret_cast<CREATESTRUCTW *>(lParam);
        self = static_cast<CandidateWindow *>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        self->hwnd_ = hwnd;
    } else {
        self = reinterpret_cast<CandidateWindow *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->HandleMessage(msg, wParam, lParam);
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

LRESULT CandidateWindow::HandleMessage(UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_MOUSEACTIVATE:
            return MA_NOACTIVATE;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = BeginPaint(hwnd_, &ps);
            Paint(hdc);
            EndPaint(hwnd_, &ps);
            return 0;
        }
        case WM_MOUSEMOVE: {
            int row = HitTestRow(GET_Y_LPARAM(lParam));
            if (row != hover_row_) {
                hover_row_ = row;
                InvalidateRect(hwnd_, nullptr, FALSE);
            }
            return 0;
        }
        case WM_LBUTTONUP: {
            static_assert(sizeof(LPARAM) >= sizeof(uint64_t),
                          "64-bit LPARAM required to pass candidate_list_id");
            int row = HitTestRow(GET_Y_LPARAM(lParam));
            if (row >= 0 && model_.notify_hwnd != 0u && model_.candidate_list_id != 0u) {
                HWND target = reinterpret_cast<HWND>(static_cast<uintptr_t>(model_.notify_hwnd));
                const uint32_t abs_idx = model_.page_start + static_cast<uint32_t>(row);
                PostMessageW(target,
                             kWmSohCandidateClick,
                             static_cast<WPARAM>(abs_idx),
                             static_cast<LPARAM>(model_.candidate_list_id));
            }
            return 0;
        }
        default:
            return DefWindowProcW(hwnd_, msg, wParam, lParam);
    }
}

} /* namespace soh::win */
