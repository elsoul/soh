/*
 * soh_candidate_window.h — Native Per-Monitor-DPI-v2 Windows candidate popup.
 *
 * Rendered by `soh-server.exe` on its UI thread (`WS_EX_NOACTIVATE |
 * WS_EX_TOPMOST | WS_EX_TOOLWINDOW`) so it never steals keyboard focus from
 * any Win32 or UWP/AppContainer application.
 */
#ifndef SOH_CANDIDATE_WINDOW_H
#define SOH_CANDIDATE_WINDOW_H

#include <windows.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../common/soh_win_logic.h"

namespace soh::win {

struct CandidatePopupModel {
    bool visible = false;
    uint64_t owner_session_id = 0u;
    uint64_t notify_hwnd = 0u;
    uint64_t candidate_list_id = 0u;
    uint32_t total_count = 0u;
    uint32_t page_start = 0u;
    uint32_t selected_index = 0u;
    IpcRect caret_rect{};
    std::vector<std::wstring> rows;
};

class CandidateWindow {
public:
    CandidateWindow() = default;
    ~CandidateWindow();

    CandidateWindow(const CandidateWindow &) = delete;
    CandidateWindow &operator=(const CandidateWindow &) = delete;

    bool Create(HINSTANCE instance);
    void Destroy();

    void Update(const CandidatePopupModel &model);
    void Hide(uint64_t owner_session_id = 0u);

    HWND hwnd() const { return hwnd_; }

private:
    static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    LRESULT HandleMessage(UINT msg, WPARAM wParam, LPARAM lParam);

    void Paint(HDC hdc);
    void PositionAndResize();
    int HitTestRow(int y) const;
    bool IsDarkTheme() const;
    int Scale(int px) const;

    HWND hwnd_ = nullptr;
    UINT dpi_ = 96u;
    CandidatePopupModel model_{};
    int hover_row_ = -1;
    int row_height_ = 30;
    int header_pad_ = 6;
    int footer_height_ = 22;
};

} /* namespace soh::win */

#endif /* SOH_CANDIDATE_WINDOW_H */
