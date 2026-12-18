/*
 * soh_win_ipc_security.cpp — User SID lookup, AppContainer SDDL DACL, Named Pipe
 *                            peer verification, and desktop server launch helpers.
 */
#include <windows.h>
#include <sddl.h>

#include "soh_win_ipc.h"

#include <string>
#include <vector>

namespace soh::win {

namespace {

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

} /* namespace */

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

} /* namespace soh::win */
