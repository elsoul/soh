# Windows TSF Host Architecture (`soh_tsf.dll` + `soh-server.exe`)

Updated: 2026-12-18. ABI: `SOH_ABI_VERSION = 6` ([`include/soh_core.h`](../../include/soh_core.h)).

## 1. Design Principles

`windows/` brings Soh to Windows 10 and Windows 11 (x64) on top of the exact same OS-independent Rust conversion core (`soh-core` + `soh-lm` + `soh-ffi`, zero external crates.io dependencies) using a **two-process TSF architecture** (the same pattern used by Google Japanese Input / Mozc and Microsoft IME):

- **Thin in-process COM DLL (`soh_tsf.dll`)**:
  - Loaded into every desktop and AppContainer application (Notepad, Chrome, Edge, VS Code, Windows Terminal, Explorer, UWP apps) via Windows Text Services Framework (`ITfTextInputProcessorEx`).
  - Holds **zero** dictionary or neural model memory (< 300 KB resident per host process), keeping RAM bounded and complying with AppContainer sandboxing.
  - Registers `GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT`, `GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT`, `GUID_TFCAT_TIPCAP_SECUREMODE`, `GUID_TFCAT_TIPCAP_UIELEMENTENABLED`, `GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER`, and `GUID_TFCAT_TIP_KEYBOARD` under `ja-JP` (`0x0411`) with Soh's official multi-resolution icon (`windows/assets/soh.ico`).
- **Single per-user engine & UI server (`soh-server.exe`)**:
  - Links `target/release/soh_ffi.lib` directly via `include/soh_core.h`.
  - Maps `system.sohdict` (109.6 MB, `rules 15`) read-only via Win32 `CreateFileMappingW(..., PAGE_READONLY)` + `MapViewOfFile(..., FILE_MAP_READ)` (falling back automatically to heap if non-mappable) and opens `system.sohlm` (`Soh-LM v5` default, 102.4 MB, also mapped read-only in clean OS page cache) asynchronously on a background thread so typing never blocks on model loading.
  - Persists on-device personal learning (`%LOCALAPPDATA%\Soh\personal.sohlearn`) with a `1.5 s` debounced background flush and synchronous shutdown flush.
  - Serves `soh_tsf.dll` over a user-private Named Pipe (`\\.\pipe\soh-ime-<UserSID>`) protected by an explicit SDDL DACL allowing `SYSTEM`, `Administrators`, the current user SID, and `ALL APPLICATION PACKAGES` (`AC`, for Windows 11 AppContainer clients) while denying all other users on the machine, reinforced by server-side `VerifyNamedPipeClientSameUser` validation (rejecting `SECURITY_ANONYMOUS` and cross-user connections).
  - Renders a native Per-Monitor-DPI-v2 candidate popup (`WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW`) with Windows 11 rounded corners, Light/Dark auto-theme following `AppsUseLightTheme`, monitor work-area clamping, composition-owner tracking across focus switches, and mouse hover/click selection.
- **Native UTF-16 alignment**: `soh_core.h` reports caret and segment positions in UTF-16 code units, matching Windows TSF (`ITfRange` / `WCHAR`) directly with zero UTF-16/scalar re-indexing drift.
- **5-layer secure input & focus-lifecycle isolation**: On `TF_TMAE_SECUREMODE`, `GUID_PROP_INPUTSCOPE` (`IS_PASSWORD`, `IS_NUMERIC_PIN`, `IS_ALPHANUMERIC_PIN`, or `IS_PRIVATE` queried directly on the active `ITfContext`; false-positive `TS_SS_NOHIDDENTEXT` cutoffs were removed in `v0.3.3` so Chromium/Edge/VS Code/Electron retain full contextual conversion), `GUID_COMPARTMENT_KEYBOARD_DISABLED`, `GUID_COMPARTMENT_EMPTYCONTEXT`, `ES_PASSWORD`, or `EM_GETPASSWORDCHAR != 0`, `soh_tsf.dll` skips surrounding-text reads and sends per-request `IpcRequest::has_secure` state; `soh-server.exe` enforces `set_features(0)`, `clear_context()`, `clear_adaptation()`, `set_lm(NULL)`, and `set_learner(NULL)` without permanently latching sessions, and clears ephemeral context / `recent_committed` on `IpcOp::FocusChanged`.
- **Non-blocking fail-open typing**: Client Named Pipe I/O uses `FILE_FLAG_OVERLAPPED` with a strict `150 ms` total connect/write/read deadline (`CancelIoEx` + close on timeout). If `soh-server.exe` is unavailable or stalls, `soh_tsf.dll` returns `handled = false` so keys pass straight through to the OS without ever freezing an application.

## 2. Module Map

| Path | Role |
| --- | --- |
| `windows/common/soh_win_guids.h` | Stable COM/TSF CLSID, profile, display-attribute, and LangBar GUIDs. |
| `windows/common/soh_win_{logic,keymap}.{h,cpp}` | Pure C++17 key classification (JIS & US layouts, mode toggles, F6–F10, Shift+arrows), UTF-16↔UTF-8 surrogate-safe conversion, bounded `≤ 256 UTF-16` surrounding-text extraction, secure policy, and binary IPC wire codec (every production file `≤ 400` lines). |
| `windows/common/soh_win_{ipc,ipc_security}.{h,cpp}` | Per-user Named Pipe path/SDDL security descriptor, same-user SID verification, framed client with `150 ms` timeout, and on-demand `soh-server.exe` launcher. |
| `windows/server/soh_win_learner.{h,cpp}` | Shared `SohLearner` coordinator with `1.5 s` debounced background save and clean shutdown flush. |
| `windows/server/soh_candidate_window.{h,cpp}` | HiDPI Per-Monitor-v2 candidate popup window with Win11 rounded corners, auto Light/Dark theme, and click selection. |
| `windows/server/soh_server{,_internal,_ipc,_tray}.{h,cpp}` | Single-instance per-user engine server, async LM loader, overlapped Named Pipe dispatcher, System Tray menu, and `--headless` CI mode. |
| `windows/tsf/soh_tsf_display_attr.{h,cpp}` | `ITfDisplayAttributeProvider` / `ITfDisplayAttributeInfo` underline styles. |
| `windows/tsf/soh_tsf_langbar.{h,cpp}` | `ITfLangBarItemButton` (`あ`/`A`) taskbar indicator & toggle. |
| `windows/tsf/soh_tsf_{service,keyevent,composition,context}.{h,cpp}` | `SohTextService` COM implementation (`ITfTextInputProcessorEx`, key sink, composition sink, edit sessions, caret rect, surrounding text). |
| `windows/tsf/dllmain.cpp` | COM class factory and `DllRegisterServer` / `DllUnregisterServer`. |
| `windows/tests/host_harness.cpp` | Headless Windows verification suite (`147/147` checks: logic, `GUID_PROP_INPUTSCOPE` & unlatched secure policy, `FocusChanged` context isolation, `SECURITY_ANONYMOUS` pipe rejection, C ABI + `Soh-LM v5`/`v2`, atomic `.sohlearn`, live Named Pipe E2E, `soh_tsf.dll` COM factory). |
| `windows/installer/soh.iss` | Bilingual Inno Setup 6 one-click installer (`Soh-<ver>-x64-setup.exe`, HiDPI brand wizard artwork `windows/assets/wizard-*.bmp`, Apache-2.0 license page, and localized quick-start guide). |

## 3. CPU Acceleration, Static Privacy Audit & Signing

- **Zero external BLAS (`crates/soh-lm/src/gemm/`)**: `crates/soh-lm/src/gemm/` (`mod.rs`, `avx2/*`) automatically dispatches runtime-detected x86_64 **AVX2+FMA** L1-tiled `3×4` Q8 GEMM + parallel `lm_head` kernels across Soh's zero-dependency bounded worker pool (`LmPool`, default up to 4 threads via `std::thread`, configurable via `SOH_LM_THREADS`) on Windows x64 with zero external DLL dependencies.
- **Static zero-network & zero-redistributable verification**: `windows/scripts/build.ps1` compiles with MSVC `/W4 /WX /MT` (static CRT) and inspects `dumpbin /imports` on both `soh_tsf.dll` and `soh-server.exe`, failing the build if any networking/socket/HTTP DLL (`ws2_32`, `winhttp`, `wininet`, `urlmon`, `dnsapi`, etc.) or dynamic VC++ Redistributable DLL is imported.
- **Authenticode signing**: `.github/workflows/release.yml` supports cloud-HSM **Azure Artifact Signing** (`ELSOUL LABO B.V.`) over GitHub OIDC (`azure/login` + `azure/artifact-signing-action`) for `soh_tsf.dll`, `soh-server.exe`, and `Soh-<ver>-x64-setup.exe` (attaching the signed `Soh-0.8.3-x64-setup.exe` installer upon Microsoft Azure Artifact Signing identity validation, while local source packaging works out of the box).
