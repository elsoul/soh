/*
 * soh_win_logic.h — Pure, UI-independent Windows host logic & IPC wire codec.
 *
 * Compiles with zero TSF/HWND dependency so every rule (JIS & US key mapping,
 * mode toggles, F6–F10 script forms, surrogate-safe UTF-16 <-> UTF-8, bounded
 * <= 256 UTF-16 surrounding-text extraction, 5-layer secure-input policy,
 * candidate paging, and binary IPC framing) can be unit-tested headlessly.
 */
#pragma once
#ifndef SOH_WIN_LOGIC_H
#define SOH_WIN_LOGIC_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "soh_core.h"

namespace soh::win {

constexpr uint32_t kIpcMagic = 0x534F4857u; /* "SOHW" */
constexpr uint32_t kIpcProtocolVersion = 1u;
constexpr uint32_t kIpcMaxPayloadBytes = 256u * 1024u;
constexpr uint32_t kMaxSurroundingUtf16 = 256u;
constexpr uint32_t kMaxContextUtf8Bytes = 1024u;
constexpr uint32_t kCandidatePageSize = 9u;

constexpr uint32_t kFeaturesAll =
    SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION |
    SOH_FEATURE_LM_RERANK | SOH_FEATURE_PERSONAL_LEARNING;

constexpr uint32_t kFeaturesNoLearning =
    SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION |
    SOH_FEATURE_LM_RERANK;

/* Win32 virtual-key constants mirrored so pure logic needs no <windows.h>. */
constexpr uint32_t kVkBack = 0x08u;
constexpr uint32_t kVkTab = 0x09u;
constexpr uint32_t kVkReturn = 0x0Du;
constexpr uint32_t kVkShift = 0x10u;
constexpr uint32_t kVkControl = 0x11u;
constexpr uint32_t kVkMenu = 0x12u; /* Alt */
constexpr uint32_t kVkCapital = 0x14u;
constexpr uint32_t kVkKana = 0x15u;
constexpr uint32_t kVkImeOn = 0x16u;
constexpr uint32_t kVkKanji = 0x19u;
constexpr uint32_t kVkImeOff = 0x1Au;
constexpr uint32_t kVkEscape = 0x1Bu;
constexpr uint32_t kVkConvert = 0x1Cu;    /* Henkan */
constexpr uint32_t kVkNonConvert = 0x1Du; /* Muhenkan */
constexpr uint32_t kVkSpace = 0x20u;
constexpr uint32_t kVkPrior = 0x21u; /* PageUp */
constexpr uint32_t kVkNext = 0x22u;  /* PageDown */
constexpr uint32_t kVkEnd = 0x23u;
constexpr uint32_t kVkHome = 0x24u;
constexpr uint32_t kVkLeft = 0x25u;
constexpr uint32_t kVkUp = 0x26u;
constexpr uint32_t kVkRight = 0x27u;
constexpr uint32_t kVkDown = 0x28u;
constexpr uint32_t kVkDelete = 0x2Eu;
constexpr uint32_t kVkLWin = 0x5Bu;
constexpr uint32_t kVkRWin = 0x5Cu;
constexpr uint32_t kVkF6 = 0x75u;
constexpr uint32_t kVkF7 = 0x76u;
constexpr uint32_t kVkF8 = 0x77u;
constexpr uint32_t kVkF9 = 0x78u;
constexpr uint32_t kVkF10 = 0x79u;
constexpr uint32_t kVkNumLock = 0x90u;
constexpr uint32_t kVkScroll = 0x91u;
constexpr uint32_t kVkLShift = 0xA0u;
constexpr uint32_t kVkRShift = 0xA1u;
constexpr uint32_t kVkLControl = 0xA2u;
constexpr uint32_t kVkRControl = 0xA3u;
constexpr uint32_t kVkLMenu = 0xA4u;
constexpr uint32_t kVkRMenu = 0xA5u;
constexpr uint32_t kVkOem3 = 0xC0u;          /* ` / ~ on US, @ on JIS */
constexpr uint32_t kVkDbeAlphanumeric = 0xF0u;
constexpr uint32_t kVkDbeKatakana = 0xF1u;
constexpr uint32_t kVkDbeHiragana = 0xF2u;
constexpr uint32_t kVkOemAuto = 0xF3u;       /* Hankaku/Zenkaku */
constexpr uint32_t kVkOemEnlw = 0xF4u;       /* Hankaku/Zenkaku */

/* Abstracted Windows modifier mask. */
constexpr uint32_t kWinModShift = 1u << 0;
constexpr uint32_t kWinModCtrl = 1u << 1;
constexpr uint32_t kWinModAlt = 1u << 2;
constexpr uint32_t kWinModWin = 1u << 3;
constexpr uint32_t kWinModCapsLock = 1u << 4;

/* Abstracted secure-field signal flags from TSF / Win32. */
constexpr uint32_t kSecureTfSecureMode = 1u << 0;
constexpr uint32_t kSecureInputScopePassword = 1u << 1;
constexpr uint32_t kSecureEsPassword = 1u << 2;
constexpr uint32_t kSecureKeyboardDisabled = 1u << 3;
constexpr uint32_t kSecureEmPasswordChar = 1u << 4;
constexpr uint32_t kSecureEmptyContext = 1u << 5;
constexpr uint32_t kSecureInputScopePrivate = 1u << 6;

/* Abstracted InputScope enum values from <inputscope.h> (pure constants so
 * soh_win_logic needs no Windows SDK headers). */
constexpr uint32_t kInputScopeDefault = 0u;
constexpr uint32_t kInputScopePassword = 31u;           /* IS_PASSWORD */
constexpr uint32_t kInputScopePrivate = 61u;            /* IS_PRIVATE */
constexpr uint32_t kInputScopeNumericPassword = 63u;    /* IS_NUMERIC_PASSWORD */
constexpr uint32_t kInputScopeNumericPin = 64u;         /* IS_NUMERIC_PIN */
constexpr uint32_t kInputScopeAlphanumericPin = 65u;    /* IS_ALPHANUMERIC_PIN */
constexpr uint32_t kInputScopeAlphanumericPinSet = 66u; /* IS_ALPHANUMERIC_PIN_SET */

enum class ActionKind : uint32_t {
    Ignore = 0,
    CoreKey = 1,
    ToggleMode = 2,
    SetHiragana = 3,
    SetDirect = 4,
    PickDigit = 5,
    PageUp = 6,
    PageDown = 7,
};

struct KeyAction {
    ActionKind kind = ActionKind::Ignore;
    SohKeyEvent key_event{SOH_KEY_OTHER, 0u, 0u};
    uint32_t digit = 0u; /* 1..9 for PickDigit */
};

bool IsModifierVk(uint32_t vk);
uint32_t ClassifyInputScopes(const uint32_t *scopes, size_t count);
bool IsSecureField(uint32_t secure_flags);
uint32_t EffectiveFeatureMask(bool secure, bool personal_learning_enabled);

/* Translates a Windows key-down event into a Soh host action.
 * `unicode_scalar` is the decoded Unicode scalar (0 if non-printable or dead key). */
KeyAction ClassifyKey(uint32_t vk,
                      uint32_t win_mods,
                      uint32_t unicode_scalar,
                      uint32_t session_state,
                      uint32_t input_mode,
                      bool candidates_visible);

/* True when dispatching `event` from `session_state` initiates conversion
 * (so the TSF host should read bounded surrounding text right before IPC). */
bool TriggersConversion(uint32_t session_state, const SohKeyEvent &event);

/* Surrogate-safe UTF-16 <-> UTF-8 conversion (invalid units become U+FFFD). */
std::string Utf16ToUtf8(const std::u16string &in);
std::u16string Utf8ToUtf16(const std::string &in);

/* Bounds a UTF-16 left-surrounding text buffer to the trailing `max_units`
 * UTF-16 code units without splitting a surrogate pair, then converts to UTF-8
 * bounded to `max_utf8_bytes` on a valid UTF-8 scalar boundary. */
std::string BoundLeftContextUtf16ToUtf8(const std::u16string &left_utf16,
                                        uint32_t max_units = kMaxSurroundingUtf16,
                                        uint32_t max_utf8_bytes = kMaxContextUtf8Bytes);

/* Candidate page math (9 items per page). */
struct CandidatePageWindow {
    uint32_t page_index = 0u;
    uint32_t page_count = 0u;
    uint32_t start = 0u;
    uint32_t end = 0u; /* exclusive */
};

CandidatePageWindow ComputePageWindow(uint32_t total_count,
                                      uint32_t selected_index,
                                      uint32_t page_size = kCandidatePageSize);

/* ---- Framed Binary IPC Protocol (soh_tsf.dll <-> soh-server.exe) -------- */

enum class IpcOp : uint32_t {
    Hello = 1,
    Key = 2,
    Commit = 3,
    Cancel = 4,
    SetMode = 5,
    ToggleMode = 6,
    SelectCandidate = 7,
    ChooseCandidate = 8,
    PickDigit = 9,
    PageMove = 10,
    SetSecure = 11,
    UpdateCaret = 12,
    CloseSession = 13,
    Shutdown = 14,
    FocusChanged = 15,
};

struct IpcRect {
    int32_t left = 0;
    int32_t top = 0;
    int32_t right = 0;
    int32_t bottom = 0;
};

struct IpcRequest {
    IpcOp op = IpcOp::Hello;
    uint64_t session_id = 0u;
    SohKeyEvent key_event{SOH_KEY_OTHER, 0u, 0u};
    uint32_t u32_arg = 0u; /* mode / digit / signed page delta / secure flag */
    uint64_t list_id = 0u;
    uint64_t candidate_id = 0u;
    uint64_t scope_id = 0u;
    uint64_t notify_hwnd = 0u; /* client message-only HWND for click notifications */
    IpcRect caret_rect{};
    bool has_caret_rect = false;
    bool has_context = false;
    bool secure = false;
    bool has_secure = false;
    std::string context_utf8;
};

struct IpcSegment {
    std::string text_utf8;
    uint32_t start_utf16 = 0u;
    uint32_t len_utf16 = 0u;
};

struct IpcCandidate {
    uint64_t id = 0u;
    std::string text_utf8;
    uint32_t source = 0u;
};

struct IpcResponse {
    int32_t status = SOH_STATUS_OK;
    uint32_t handled = 0u;
    uint32_t state = SOH_STATE_IDLE;
    uint32_t input_mode = SOH_INPUT_MODE_HIRAGANA;
    uint32_t flags = 0u;
    uint64_t generation = 0u;
    uint32_t preedit_len_utf16 = 0u;
    uint32_t caret_utf16 = 0u;
    uint32_t focus_start_utf16 = 0u;
    uint32_t focus_len_utf16 = 0u;
    uint64_t candidate_list_id = 0u;
    uint32_t candidate_count = 0u;
    uint32_t selected_index = 0u;
    uint32_t segment_count = 0u;
    uint32_t focused_segment = 0u;
    uint32_t server_abi = SOH_ABI_VERSION;
    uint32_t lm_loaded = 0u;
    std::string commit_utf8;
    std::string preedit_utf8;
    std::string dict_label;
    std::vector<IpcSegment> segments;
    std::vector<IpcCandidate> page_candidates;
    uint32_t page_start = 0u;
};

/* Encodes into `[u32 total_payload_len][payload...]`. Returns false if oversized. */
bool EncodeIpcRequest(const IpcRequest &req, std::vector<uint8_t> *out);
bool DecodeIpcRequest(const uint8_t *payload, size_t len, IpcRequest *out);

bool EncodeIpcResponse(const IpcResponse &resp, std::vector<uint8_t> *out);
bool DecodeIpcResponse(const uint8_t *payload, size_t len, IpcResponse *out);

} /* namespace soh::win */

#endif /* SOH_WIN_LOGIC_H */
