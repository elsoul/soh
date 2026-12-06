/*
 * host_harness.cpp — Headless Windows verification suite for Soh (C++17).
 *
 * Exercises:
 *   1. Pure host logic (`soh_win_logic`): JIS & US mode keys, F6–F10 script forms,
 *      1..9 quick pick & PageUp/PageDown paging, surrogate-pair UTF-16 <-> UTF-8,
 *      bounded <= 256 UTF-16 left-context slicing, 5-layer secure policy, and
 *      binary IPC framing (roundtrip + malformed/truncated packet rejection).
 *   2. Direct C ABI v6 (`soh_ffi.lib`) + `system.sohdict` + `Soh-LM v2`:
 *      verifies real Japanese conversion, unpunctuated clause-final `Skeetと同じにしよう`,
 *      isolated stray romaji recovery (`tatoebaskonoyouni`), and Windows atomic
 *      `.sohlearn` persistence (overwrite existing file + reload).
 *   3. Live Named Pipe E2E roundtrip against `soh-server.exe --headless`:
 *      Hello -> Hiragana romaji typing -> Space conversion -> Enter commit ->
 *      left-context conversion (`Skeet` + `とおなじにしよう`) -> 5-layer secure-field
 *      cutoff -> ToggleMode -> clean Shutdown.
 *   4. COM DLL verification (`LoadLibraryW("soh_tsf.dll")` -> `DllGetClassObject`
 *      -> `IClassFactory::CreateInstance(IID_ITfTextInputProcessorEx)` ->
 *      `ITfDisplayAttributeProvider::EnumDisplayAttributeInfo` -> clean Release
 *      & `DllCanUnloadNow() == S_OK`).
 */
#include <windows.h>
#include <msctf.h>
#include <objbase.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "soh_core.h"
#include "../common/soh_win_guids.h"
#include "../common/soh_win_ipc.h"
#include "../common/soh_win_logic.h"
#include "../server/soh_win_learner.h"

namespace {

using namespace soh::win;

int g_passed = 0;
int g_failed = 0;

void Check(bool cond, const char *label) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", label);
    }
}

void TestPureLogic() {
    /* 1. Bare modifiers ignored. */
    for (uint32_t vk : {kVkShift, kVkLShift, kVkControl, kVkMenu, kVkLWin, kVkCapital}) {
        auto act = ClassifyKey(vk, kWinModShift, 0u, SOH_STATE_IDLE, SOH_INPUT_MODE_HIRAGANA, false);
        Check(act.kind == ActionKind::Ignore, "modifier key ignored");
    }

    /* 2. JIS & US mode toggles. */
    Check(ClassifyKey(kVkKanji, 0u, 0u, SOH_STATE_IDLE, SOH_INPUT_MODE_HIRAGANA, false).kind ==
              ActionKind::ToggleMode,
          "VK_KANJI toggles mode");
    Check(ClassifyKey(kVkOemAuto, 0u, 0u, SOH_STATE_IDLE, SOH_INPUT_MODE_DIRECT, false).kind ==
              ActionKind::ToggleMode,
          "VK_OEM_AUTO toggles mode from Direct");
    Check(ClassifyKey(kVkOem3, kWinModAlt, static_cast<uint32_t>('`'), SOH_STATE_IDLE,
                      SOH_INPUT_MODE_HIRAGANA, false)
                  .kind == ActionKind::ToggleMode,
          "Alt+` toggles mode");
    Check(ClassifyKey(kVkSpace, kWinModCtrl, static_cast<uint32_t>(' '), SOH_STATE_IDLE,
                      SOH_INPUT_MODE_DIRECT, false)
                  .kind == ActionKind::ToggleMode,
          "Ctrl+Space toggles mode");
    Check(ClassifyKey(kVkImeOn, 0u, 0u, SOH_STATE_IDLE, SOH_INPUT_MODE_DIRECT, false).kind ==
              ActionKind::SetHiragana,
          "VK_IME_ON sets Hiragana");
    Check(ClassifyKey(kVkImeOff, 0u, 0u, SOH_STATE_COMPOSING, SOH_INPUT_MODE_HIRAGANA, false).kind ==
              ActionKind::SetDirect,
          "VK_IME_OFF sets Direct");
    Check(ClassifyKey(kVkNonConvert, 0u, 0u, SOH_STATE_IDLE, SOH_INPUT_MODE_HIRAGANA, false).kind ==
              ActionKind::SetDirect,
          "Muhenkan sets Direct");
    Check(ClassifyKey(kVkConvert, 0u, 0u, SOH_STATE_IDLE, SOH_INPUT_MODE_DIRECT, false).kind ==
              ActionKind::SetHiragana,
          "Henkan in IDLE sets Hiragana");
    {
        auto henkan = ClassifyKey(kVkConvert, 0u, 0u, SOH_STATE_COMPOSING, SOH_INPUT_MODE_HIRAGANA, false);
        Check(henkan.kind == ActionKind::CoreKey && henkan.key_event.kind == SOH_KEY_SPACE,
              "Henkan in COMPOSING converts");
    }

    /* 3. Direct mode passes printable keys through untouched. */
    Check(ClassifyKey('A', 0u, static_cast<uint32_t>('a'), SOH_STATE_IDLE, SOH_INPUT_MODE_DIRECT, false)
                  .kind == ActionKind::Ignore,
          "Direct mode passes 'a' through");

    /* 4. F6–F10 script-form shortcuts while composing + TriggersConversion alignment (H3). */
    const std::pair<uint32_t, uint32_t> fkeys[] = {
        {kVkF6, 'j'}, {kVkF7, 'k'}, {kVkF8, ';'}, {kVkF9, 'l'}, {kVkF10, ':'},
    };
    for (auto [vk, cp] : fkeys) {
        auto act = ClassifyKey(vk, 0u, 0u, SOH_STATE_COMPOSING, SOH_INPUT_MODE_HIRAGANA, false);
        Check(act.kind == ActionKind::CoreKey && act.key_event.kind == SOH_KEY_CHAR &&
                  act.key_event.codepoint == cp && act.key_event.modifiers == SOH_MOD_CONTROL,
              "F6-F10 script-form mapping");
        Check(TriggersConversion(SOH_STATE_COMPOSING, act.key_event),
              "F6-F10 triggers conversion in COMPOSING");
    }
    Check(TriggersConversion(SOH_STATE_COMPOSING, SohKeyEvent{SOH_KEY_SPACE, 0u, 0u}),
          "Space triggers conversion in COMPOSING");
    Check(TriggersConversion(SOH_STATE_COMPOSING, SohKeyEvent{SOH_KEY_SPACE, 0u, SOH_MOD_SHIFT}),
          "Shift+Space triggers conversion in COMPOSING");
    Check(!TriggersConversion(SOH_STATE_COMPOSING, SohKeyEvent{SOH_KEY_DOWN, 0u, 0u}),
          "Down arrow does NOT trigger conversion in COMPOSING");
    Check(TriggersConversion(SOH_STATE_COMPOSING,
                             SohKeyEvent{SOH_KEY_CHAR, static_cast<uint32_t>('j'), SOH_MOD_CONTROL}),
          "Ctrl+J triggers conversion in COMPOSING");
    Check(TriggersConversion(SOH_STATE_COMPOSING,
                             SohKeyEvent{SOH_KEY_CHAR, static_cast<uint32_t>('K'), SOH_MOD_CONTROL}),
          "Ctrl+K triggers conversion in COMPOSING");
    Check(TriggersConversion(SOH_STATE_COMPOSING,
                             SohKeyEvent{SOH_KEY_CHAR, static_cast<uint32_t>('l'), SOH_MOD_CONTROL}),
          "Ctrl+L triggers conversion in COMPOSING");
    Check(!TriggersConversion(
              SOH_STATE_COMPOSING,
              SohKeyEvent{SOH_KEY_CHAR, static_cast<uint32_t>('j'), SOH_MOD_CONTROL | SOH_MOD_SHIFT}),
          "Ctrl+Shift+J does NOT trigger conversion");
    Check(TriggersConversion(
              SOH_STATE_COMPOSING,
              SohKeyEvent{SOH_KEY_CHAR, static_cast<uint32_t>(':'), SOH_MOD_CONTROL | SOH_MOD_SHIFT}),
          "Ctrl+Shift+: triggers conversion");
    Check(TriggersConversion(SOH_STATE_COMPOSING,
                             SohKeyEvent{SOH_KEY_CHAR, static_cast<uint32_t>(';'), SOH_MOD_CONTROL}),
          "Ctrl+; triggers conversion");
    Check(!TriggersConversion(SOH_STATE_COMPOSING,
                              SohKeyEvent{SOH_KEY_CHAR, static_cast<uint32_t>('a'), SOH_MOD_CONTROL}),
          "Ctrl+A does NOT trigger conversion");
    Check(!TriggersConversion(SOH_STATE_COMPOSING,
                              SohKeyEvent{SOH_KEY_SPACE, 0u, SOH_MOD_OPTION}),
          "Alt+Space does NOT trigger conversion");
    Check(!TriggersConversion(SOH_STATE_IDLE, SohKeyEvent{SOH_KEY_SPACE, 0u, 0u}),
          "Space in IDLE does NOT trigger conversion");
    Check(!TriggersConversion(SOH_STATE_CONVERTING, SohKeyEvent{SOH_KEY_SPACE, 0u, 0u}),
          "Space in CONVERTING does NOT trigger conversion");

    /* 5. Digit pick & candidate paging while candidate popup visible. */
    {
        auto p3 = ClassifyKey('3', 0u, static_cast<uint32_t>('3'), SOH_STATE_CONVERTING,
                              SOH_INPUT_MODE_HIRAGANA, true);
        Check(p3.kind == ActionKind::PickDigit && p3.digit == 3u, "digit 3 picks candidate 3");
        auto pu = ClassifyKey(kVkPrior, 0u, 0u, SOH_STATE_CONVERTING, SOH_INPUT_MODE_HIRAGANA, true);
        auto pd = ClassifyKey(kVkNext, 0u, 0u, SOH_STATE_CONVERTING, SOH_INPUT_MODE_HIRAGANA, true);
        Check(pu.kind == ActionKind::PageUp && pd.kind == ActionKind::PageDown, "PageUp/PageDown");
    }

    /* 6. Surrogate-safe UTF-16 <-> UTF-8 roundtrip (incl. U+1F680 rocket emoji). */
    {
        const std::string orig = "Soh\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xF0\x9F\x9A\x80";
        std::u16string u16 = Utf8ToUtf16(orig);
        Check(u16.size() == 8u, "UTF-16 surrogate pair length (3 + 3 + 2 = 8)");
        Check(Utf16ToUtf8(u16) == orig, "UTF-16 <-> UTF-8 surrogate roundtrip");
    }

    /* 7. Bounded <= 256 UTF-16 left context never splits surrogate pairs. */
    {
        /* Case A: surrogate pair straddles the cut at index [43, 44] (size=300, max=256). */
        std::u16string split_pair(300, u'a');
        split_pair[43] = 0xD83Du;
        split_pair[44] = 0xDE80u;
        std::string bounded_split = BoundLeftContextUtf16ToUtf8(split_pair, 256u, 1024u);
        Check(bounded_split.size() == 255u, "surrogate-safe left bound drops split low surrogate");
        Check(bounded_split.find("\xEF\xBF\xBD") == std::string::npos, "no U+FFFD from split surrogate");

        /* Case B: complete surrogate pair starts right at cut=44 -> 4 UTF-8 bytes + 254 'a' = 258 bytes. */
        std::u16string whole_pair(300, u'a');
        whole_pair[44] = 0xD83Du;
        whole_pair[45] = 0xDE80u;
        std::string bounded_whole = BoundLeftContextUtf16ToUtf8(whole_pair, 256u, 1024u);
        Check(bounded_whole.size() == 258u && bounded_whole.substr(0, 4) == "\xF0\x9F\x9A\x80",
              "surrogate-safe left bound preserves intact pair at boundary");
        Check(bounded_whole.find("\xEF\xBF\xBD") == std::string::npos, "no U+FFFD from intact surrogate");

        /* Case C (L1): leading orphaned low surrogate at index 0 (size <= max_units). */
        std::u16string leading_low = {0xDE80u, u'a', u'b', u'c'};
        std::string bounded_lead = BoundLeftContextUtf16ToUtf8(leading_low, 256u, 1024u);
        Check(bounded_lead == "abc", "surrogate-safe left bound skips leading low surrogate at index 0");
        std::u16string only_low = {0xDC00u};
        Check(BoundLeftContextUtf16ToUtf8(only_low, 256u, 1024u).empty(),
              "surrogate-safe left bound yields empty on lone low surrogate");
    }

    /* 8. 5-layer secure policy + GUID_PROP_INPUTSCOPE classification (C3; TS_SS_NOHIDDENTEXT removed). */
    Check(!IsSecureField(0u), "non-secure flags");
    Check(IsSecureField(kSecureTfSecureMode), "TF_TMAE_SECUREMODE");
    Check(IsSecureField(kSecureInputScopePassword), "InputScope IS_PASSWORD / IS_NUMERIC_PASSWORD");
    Check(IsSecureField(kSecureInputScopePrivate), "InputScope IS_PRIVATE");
    Check(IsSecureField(kSecureEsPassword), "ES_PASSWORD");
    Check(IsSecureField(kSecureKeyboardDisabled), "GUID_COMPARTMENT_KEYBOARD_DISABLED");
    Check(IsSecureField(kSecureEmPasswordChar), "EM_GETPASSWORDCHAR");
    Check(IsSecureField(kSecureEmptyContext), "GUID_COMPARTMENT_EMPTYCONTEXT");
    {
        Check(ClassifyInputScopes(nullptr, 0u) == 0u, "ClassifyInputScopes(null, 0) == 0");
        const uint32_t normal_scopes[] = {kInputScopeDefault, 1u /* IS_URL */, 50u /* IS_SEARCH */, 57u /* IS_TEXT */};
        Check(ClassifyInputScopes(normal_scopes, 4u) == 0u, "normal InputScopes are not secure");
        const uint32_t pw_scope[] = {kInputScopePassword};
        Check(ClassifyInputScopes(pw_scope, 1u) == kSecureInputScopePassword,
              "IS_PASSWORD -> kSecureInputScopePassword");
        const uint32_t num_pw_scope[] = {kInputScopeNumericPassword};
        Check(ClassifyInputScopes(num_pw_scope, 1u) == kSecureInputScopePassword,
              "IS_NUMERIC_PASSWORD -> kSecureInputScopePassword");
        const uint32_t priv_scope[] = {kInputScopePrivate};
        Check(ClassifyInputScopes(priv_scope, 1u) == kSecureInputScopePrivate,
              "IS_PRIVATE -> kSecureInputScopePrivate");
        const uint32_t mixed_scopes[] = {kInputScopeDefault, kInputScopePassword, kInputScopePrivate};
        Check(ClassifyInputScopes(mixed_scopes, 3u) ==
                  (kSecureInputScopePassword | kSecureInputScopePrivate),
              "mixed InputScopes combine password and private flags");
    }
    Check(EffectiveFeatureMask(true, true) == 0u, "secure forces feature mask 0");
    Check(EffectiveFeatureMask(false, true) == kFeaturesAll, "normal learning on");
    Check(EffectiveFeatureMask(false, false) == kFeaturesNoLearning, "normal learning off");

    /* 9. Binary IPC codec roundtrip (incl. has_secure & FocusChanged) & malformed rejection. */
    {
        IpcRequest req{};
        req.op = IpcOp::Key;
        req.session_id = 0x123456789ABCDEF0ull;
        req.key_event = {SOH_KEY_SPACE, 0u, SOH_MOD_SHIFT};
        req.scope_id = 42u;
        req.has_context = true;
        req.context_utf8 = "Skeet";
        req.has_caret_rect = true;
        req.caret_rect = {100, 200, 180, 230};
        req.has_secure = true;
        req.secure = false;
        std::vector<uint8_t> frame;
        Check(EncodeIpcRequest(req, &frame) && frame.size() > 4u, "encode IpcRequest");
        IpcRequest dec{};
        Check(DecodeIpcRequest(frame.data() + 4, frame.size() - 4, &dec), "decode IpcRequest");
        Check(dec.op == req.op && dec.session_id == req.session_id &&
                  dec.context_utf8 == "Skeet" && dec.caret_rect.top == 200 &&
                  dec.has_secure && !dec.secure,
              "IpcRequest roundtrip equality (incl. has_secure=true, secure=false)");
        Check(!DecodeIpcRequest(frame.data() + 4, 8, &dec), "truncated IpcRequest rejected");

        IpcRequest fc{};
        fc.op = IpcOp::FocusChanged;
        fc.session_id = 99u;
        fc.has_secure = true;
        fc.secure = true;
        Check(EncodeIpcRequest(fc, &frame), "encode FocusChanged");
        Check(DecodeIpcRequest(frame.data() + 4, frame.size() - 4, &dec) &&
                  dec.op == IpcOp::FocusChanged && dec.has_secure && dec.secure,
              "decode FocusChanged roundtrip");
    }
}

void TestDirectCoreAndLearner(const std::string &dict_path, const std::string &lm_path) {
    Check(soh_abi_version() == SOH_ABI_VERSION, "soh_abi_version == 6");

    SohEngine *engine = nullptr;
    if (!dict_path.empty() && std::filesystem::is_regular_file(dict_path)) {
        Check(soh_engine_new_with_dictionary(
                  SOH_ABI_VERSION,
                  reinterpret_cast<const uint8_t *>(dict_path.data()),
                  dict_path.size(),
                  &engine) == SOH_STATUS_OK,
              "open system.sohdict on Windows");
    } else {
        Check(soh_engine_new(SOH_ABI_VERSION, &engine) == SOH_STATUS_OK, "open builtin dict");
    }
    if (!engine) return;

    SohLm *lm = nullptr;
    if (!lm_path.empty() && std::filesystem::is_regular_file(lm_path)) {
        Check(soh_lm_open(SOH_ABI_VERSION,
                          reinterpret_cast<const uint8_t *>(lm_path.data()),
                          lm_path.size(),
                          &lm) == SOH_STATUS_OK,
              "open Soh-LM v2 on Windows");
    }

    SohSession *sess = nullptr;
    Check(soh_session_new(engine, &sess) == SOH_STATUS_OK && sess != nullptr, "create SohSession");
    if (sess && lm) {
        Check(soh_session_set_lm(sess, lm) == SOH_STATUS_OK, "attach Soh-LM v2");
        Check(soh_session_set_features(sess, kFeaturesNoLearning) == SOH_STATUS_OK,
              "enable WORK_CONTEXT + LM_RERANK");

        /* Test 1: Unpunctuated clause-final `Skeet` + `とおなじにしよう` -> `と同じにしよう`. */
        const char *ctx = "Skeet";
        soh_session_set_context(sess, 1u, reinterpret_cast<const uint8_t *>(ctx), std::strlen(ctx));
        SohResponse r{};
        for (const char *p = "toonajinishiyou"; *p; ++p) {
            SohKeyEvent ev{SOH_KEY_CHAR, static_cast<uint32_t>(static_cast<unsigned char>(*p)), 0u};
            soh_session_handle_key(sess, &ev, &r);
        }
        SohKeyEvent sp{SOH_KEY_SPACE, 0u, 0u};
        soh_session_handle_key(sess, &sp, &r);
        std::string pre(reinterpret_cast<const char *>(r.preedit.ptr), r.preedit.len_bytes);
        Check(pre == "\xE3\x81\xA8\xE5\x90\x8C\xE3\x81\x98\xE3\x81\xAB\xE3\x81\x97\xE3\x82\x88\xE3\x81\x86",
              "Windows AVX2 Soh-LM v2 converts Skeet + toonajinishiyou -> と同じにしよう");
        soh_session_cancel(sess, &r);

        /* Test 2: Stray romaji recovery `tatoebaskonoyouni` -> `例えばこのように`. */
        soh_session_clear_context(sess);
        for (const char *p = "tatoebaskonoyouni"; *p; ++p) {
            SohKeyEvent ev{SOH_KEY_CHAR, static_cast<uint32_t>(static_cast<unsigned char>(*p)), 0u};
            soh_session_handle_key(sess, &ev, &r);
        }
        soh_session_handle_key(sess, &sp, &r);
        std::string pre2(reinterpret_cast<const char *>(r.preedit.ptr), r.preedit.len_bytes);
        Check(pre2 == "\xE4\xBE\x8B\xE3\x81\x88\xE3\x81\xB0\xE3\x81\x93\xE3\x81\xAE\xE3\x82\x88\xE3\x81\x86\xE3\x81\xAB",
              "Windows AVX2 Soh-LM v2 recovers tatoebaskonoyouni -> 例えばこのように");
        soh_session_cancel(sess, &r);
    }

    /* Test 3: Windows atomic `.sohlearn` save -> overwrite -> reload -> delete. */
    {
        wchar_t tmp_dir[MAX_PATH] = {};
        GetTempPathW(MAX_PATH, tmp_dir);
        std::wstring learn_w = std::wstring(tmp_dir) + L"soh-win-harness-test.sohlearn";
        std::string learn_u8 = Utf16ToUtf8(
            std::u16string(reinterpret_cast<const char16_t *>(learn_w.c_str()), learn_w.size()));

        SohLearner *l1 = nullptr;
        Check(soh_learner_new(SOH_ABI_VERSION, &l1) == SOH_STATUS_OK && l1 != nullptr, "learner new");
        Check(soh_learner_save_file(l1, reinterpret_cast<const uint8_t *>(learn_u8.data()),
                                    learn_u8.size()) == SOH_STATUS_OK,
              "Windows learner initial atomic save");
        Check(soh_learner_save_file(l1, reinterpret_cast<const uint8_t *>(learn_u8.data()),
                                    learn_u8.size()) == SOH_STATUS_OK,
              "Windows learner overwrite existing file atomically");
        soh_learner_free(l1);

        SohLearner *l2 = nullptr;
        Check(soh_learner_open_file(SOH_ABI_VERSION,
                                    reinterpret_cast<const uint8_t *>(learn_u8.data()),
                                    learn_u8.size(), &l2) == SOH_STATUS_OK && l2 != nullptr,
              "Windows learner reload saved file");
        soh_learner_free(l2);
        Check(soh_learner_delete_file(reinterpret_cast<const uint8_t *>(learn_u8.data()),
                                      learn_u8.size()) == SOH_STATUS_OK,
              "Windows learner delete file");
    }

    if (sess) soh_session_free(sess);
    if (lm) soh_lm_free(lm);
    soh_engine_free(engine);
}

void TestWinLearnerShutdownDrain(const std::string &dict_path) {
    SohEngine *engine = nullptr;
    if (!dict_path.empty() && std::filesystem::is_regular_file(dict_path)) {
        if (soh_engine_new_with_dictionary(
                SOH_ABI_VERSION,
                reinterpret_cast<const uint8_t *>(dict_path.data()),
                dict_path.size(),
                &engine) != SOH_STATUS_OK) {
            engine = nullptr;
        }
    }
    if (!engine) {
        soh_engine_new(SOH_ABI_VERSION, &engine);
    }
    if (!engine) {
        Check(false, "learner drain test engine creation");
        return;
    }

    SohSession *sess = nullptr;
    Check(soh_session_new(engine, &sess) == SOH_STATUS_OK && sess != nullptr,
          "learner drain test session creation");
    if (!sess) {
        soh_engine_free(engine);
        return;
    }
    soh_session_set_features(sess, SOH_FEATURE_PERSONAL_LEARNING);

    auto record_explicit_choice = [&](const char *romaji) {
        SohResponse r{};
        for (const char *p = romaji; *p; ++p) {
            SohKeyEvent ev{SOH_KEY_CHAR, static_cast<uint32_t>(static_cast<unsigned char>(*p)), 0u};
            soh_session_handle_key(sess, &ev, &r);
        }
        SohKeyEvent sp{SOH_KEY_SPACE, 0u, 0u};
        soh_session_handle_key(sess, &sp, &r); /* start conversion */
        soh_session_handle_key(sess, &sp, &r); /* explicitly select 2nd candidate */
        SohKeyEvent ent{SOH_KEY_ENTER, 0u, 0u};
        soh_session_handle_key(sess, &ent, &r); /* commit -> records learning */
    };

    wchar_t tmp_dir[MAX_PATH] = {};
    GetTempPathW(MAX_PATH, tmp_dir);
    const std::wstring learn_w =
        std::wstring(tmp_dir) + L"soh-win-learner-drain-" + std::to_wstring(GetCurrentProcessId()) + L".sohlearn";
    const std::string learn_u8 = Utf16ToUtf8(
        std::u16string(reinterpret_cast<const char16_t *>(learn_w.c_str()), learn_w.size()));
    soh_learner_delete_file(reinterpret_cast<const uint8_t *>(learn_u8.data()), learn_u8.size());

    /* 1. Initial learn -> immediate Shutdown flushes without waiting for 1500 ms debounce. */
    {
        WinLearnerStore store;
        Check(store.Start(learn_u8, 1500u), "WinLearnerStore initial Start");
        soh_session_set_learner(sess, store.handle());
        record_explicit_choice("kanji");
        store.NotifyMaybeMutated();
        SohLearnerStats st{};
        Check(soh_learner_stats(store.handle(), &st) == SOH_STATUS_OK && st.unigram_count >= 1u,
              "WinLearnerStore recorded explicit kanji choice");
        soh_session_set_learner(sess, nullptr);
        store.Shutdown();
    }

    /* 2. H6 regression: reset_all (ClearAll) -> learn -> immediate Shutdown -> reload. */
    {
        WinLearnerStore store;
        Check(store.Start(learn_u8, 1500u), "WinLearnerStore reload before ClearAll");
        SohLearnerStats loaded_st{};
        Check(soh_learner_stats(store.handle(), &loaded_st) == SOH_STATUS_OK &&
                  loaded_st.unigram_count >= 1u,
              "WinLearnerStore loaded persisted choice");
        soh_session_set_learner(sess, store.handle());
        store.ClearAll();
        record_explicit_choice("kanji");
        store.NotifyMaybeMutated();
        soh_session_set_learner(sess, nullptr);
        store.Shutdown();
    }
    {
        SohLearner *reloaded = nullptr;
        SohLearnerStats st{};
        Check(soh_learner_open_file(SOH_ABI_VERSION,
                                    reinterpret_cast<const uint8_t *>(learn_u8.data()),
                                    learn_u8.size(),
                                    &reloaded) == SOH_STATUS_OK &&
                  reloaded != nullptr &&
                  soh_learner_stats(reloaded, &st) == SOH_STATUS_OK &&
                  st.unigram_count >= 1u,
              "WinLearnerStore ClearAll -> learn -> Shutdown preserves post-reset learning");
        if (reloaded) soh_learner_free(reloaded);
    }

    /* 3. M3 ForgetLast -> Shutdown -> reload reverts the learned entry. */
    {
        WinLearnerStore store;
        Check(store.Start(learn_u8, 1500u), "WinLearnerStore reload before ForgetLast");
        Check(store.ForgetLast(), "WinLearnerStore ForgetLast reverts last choice");
        store.Shutdown();
    }
    {
        SohLearner *reloaded = nullptr;
        SohLearnerStats st{};
        Check(soh_learner_open_file(SOH_ABI_VERSION,
                                    reinterpret_cast<const uint8_t *>(learn_u8.data()),
                                    learn_u8.size(),
                                    &reloaded) == SOH_STATUS_OK &&
                  reloaded != nullptr &&
                  soh_learner_stats(reloaded, &st) == SOH_STATUS_OK &&
                  st.unigram_count == 0u,
              "WinLearnerStore ForgetLast persisted empty unigram count");
        if (reloaded) soh_learner_free(reloaded);
    }

    /* 4. ClearAll with no subsequent learn -> Shutdown deletes backing file cleanly. */
    {
        WinLearnerStore store;
        Check(store.Start(learn_u8, 1500u), "WinLearnerStore reload before final ClearAll");
        store.ClearAll();
        store.Shutdown();
    }
    Check(!std::filesystem::exists(learn_w),
          "WinLearnerStore ClearAll -> Shutdown deletes .sohlearn file");

    soh_learner_delete_file(reinterpret_cast<const uint8_t *>(learn_u8.data()), learn_u8.size());
    soh_session_free(sess);
    soh_engine_free(engine);
}

void TestLiveNamedPipeServer(const std::wstring &server_exe,
                             const std::wstring &dict_w,
                             const std::wstring &lm_w) {
    if (!std::filesystem::is_regular_file(server_exe)) {
        Check(false, "soh-server.exe exists for IPC E2E test");
        return;
    }
    const std::wstring suffix = L"harness-" + std::to_wstring(GetCurrentProcessId());
    std::wstring cmd = L"\"" + server_exe + L"\" --headless --no-learner --pipe-suffix " + suffix;
    if (!dict_w.empty() && std::filesystem::is_regular_file(dict_w)) {
        cmd += L" --dict \"" + dict_w + L"\"";
    }
    if (!lm_w.empty() && std::filesystem::is_regular_file(lm_w)) {
        cmd += L" --lm \"" + lm_w + L"\"";
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    BOOL launched = CreateProcessW(server_exe.c_str(), cmd.data(), nullptr, nullptr, FALSE,
                                   CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    Check(launched != FALSE, "spawn soh-server.exe --headless");
    if (!launched) return;

    PipeClient client(BuildUserPipeName(suffix));
    IpcResponse hello{};
    bool connected = false;
    for (int i = 0; i < 60; ++i) {
        IpcRequest req{};
        req.op = IpcOp::Hello;
        if (client.Call(req, &hello, 200u) && hello.status == SOH_STATUS_OK) {
            connected = true;
            break;
        }
        Sleep(100);
    }
    Check(connected, "Named Pipe Hello handshake succeeds");
    Check(hello.server_abi == SOH_ABI_VERSION, "Named Pipe server reports ABI v6");

    /* Wait briefly for async LM thread if LM path was provided. */
    if (!lm_w.empty() && std::filesystem::is_regular_file(lm_w)) {
        for (int i = 0; i < 50 && hello.lm_loaded == 0u; ++i) {
            Sleep(100);
            IpcRequest req{};
            req.op = IpcOp::Hello;
            client.Call(req, &hello, 200u);
        }
        Check(hello.lm_loaded == 1u, "soh-server.exe loaded Soh-LM v2 asynchronously");
    }

    const uint64_t sid = 777u;
    IpcResponse resp{};
    for (const char *p = "nihongo"; *p; ++p) {
        IpcRequest k{};
        k.op = IpcOp::Key;
        k.session_id = sid;
        k.key_event = {SOH_KEY_CHAR, static_cast<uint32_t>(static_cast<unsigned char>(*p)), 0u};
        Check(client.Call(k, &resp, 500u) && resp.handled == 1u, "IPC type char");
    }
    Check(resp.state == SOH_STATE_COMPOSING &&
              resp.preedit_utf8 == "\xE3\x81\xAB\xE3\x81\xBB\xE3\x82\x93\xE3\x81\x94",
          "IPC composing preedit == にほんご");

    IpcRequest sp{};
    sp.op = IpcOp::Key;
    sp.session_id = sid;
    sp.key_event = {SOH_KEY_SPACE, 0u, 0u};
    Check(client.Call(sp, &resp, 1000u) && resp.state == SOH_STATE_CONVERTING,
          "IPC Space transitions to CONVERTING");
    Check(resp.preedit_utf8 == "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",
          "IPC converts にほんご -> 日本語");

    /* Stale candidate_list_id guard: click with wrong list_id must be ignored. */
    const uint64_t live_list_id = resp.candidate_list_id;
    Check(live_list_id != 0u, "IPC CONVERTING provides non-zero candidate_list_id");
    {
        IpcRequest stale{};
        stale.op = IpcOp::ChooseCandidate;
        stale.session_id = sid;
        stale.list_id = live_list_id + 999u;
        stale.u32_arg = 0u;
        IpcResponse stale_resp{};
        Check(client.Call(stale, &stale_resp, 500u) &&
                  stale_resp.handled == 0u &&
                  stale_resp.state == SOH_STATE_CONVERTING &&
                  stale_resp.commit_utf8.empty(),
              "IPC stale candidate_list_id click is ignored safely");

        IpcRequest valid{};
        valid.op = IpcOp::ChooseCandidate;
        valid.session_id = sid;
        valid.list_id = live_list_id;
        valid.u32_arg = 0u;
        IpcResponse valid_resp{};
        Check(client.Call(valid, &valid_resp, 500u) &&
                  valid_resp.handled == 1u &&
                  valid_resp.state == SOH_STATE_IDLE &&
                  valid_resp.commit_utf8 == "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",
              "IPC matching candidate_list_id click commits 日本語");
    }

    /* L2: PickDigit out of range falls through to soh_session_handle_key instead of swallowing. */
    {
        IpcResponse pr{};
        for (const char *p = "qxzqxz"; *p; ++p) {
            IpcRequest k{};
            k.op = IpcOp::Key;
            k.session_id = sid;
            k.key_event = {SOH_KEY_CHAR, static_cast<uint32_t>(static_cast<unsigned char>(*p)), 0u};
            client.Call(k, &pr, 500u);
        }
        IpcRequest conv{};
        conv.op = IpcOp::Key;
        conv.session_id = sid;
        conv.key_event = {SOH_KEY_SPACE, 0u, 0u};
        Check(client.Call(conv, &pr, 500u) && pr.state == SOH_STATE_CONVERTING && pr.candidate_count < 9u,
              "IPC PickDigit setup (qxzqxz has < 9 candidates)");

        IpcRequest pick9{};
        pick9.op = IpcOp::PickDigit;
        pick9.session_id = sid;
        pick9.u32_arg = 9u;
        pick9.key_event = {SOH_KEY_CHAR, static_cast<uint32_t>('9'), 0u};
        Check(client.Call(pick9, &pr, 500u) &&
                  pr.state == SOH_STATE_COMPOSING &&
                  pr.preedit_utf8 == "9" &&
                  !pr.commit_utf8.empty(),
              "IPC out-of-range PickDigit falls through to core key instead of swallowing");

        IpcRequest cancel{};
        cancel.op = IpcOp::Cancel;
        cancel.session_id = sid;
        client.Call(cancel, &pr, 500u);
    }

    /* H3: FocusChanged returns IDLE even if session was composing. */
    {
        IpcResponse fr{};
        for (const char *p = "nihongo"; *p; ++p) {
            IpcRequest k{};
            k.op = IpcOp::Key;
            k.session_id = sid;
            k.key_event = {SOH_KEY_CHAR, static_cast<uint32_t>(static_cast<unsigned char>(*p)), 0u};
            client.Call(k, &fr, 500u);
        }
        IpcRequest fc{};
        fc.op = IpcOp::FocusChanged;
        fc.session_id = sid;
        Check(client.Call(fc, &fr, 500u) && fr.status == SOH_STATUS_OK &&
                  fr.state == SOH_STATE_IDLE,
              "IPC FocusChanged cleanly transitions to IDLE");
    }

    /* Live IPC left-context + Soh-LM v2 + 5-layer secure-field cutoff & C4/H3 regressions. */
    if (!dict_w.empty() && !lm_w.empty() && hello.lm_loaded == 1u) {
        auto type_and_convert = [&](const char *romaji,
                                    const char *ctx_u8,
                                    uint64_t scope,
                                    bool set_secure_flag = false,
                                    bool secure_val = false,
                                    bool commit_after = false) {
            IpcResponse r{};
            for (const char *p = romaji; *p; ++p) {
                IpcRequest k{};
                k.op = IpcOp::Key;
                k.session_id = sid;
                k.has_secure = set_secure_flag;
                k.secure = secure_val;
                k.key_event = {SOH_KEY_CHAR, static_cast<uint32_t>(static_cast<unsigned char>(*p)), 0u};
                client.Call(k, &r, 500u);
            }
            IpcRequest conv{};
            conv.op = IpcOp::Key;
            conv.session_id = sid;
            conv.has_secure = set_secure_flag;
            conv.secure = secure_val;
            conv.key_event = {SOH_KEY_SPACE, 0u, 0u};
            if (ctx_u8 && *ctx_u8) {
                conv.has_context = true;
                conv.scope_id = scope;
                conv.context_utf8 = ctx_u8;
            }
            client.Call(conv, &r, 1500u);
            std::string pre = r.preedit_utf8;
            IpcRequest end_req{};
            end_req.op = commit_after ? IpcOp::Commit : IpcOp::Cancel;
            end_req.session_id = sid;
            client.Call(end_req, &r, 500u);
            return pre;
        };

        const std::string expected_shiyou =
            "\xE3\x81\xA8\xE5\x90\x8C\xE3\x81\x98\xE3\x81\xAB\xE3\x81\x97\xE3\x82\x88\xE3\x81\x86";
        const char *kb_ctx =
            "\xE3\x82\xAD\xE3\x83\xBC\xE3\x83\x9C\xE3\x83\xBC\xE3\x83\x89\xE3\x81\xA7"
            "\xE6\x96\x87\xE5\xAD\x97\xE3\x82\x92\xE6\x89\x93\xE3\x81\xA4\xE7\xB7\xB4\xE7\xBF\x92";
        const std::string utteiru_hit = "\xE6\x89\x93\xE3\x81\xA3\xE3\x81\xA6\xE3\x81\x84\xE3\x82\x8B";
        const std::string utteiru_sell = "\xE5\xA3\xB2\xE3\x81\xA3\xE3\x81\xA6\xE3\x81\x84\xE3\x82\x8B";

        Check(type_and_convert("toonajinishiyou", "Skeet", 1u) == expected_shiyou,
              "IPC left-context + Soh-LM v2: Skeet + toonajinishiyou -> と同じにしよう");
        Check(type_and_convert("utteiru", kb_ctx, 2u) == utteiru_hit,
              "IPC left-context promotes 打っている before SetSecure(1)");

        /* Enter secure mode -> LM/context/adaptation detached; context must be ignored. */
        IpcRequest sec_on{};
        sec_on.op = IpcOp::SetSecure;
        sec_on.session_id = sid;
        sec_on.u32_arg = 1u;
        Check(client.Call(sec_on, &resp, 500u) && resp.status == SOH_STATUS_OK,
              "IPC SetSecure(1) succeeds");
        Check(type_and_convert("utteiru", kb_ctx, 3u) == utteiru_sell,
              "IPC secure mode blocks left-context & LM (utteiru -> baseline 売っている)");

        /* Exit secure mode -> LM + left context restore cleanly. */
        IpcRequest sec_off{};
        sec_off.op = IpcOp::SetSecure;
        sec_off.session_id = sid;
        sec_off.u32_arg = 0u;
        Check(client.Call(sec_off, &resp, 500u) && resp.status == SOH_STATUS_OK,
              "IPC SetSecure(0) restores normal mode");
        Check(type_and_convert("utteiru", kb_ctx, 4u) == utteiru_hit,
              "IPC post-secure restore: left-context promotes 打っている again");
        Check(type_and_convert("toonajinishiyou", "Skeet", 5u) == expected_shiyou,
              "IPC post-secure restore: Skeet + toonajinishiyou -> と同じにしよう");

        /* C4 regression: Key(has_secure=true, secure=true) -> Key(has_secure=true, secure=false)
         * WITHOUT calling SetSecure(0) must immediately unlatch and restore LM + context! */
        Check(type_and_convert("utteiru", kb_ctx, 6u, /*set_secure_flag=*/true, /*secure_val=*/true) ==
                  utteiru_sell,
              "C4: Key(secure=true) enforces 5-layer cutoff (utteiru -> 売っている)");
        Check(type_and_convert("utteiru", kb_ctx, 7u, /*set_secure_flag=*/true, /*secure_val=*/false) ==
                  utteiru_hit,
              "C4: Key(secure=false) immediately unlatches without SetSecure(0) (utteiru -> 打っている)");
        Check(type_and_convert("toonajinishiyou", "Skeet", 8u, /*set_secure_flag=*/true,
                               /*secure_val=*/false) == expected_shiyou,
              "C4: Key(secure=false) restores LM rerank (Skeet + toonajinishiyou -> と同じにしよう)");

        /* H3 regression A: FocusChanged clears WorkContext across focus switches. */
        const char *shiyou_ctx = "\xE4\xBD\xBF\xE7\x94\xA8";
        const std::string shiyou_use =
            "\xE4\xBD\xBF\xE7\x94\xA8\xE3\x82\x92\xE7\xA2\xBA\xE8\xAA\x8D\xE3\x81\x99\xE3\x82\x8B";
        const std::string shiyou_spec =
            "\xE4\xBB\x95\xE6\xA7\x98\xE3\x82\x92\xE7\xA2\xBA\xE8\xAA\x8D\xE3\x81\x99\xE3\x82\x8B";
        Check(type_and_convert("shiyouwokakuninnsuru", shiyou_ctx, 9u, true, false,
                               /*commit_after=*/true) == shiyou_use,
              "H3 setup: WorkContext populated with 使用 promotes 使用を確認する");
        {
            IpcRequest fc{};
            fc.op = IpcOp::FocusChanged;
            fc.session_id = sid;
            Check(client.Call(fc, &resp, 500u) && resp.status == SOH_STATUS_OK,
                  "H3: FocusChanged after WorkContext commit succeeds");
        }
        Check(type_and_convert("shiyouwokakuninnsuru", nullptr, 10u, true, false) == shiyou_spec,
              "H3: FocusChanged clears WorkContext (shiyouwokakuninnsuru -> 仕様を確認する)");

        /* H3 regression B: FocusChanged clears recent_committed across focus switches
         * while preserving Hiragana input mode. */
        {
            const std::string shuukan_week = "\xE9\x80\xB1\xE9\x96\x93";
            const std::string shuukan_habit = "\xE7\xBF\x92\xE6\x85\xA3";
            auto feed_direct_digit_2 = [&]() {
                IpcRequest set_direct{};
                set_direct.op = IpcOp::SetMode;
                set_direct.session_id = sid;
                set_direct.u32_arg = SOH_INPUT_MODE_DIRECT;
                set_direct.has_secure = true;
                set_direct.secure = false;
                client.Call(set_direct, &resp, 500u);

                IpcRequest k{};
                k.op = IpcOp::Key;
                k.session_id = sid;
                k.has_secure = true;
                k.secure = false;
                k.key_event = {SOH_KEY_CHAR, static_cast<uint32_t>('2'), 0u};
                client.Call(k, &resp, 500u);

                IpcRequest set_hira{};
                set_hira.op = IpcOp::SetMode;
                set_hira.session_id = sid;
                set_hira.u32_arg = SOH_INPUT_MODE_HIRAGANA;
                set_hira.has_secure = true;
                set_hira.secure = false;
                client.Call(set_hira, &resp, 500u);
            };

            /* Positive control: Direct '2' populates recent_committed -> 週間. */
            feed_direct_digit_2();
            Check(type_and_convert("shuukan", nullptr, 11u, true, false) == shuukan_week,
                  "H3 setup: Direct '2' recent_committed promotes 週間 before FocusChanged");

            /* FocusChanged clears recent_committed='2' -> baseline 習慣. */
            feed_direct_digit_2();
            IpcRequest fc{};
            fc.op = IpcOp::FocusChanged;
            fc.session_id = sid;
            Check(client.Call(fc, &resp, 500u) && resp.status == SOH_STATUS_OK,
                  "H3: FocusChanged after recent_committed succeeds");
            Check(type_and_convert("shuukan", nullptr, 12u, true, false) == shuukan_habit,
                  "H3: FocusChanged clears recent_committed across focus switches (shuukan -> 習慣)");
        }
    }

    /* M4: Client connecting with SECURITY_ANONYMOUS must be rejected by same-user SID check. */
    {
        const std::wstring pname = BuildUserPipeName(suffix);
        HANDLE anon = CreateFileW(
            pname.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_ANONYMOUS,
            nullptr);
        if (anon != INVALID_HANDLE_VALUE) {
            IpcRequest h{};
            h.op = IpcOp::Hello;
            std::vector<uint8_t> frame;
            std::vector<uint8_t> reply;
            const bool encoded = EncodeIpcRequest(h, &frame);
            const bool wrote = encoded && WriteFramedMessageOverlapped(anon, frame, 500u);
            const bool got_reply = wrote && ReadFramedMessageOverlapped(anon, &reply, 500u);
            Check(!got_reply, "M4: SECURITY_ANONYMOUS Named Pipe client is rejected by SID check");
            CloseHandle(anon);
        } else {
            Check(true, "M4: SECURITY_ANONYMOUS Named Pipe client blocked at connect");
        }
    }

    /* ToggleMode HIRAGANA -> DIRECT -> HIRAGANA. */
    IpcRequest tog{};
    tog.op = IpcOp::ToggleMode;
    tog.session_id = sid;
    Check(client.Call(tog, &resp, 500u) && resp.input_mode == SOH_INPUT_MODE_DIRECT,
          "IPC ToggleMode -> DIRECT");
    Check(client.Call(tog, &resp, 500u) && resp.input_mode == SOH_INPUT_MODE_HIRAGANA,
          "IPC ToggleMode -> HIRAGANA");

    /* Non-launching fail-open client against nonexistent pipe must not spawn or block. */
    {
        PipeClient missing(BuildUserPipeName(L"nonexistent-no-launch-" + std::to_wstring(GetCurrentProcessId())));
        IpcRequest h{};
        h.op = IpcOp::Hello;
        IpcResponse hr{};
        const ULONGLONG t0 = GetTickCount64();
        const bool ok = missing.Call(h, &hr, 80u, /*allow_launch=*/false);
        const ULONGLONG dt = GetTickCount64() - t0;
        Check(!ok && !missing.is_connected() && dt < 500u,
              "PipeClient allow_launch=false fails open quickly without connecting");
    }

    /* Open a SECOND idle client connection and keep it open across Shutdown to prove
     * overlapped server I/O cancels cleanly and joins all worker threads without hanging. */
    PipeClient idle_client(BuildUserPipeName(suffix));
    {
        IpcRequest h{};
        h.op = IpcOp::Hello;
        IpcResponse hr{};
        Check(idle_client.Call(h, &hr, 500u) && hr.status == SOH_STATUS_OK && idle_client.is_connected(),
              "second idle client connects before Shutdown");
    }

    /* Clean Shutdown while idle_client remains connected. */
    IpcRequest sd{};
    sd.op = IpcOp::Shutdown;
    Check(client.Call(sd, &resp, 500u) && resp.status == SOH_STATUS_OK,
          "IPC Shutdown receives clean ACK");
    client.Close();

    DWORD wait_rc = WaitForSingleObject(pi.hProcess, 5000u);
    idle_client.Close();
    Check(wait_rc == WAIT_OBJECT_0, "soh-server.exe exits cleanly on Shutdown with idle client open");
    if (wait_rc != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 1u);
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
}

void TestTsfComDll(const std::wstring &dll_path) {
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    HMODULE mod = LoadLibraryW(dll_path.c_str());
    Check(mod != nullptr, "LoadLibraryW(soh_tsf.dll)");
    if (!mod) {
        CoUninitialize();
        return;
    }

    using DllGetClassObjectFn = HRESULT(STDAPICALLTYPE *)(REFCLSID, REFIID, void **);
    using DllCanUnloadNowFn = HRESULT(STDAPICALLTYPE *)();
    auto get_co = reinterpret_cast<DllGetClassObjectFn>(GetProcAddress(mod, "DllGetClassObject"));
    auto can_unload = reinterpret_cast<DllCanUnloadNowFn>(GetProcAddress(mod, "DllCanUnloadNow"));
    Check(get_co != nullptr && can_unload != nullptr, "soh_tsf.dll exports COM entrypoints");

    if (get_co && can_unload) {
        IClassFactory *cf = nullptr;
        HRESULT hr = get_co(CLSID_SohTextService, IID_IClassFactory, reinterpret_cast<void **>(&cf));
        Check(SUCCEEDED(hr) && cf != nullptr, "DllGetClassObject(CLSID_SohTextService)");
        if (cf) {
            ITfTextInputProcessorEx *tip = nullptr;
            hr = cf->CreateInstance(nullptr, IID_ITfTextInputProcessorEx,
                                    reinterpret_cast<void **>(&tip));
            Check(SUCCEEDED(hr) && tip != nullptr, "IClassFactory creates ITfTextInputProcessorEx");
            if (tip) {
                ITfDisplayAttributeProvider *dap = nullptr;
                hr = tip->QueryInterface(IID_ITfDisplayAttributeProvider,
                                         reinterpret_cast<void **>(&dap));
                Check(SUCCEEDED(hr) && dap != nullptr, "QI ITfDisplayAttributeProvider");
                if (dap) {
                    IEnumTfDisplayAttributeInfo *en = nullptr;
                    Check(SUCCEEDED(dap->EnumDisplayAttributeInfo(&en)) && en != nullptr,
                          "EnumDisplayAttributeInfo");
                    if (en) {
                        ITfDisplayAttributeInfo *items[4] = {};
                        ULONG fetched = 0;
                        en->Next(4, items, &fetched);
                        Check(fetched == 3u, "3 Soh display attribute styles enumerated");
                        for (ULONG i = 0; i < fetched; ++i) items[i]->Release();
                        en->Release();
                    }
                    dap->Release();
                }
                tip->Release();
            }
            cf->Release();
        }
        Check(can_unload() == S_OK, "DllCanUnloadNow() == S_OK after release (0 leaks)");
    }

    FreeLibrary(mod);
    CoUninitialize();
}

} /* namespace */

int wmain(int argc, wchar_t **argv) {
    std::wstring bin_dir = L".";
    std::wstring dict_w;
    std::wstring lm_w;
    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--bin-dir" && i + 1 < argc) bin_dir = argv[++i];
        else if (a == L"--dict" && i + 1 < argc) dict_w = argv[++i];
        else if (a == L"--lm" && i + 1 < argc) lm_w = argv[++i];
    }

    std::string dict_u8 = Utf16ToUtf8(
        std::u16string(reinterpret_cast<const char16_t *>(dict_w.c_str()), dict_w.size()));
    std::string lm_u8 = Utf16ToUtf8(
        std::u16string(reinterpret_cast<const char16_t *>(lm_w.c_str()), lm_w.size()));

    TestPureLogic();
    TestDirectCoreAndLearner(dict_u8, lm_u8);
    TestWinLearnerShutdownDrain(dict_u8);
    TestLiveNamedPipeServer(bin_dir + L"\\soh-server.exe", dict_w, lm_w);
    TestTsfComDll(bin_dir + L"\\soh_tsf.dll");

    std::printf("Soh Windows host harness: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
