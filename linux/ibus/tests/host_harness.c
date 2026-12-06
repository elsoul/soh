/*
 * host_harness.c — Headless C11 test harness for the Linux IBus host logic,
 * background debounced M4 learner store, and C ABI v6 core integration.
 *
 * Runs without X11, Wayland, GNOME, or an active ibus-daemon (compiles on both
 * Linux and macOS against target/release/libsoh_ffi.a).
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "soh_core.h"
#include "soh_ibus_learner.h"
#include "soh_ibus_logic.h"

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        g_checks += 1;                                                        \
        if (!(cond)) {                                                        \
            g_failures += 1;                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
    } while (0)

static bool soh_str_eq(SohStr s, const char *lit) {
    size_t n = strlen(lit);
    if (s.len_bytes != n) {
        return false;
    }
    if (n == 0u) {
        return true;
    }
    return s.ptr != NULL && memcmp(s.ptr, lit, n) == 0;
}

static void type_ascii(SohSession *session, const char *ascii, SohResponse *last) {
    for (size_t i = 0u; ascii[i] != '\0'; ++i) {
        SohKeyEvent ev = {SOH_KEY_CHAR, (uint32_t)(unsigned char)ascii[i], 0u};
        int32_t st = soh_session_handle_key(session, &ev, last);
        CHECK(st == SOH_STATUS_OK, "type_ascii handle_key OK");
    }
}

static void test_key_classification(void) {
    /* Release events are always ignored. */
    SohIBusAction rel = soh_ibus_classify_key(
        'a', SOH_IBUS_RELEASE_MASK, 'a', SOH_STATE_IDLE, false);
    CHECK(rel.kind == SOH_ACTION_IGNORE, "key release ignored");

    /* Bare modifiers must never be passed as SOH_KEY_OTHER. */
    CHECK(soh_ibus_is_modifier_keyval(0xffe1u), "Shift_L is modifier");
    CHECK(soh_ibus_is_modifier_keyval(0xffe3u), "Control_L is modifier");
    CHECK(soh_ibus_is_modifier_keyval(0xffe9u), "Alt_L is modifier");
    CHECK(soh_ibus_is_modifier_keyval(0xffebu), "Super_L is modifier");
    CHECK(soh_ibus_is_modifier_keyval(0xffe5u), "Caps_Lock is modifier");
    SohIBusAction mod_ctrl = soh_ibus_classify_key(
        0xffe3u, SOH_IBUS_CONTROL_MASK, 0u, SOH_STATE_COMPOSING, false);
    CHECK(mod_ctrl.kind == SOH_ACTION_IGNORE, "bare Control_L ignored while composing");

    /* JIS mode toggle keys. */
    SohIBusAction zk = soh_ibus_classify_key(
        SOH_XKB_Zenkaku_Hankaku, 0u, 0u, SOH_STATE_IDLE, false);
    CHECK(zk.kind == SOH_ACTION_TOGGLE_MODE, "Zenkaku_Hankaku toggles mode");
    SohIBusAction eisu = soh_ibus_classify_key(
        SOH_XKB_Eisu_toggle, 0u, 0u, SOH_STATE_COMPOSING, false);
    CHECK(eisu.kind == SOH_ACTION_TOGGLE_MODE, "Eisu_toggle toggles mode");
    SohIBusAction hk = soh_ibus_classify_key(
        SOH_XKB_Hiragana_Katakana, 0u, 0u, SOH_STATE_IDLE, false);
    CHECK(hk.kind == SOH_ACTION_SET_HIRAGANA, "Hiragana_Katakana sets hiragana");

    /* Henkan while idle vs composing; Muhenkan sets Direct across all states
     * (commits active composition/conversion and switches to English, matching macOS 英数). */
    SohIBusAction henkan_idle = soh_ibus_classify_key(
        SOH_XKB_Henkan, 0u, 0u, SOH_STATE_IDLE, false);
    CHECK(henkan_idle.kind == SOH_ACTION_SET_HIRAGANA, "Henkan idle sets hiragana");
    SohIBusAction henkan_comp = soh_ibus_classify_key(
        SOH_XKB_Henkan, 0u, 0u, SOH_STATE_COMPOSING, false);
    CHECK(henkan_comp.kind == SOH_ACTION_CORE_KEY &&
              henkan_comp.key_event.kind == SOH_KEY_SPACE,
          "Henkan composing maps to Space");
    SohIBusAction muhenkan_idle = soh_ibus_classify_key(
        SOH_XKB_Muhenkan, 0u, 0u, SOH_STATE_IDLE, false);
    CHECK(muhenkan_idle.kind == SOH_ACTION_SET_DIRECT, "Muhenkan idle sets direct");
    SohIBusAction muhenkan_comp = soh_ibus_classify_key(
        SOH_XKB_Muhenkan, 0u, 0u, SOH_STATE_COMPOSING, false);
    CHECK(muhenkan_comp.kind == SOH_ACTION_SET_DIRECT, "Muhenkan composing sets direct");
    SohIBusAction muhenkan_conv = soh_ibus_classify_key(
        SOH_XKB_Muhenkan, 0u, 0u, SOH_STATE_CONVERTING, true);
    CHECK(muhenkan_conv.kind == SOH_ACTION_SET_DIRECT, "Muhenkan converting sets direct");

    /* F6..F10 map to Ctrl+J/K/;/L/: only when composing or converting. */
    SohIBusAction f7_idle = soh_ibus_classify_key(
        SOH_XKB_F7, 0u, 0u, SOH_STATE_IDLE, false);
    CHECK(f7_idle.kind == SOH_ACTION_CORE_KEY &&
              f7_idle.key_event.kind == SOH_KEY_OTHER,
          "F7 idle is SOH_KEY_OTHER (passes through)");
    SohIBusAction f7_comp = soh_ibus_classify_key(
        SOH_XKB_F7, 0u, 0u, SOH_STATE_COMPOSING, false);
    CHECK(f7_comp.kind == SOH_ACTION_CORE_KEY &&
              f7_comp.key_event.kind == SOH_KEY_CHAR &&
              f7_comp.key_event.codepoint == (uint32_t)'k' &&
              f7_comp.key_event.modifiers == SOH_MOD_CONTROL,
          "F7 composing maps to Ctrl+K (katakana)");
    CHECK(soh_ibus_triggers_conversion(SOH_STATE_COMPOSING, &f7_comp.key_event),
          "F7/Ctrl+K while composing triggers conversion");

    /* Number pick 1..9 only while candidates are visible without Ctrl/Alt/Super. */
    SohIBusAction dig_hidden = soh_ibus_classify_key(
        '2', 0u, '2', SOH_STATE_CONVERTING, false);
    CHECK(dig_hidden.kind == SOH_ACTION_CORE_KEY &&
              dig_hidden.key_event.kind == SOH_KEY_CHAR &&
              dig_hidden.key_event.codepoint == (uint32_t)'2',
          "digit when lookup hidden goes to core");
    SohIBusAction dig_vis = soh_ibus_classify_key(
        '2', 0u, '2', SOH_STATE_CONVERTING, true);
    CHECK(dig_vis.kind == SOH_ACTION_PICK_DIGIT && dig_vis.digit == 2u,
          "digit when lookup visible picks candidate 2");
    SohIBusAction kp_vis = soh_ibus_classify_key(
        SOH_XKB_KP_0 + 5u, 0u, '5', SOH_STATE_CONVERTING, true);
    CHECK(kp_vis.kind == SOH_ACTION_PICK_DIGIT && kp_vis.digit == 5u,
          "keypad 5 when lookup visible picks candidate 5");
    SohIBusAction dig_ctrl = soh_ibus_classify_key(
        '2', SOH_IBUS_CONTROL_MASK, '2', SOH_STATE_CONVERTING, true);
    CHECK(dig_ctrl.kind == SOH_ACTION_CORE_KEY &&
              (dig_ctrl.key_event.modifiers & SOH_MOD_CONTROL) != 0u,
          "Ctrl+2 is not a candidate pick");

    /* Page Up / Page Down navigation. */
    SohIBusAction pgdn = soh_ibus_classify_key(
        SOH_XKB_Page_Down, 0u, 0u, SOH_STATE_CONVERTING, true);
    CHECK(pgdn.kind == SOH_ACTION_PAGE_DOWN, "Page_Down pages candidates");
    CHECK(soh_ibus_page_step(0u, 20u, 9u, true) == 9u, "page step forward 0->9");
    CHECK(soh_ibus_page_step(18u, 20u, 9u, true) == 0u, "page step wrap 18->0");
    CHECK(soh_ibus_page_step(0u, 20u, 9u, false) == 18u, "page step back wrap 0->18");

    uint32_t idx = 999u;
    CHECK(soh_ibus_page_digit_index(10u, 20u, 9u, 3u, &idx) && idx == 11u,
          "page 2 digit 3 -> index 11");
    CHECK(!soh_ibus_page_digit_index(18u, 20u, 9u, 3u, &idx),
          "page 3 digit 3 out of range for count 20");
}

static void test_utf16_and_surrounding_slicing(void) {
    /* 𠮷野家: U+20BB7 (4 UTF-8 bytes, 2 UTF-16 units) + 野 (3B, 1) + 家 (3B, 1). */
    const char *yoshinoya = "\xf0\xa0\xae\xb7\xe9\x87\x8e\xe5\xae\xb6";
    size_t y_len = strlen(yoshinoya);
    CHECK(y_len == 10u, "𠮷野家 is 10 UTF-8 bytes");
    CHECK(soh_utf8_char_count((const uint8_t *)yoshinoya, y_len) == 3u,
          "𠮷野家 is 3 Unicode chars");
    CHECK(soh_utf16_offset_to_char_index((const uint8_t *)yoshinoya, y_len, 0u) == 0u,
          "𠮷野家 utf16 0 -> char 0");
    CHECK(soh_utf16_offset_to_char_index((const uint8_t *)yoshinoya, y_len, 2u) == 1u,
          "𠮷野家 utf16 2 -> char 1");
    CHECK(soh_utf16_offset_to_char_index((const uint8_t *)yoshinoya, y_len, 3u) == 2u,
          "𠮷野家 utf16 3 -> char 2");
    CHECK(soh_utf16_offset_to_char_index((const uint8_t *)yoshinoya, y_len, 4u) == 3u,
          "𠮷野家 utf16 4 -> char 3");
    CHECK(soh_utf16_offset_to_char_index((const uint8_t *)yoshinoya, y_len, 99u) == 3u,
          "𠮷野家 utf16 out-of-range clamps to 3");

    /* Surrounding text left-context slicing strictly before min(cursor, anchor). */
    const char *sur = "新しい論文をここから続ける";
    const uint8_t *ptr = NULL;
    size_t slen = 0u;
    /* "新しい論文を" is 6 Unicode characters (18 UTF-8 bytes). */
    soh_ibus_slice_left_context((const uint8_t *)sur, strlen(sur), 6u, 9u, 1024u, &ptr, &slen);
    CHECK(ptr != NULL && slen == 18u && memcmp(ptr, "新しい論文を", 18u) == 0,
          "left context uses min(cursor, anchor) = 6 chars");

    /* Anchor before cursor still picks min(cursor, anchor). */
    soh_ibus_slice_left_context((const uint8_t *)sur, strlen(sur), 9u, 6u, 1024u, &ptr, &slen);
    CHECK(ptr != NULL && slen == 18u && memcmp(ptr, "新しい論文を", 18u) == 0,
          "left context handles anchor < cursor");

    /* Caret at 0 returns empty slice. */
    soh_ibus_slice_left_context((const uint8_t *)sur, strlen(sur), 0u, 0u, 1024u, &ptr, &slen);
    CHECK(ptr == NULL && slen == 0u, "caret at 0 yields empty context");

    /* Truncation lands strictly on a valid UTF-8 leading byte (never 10xxxxxx). */
    soh_ibus_slice_left_context((const uint8_t *)sur, strlen(sur), 6u, 6u, 10u, &ptr, &slen);
    CHECK(ptr != NULL && slen == 9u && (ptr[0] & 0xc0u) != 0x80u &&
              memcmp(ptr, "論文を", 9u) == 0,
          "max_bytes=10 truncates cleanly to valid UTF-8 boundary (論文を)");
}

static void test_focus_and_secure_content_lifecycle(void) {
    /* C1 regression: exact IBus enum values (URL=5, EMAIL=6, INHIBIT_OSK=1<<7
     * must NOT be treated as secure; PASSWORD=8, PIN=9, PRIVATE=1<<11,
     * HIDDEN_TEXT=1<<12 MUST be treated as secure). */
    CHECK(SOH_IBUS_PURPOSE_PASSWORD == 8u, "SOH_IBUS_PURPOSE_PASSWORD == 8");
    CHECK(SOH_IBUS_PURPOSE_PIN == 9u, "SOH_IBUS_PURPOSE_PIN == 9");
    CHECK(SOH_IBUS_HINT_PRIVATE == (1u << 11), "SOH_IBUS_HINT_PRIVATE == 1<<11");
    CHECK(SOH_IBUS_HINT_HIDDEN_TEXT == (1u << 12), "SOH_IBUS_HINT_HIDDEN_TEXT == 1<<12");

    CHECK(!soh_ibus_is_secure_content(0u, 0u), "FREE_FORM without secure hints is not secure");
    CHECK(!soh_ibus_is_secure_content(5u, 0u), "PURPOSE_URL (5) is not secure");
    CHECK(!soh_ibus_is_secure_content(6u, 0u), "PURPOSE_EMAIL (6) is not secure");
    CHECK(!soh_ibus_is_secure_content(0u, (1u << 7)), "HINT_INHIBIT_OSK (1<<7) is not secure");
    CHECK(!soh_ibus_is_secure_content(5u, (1u << 7)), "URL + INHIBIT_OSK is not secure");

    CHECK(soh_ibus_is_secure_content(8u, 0u), "PURPOSE_PASSWORD (8) is secure");
    CHECK(soh_ibus_is_secure_content(9u, 0u), "PURPOSE_PIN (9) is secure");
    CHECK(soh_ibus_is_secure_content(0u, (1u << 11)), "HINT_PRIVATE (1<<11) is secure");
    CHECK(soh_ibus_is_secure_content(0u, (1u << 12)), "HINT_HIDDEN_TEXT (1<<12) is secure");
    CHECK(soh_ibus_is_secure_content(SOH_IBUS_PURPOSE_PASSWORD, 0u), "PASSWORD constant is secure");
    CHECK(soh_ibus_is_secure_content(SOH_IBUS_PURPOSE_PIN, 0u), "PIN constant is secure");
    CHECK(soh_ibus_is_secure_content(0u, SOH_IBUS_HINT_PRIVATE), "PRIVATE hint constant is secure");
    CHECK(soh_ibus_is_secure_content(0u, SOH_IBUS_HINT_HIDDEN_TEXT), "HIDDEN_TEXT hint constant is secure");
    CHECK(soh_ibus_is_secure_content(5u, (1u << 11)), "URL + PRIVATE hint is secure");
    CHECK(soh_ibus_is_secure_content(6u, (1u << 12)), "EMAIL + HIDDEN_TEXT hint is secure");

    /* C2 + H1 regression: pure SohIBusFocusState lifecycle transitions. */
    SohIBusFocusState fs;
    soh_ibus_focus_state_init(&fs);
    CHECK(!fs.secure_field && !fs.client_supports_surrounding,
          "focus state initializes non-secure and without surrounding");

    /* 1. set_content_type(PASSWORD) -> focus_out -> focus_in (no set_content_type)
     *    => secure_field == false (no sticky password lockout). */
    CHECK(soh_ibus_focus_state_on_set_content_type(&fs, SOH_IBUS_PURPOSE_PASSWORD, 0u),
          "entering PASSWORD reports change");
    CHECK(!soh_ibus_focus_state_on_set_content_type(&fs, SOH_IBUS_PURPOSE_PASSWORD, 0u),
          "duplicate PASSWORD reports no change");
    CHECK(fs.secure_field, "PASSWORD sets secure_field");
    soh_ibus_focus_state_on_focus_out(&fs);
    CHECK(!fs.secure_field, "focus_out clears secure_field");
    soh_ibus_focus_state_on_focus_in(&fs);
    CHECK(!fs.secure_field, "focus_in without set_content_type stays non-secure");

    /* 2. focus_out -> set_content_type(PASSWORD) -> focus_in (Wayland text-input-v3
     *    pre-focus delivery) => secure_field == true. */
    soh_ibus_focus_state_on_focus_out(&fs);
    CHECK(soh_ibus_focus_state_on_set_content_type(&fs, SOH_IBUS_PURPOSE_PASSWORD, 0u),
          "pre-focus PASSWORD reports change");
    soh_ibus_focus_state_on_focus_in(&fs);
    CHECK(fs.secure_field, "focus_in preserves pre-focus PASSWORD secure_field");

    /* Same pre-focus delivery with HIDDEN_TEXT hint. */
    soh_ibus_focus_state_on_focus_out(&fs);
    CHECK(soh_ibus_focus_state_on_set_content_type(&fs, 0u, SOH_IBUS_HINT_HIDDEN_TEXT),
          "pre-focus HIDDEN_TEXT reports change");
    soh_ibus_focus_state_on_focus_in(&fs);
    CHECK(fs.secure_field, "focus_in preserves pre-focus HIDDEN_TEXT secure_field");

    /* 3. set_content_type(PASSWORD) -> disable -> enable => secure_field == false. */
    soh_ibus_focus_state_on_focus_out(&fs);
    (void)soh_ibus_focus_state_on_set_content_type(&fs, SOH_IBUS_PURPOSE_PASSWORD, 0u);
    CHECK(fs.secure_field, "PASSWORD active before disable");
    soh_ibus_focus_state_on_disable(&fs);
    CHECK(!fs.secure_field, "disable clears secure_field");
    soh_ibus_focus_state_on_enable(&fs);
    CHECK(!fs.secure_field, "enable after disable stays non-secure");

    /* 4. Window A (set_surrounding_text) -> focus_out -> Window B (no set_surrounding_text)
     *    => client_supports_surrounding == false (no cross-window cached leak). */
    soh_ibus_focus_state_on_set_surrounding_text(&fs, true);
    CHECK(fs.client_supports_surrounding, "Window A advertises surrounding text");
    soh_ibus_focus_state_on_focus_out(&fs);
    CHECK(!fs.client_supports_surrounding, "focus_out clears client_supports_surrounding");
    soh_ibus_focus_state_on_focus_in(&fs);
    CHECK(!fs.client_supports_surrounding,
          "Window B without set_surrounding_text has client_supports_surrounding == false");

    /* Also verify disable clears client_supports_surrounding and pre-focus surrounding survives. */
    soh_ibus_focus_state_on_set_surrounding_text(&fs, true);
    soh_ibus_focus_state_on_disable(&fs);
    soh_ibus_focus_state_on_enable(&fs);
    CHECK(!fs.client_supports_surrounding, "disable clears client_supports_surrounding");

    soh_ibus_focus_state_on_focus_out(&fs);
    soh_ibus_focus_state_on_set_surrounding_text(&fs, true);
    soh_ibus_focus_state_on_focus_in(&fs);
    CHECK(fs.client_supports_surrounding, "focus_in preserves pre-focus surrounding capability");
}

static void learn_kanji_alt(SohSession *session, SohLearnerStore *store) {
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    type_ascii(session, "kanji", &resp);
    SohKeyEvent sp = {SOH_KEY_SPACE, 0u, 0u};
    CHECK(soh_session_handle_key(session, &sp, &resp) == SOH_STATUS_OK,
          "Space converts kanji");
    CHECK(soh_str_eq(resp.preedit, "漢字"), "baseline kanji -> 漢字");

    uint64_t kanji_alt_id = 0u;
    for (uint32_t i = 0u; i < resp.candidate_count; ++i) {
        SohCandidate cand;
        if (soh_session_candidate(session, i, &cand) == SOH_STATUS_OK &&
            soh_str_eq(cand.text, "幹事")) {
            kanji_alt_id = cand.id;
            break;
        }
    }
    CHECK(kanji_alt_id != 0u, "幹事 present in builtin candidates");
    CHECK(soh_session_choose_candidate(session, resp.candidate_list_id, kanji_alt_id, &resp) ==
              SOH_STATUS_OK,
          "choose 幹事 succeeds");
    CHECK(soh_str_eq(resp.commit, "幹事"), "choosing single segment commits 幹事");
    soh_learner_store_note_mutation(store);
}

static void test_learner_reset_then_learn_shutdown(SohEngine *engine) {
    /* H6 regression: reset_all -> immediate learn -> immediate shutdown_and_free
     * must drain pending_delete AND then persist the post-reset learned entry. */
    char tmp_dir[] = "/tmp/soh-linux-reset-learn-XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL, "mkdtemp for H6 test succeeds");
    char learn_path[512];
    snprintf(learn_path, sizeof(learn_path), "%s/learning.sohlearn", tmp_dir);

    /* Seed a persisted learning file first (long debounce so only shutdown flushes). */
    SohLearnerStore *s_seed = soh_learner_store_new(learn_path, 5000u);
    CHECK(s_seed != NULL, "H6 seed store opens");
    SohSession *sess_seed = NULL;
    CHECK(soh_session_new(engine, &sess_seed) == SOH_STATUS_OK, "H6 seed session created");
    CHECK(soh_session_set_features(sess_seed, SOH_IBUS_FEATURES_ALL) == SOH_STATUS_OK,
          "H6 seed features set");
    CHECK(soh_session_set_learner(sess_seed, soh_learner_store_current(s_seed)) == SOH_STATUS_OK,
          "H6 seed learner attached");
    learn_kanji_alt(sess_seed, s_seed);
    soh_session_free(sess_seed);
    soh_learner_store_shutdown_and_free(s_seed);

    struct stat sb;
    CHECK(stat(learn_path, &sb) == 0, "H6 seed learning file exists");

    /* Reopen, trigger reset_all, IMMEDIATELY learn again, and IMMEDIATELY shut down. */
    SohLearnerStore *s_race = soh_learner_store_new(learn_path, 5000u);
    CHECK(s_race != NULL, "H6 race store reopens");
    SohSession *sess_race = NULL;
    CHECK(soh_session_new(engine, &sess_race) == SOH_STATUS_OK, "H6 race session created");
    CHECK(soh_session_set_features(sess_race, SOH_IBUS_FEATURES_ALL) == SOH_STATUS_OK,
          "H6 race features set");
    CHECK(soh_session_set_learner(sess_race, soh_learner_store_current(s_race)) == SOH_STATUS_OK,
          "H6 race learner attached");

    soh_learner_store_reset_all(s_race);
    learn_kanji_alt(sess_race, s_race);

    SohLearnerStats st_before_shutdown = {0, 0, 0};
    CHECK(soh_learner_store_stats(s_race, &st_before_shutdown) &&
              st_before_shutdown.unigram_count == 1u,
          "H6 post-reset learn recorded 1 unigram in memory");

    soh_session_free(sess_race);
    soh_learner_store_shutdown_and_free(s_race);

    CHECK(stat(learn_path, &sb) == 0,
          "H6 post-reset learned file persisted after shutdown");
    CHECK((sb.st_mode & 0777u) == 0600u,
          "H6 post-reset learned file retains 0600 permissions");

    /* Reopen and verify the post-reset learned entry survived and promotes 幹事 to #1. */
    SohLearnerStore *s_verify = soh_learner_store_new(learn_path, 5000u);
    CHECK(s_verify != NULL, "H6 verify store reopens");
    SohLearnerStats st_reopen = {0, 0, 0};
    CHECK(soh_learner_store_stats(s_verify, &st_reopen) && st_reopen.unigram_count == 1u,
          "H6 post-reset learned unigram survived reopen");

    SohSession *sess_verify = NULL;
    CHECK(soh_session_new(engine, &sess_verify) == SOH_STATUS_OK, "H6 verify session created");
    CHECK(soh_session_set_features(sess_verify, SOH_IBUS_FEATURES_ALL) == SOH_STATUS_OK,
          "H6 verify features set");
    CHECK(soh_session_set_learner(sess_verify, soh_learner_store_current(s_verify)) == SOH_STATUS_OK,
          "H6 verify learner attached");
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    type_ascii(sess_verify, "kanji", &resp);
    SohKeyEvent sp = {SOH_KEY_SPACE, 0u, 0u};
    CHECK(soh_session_handle_key(sess_verify, &sp, &resp) == SOH_STATUS_OK,
          "H6 Space converts kanji");
    CHECK(soh_str_eq(resp.preedit, "幹事"),
          "H6 post-reset persisted learning promotes 幹事 to #1 after reopen");
    (void)soh_session_cancel(sess_verify, &resp);

    /* Cleanup. */
    soh_learner_store_reset_all(s_verify);
    soh_session_free(sess_verify);
    soh_learner_store_shutdown_and_free(s_verify);
    CHECK(stat(learn_path, &sb) != 0, "H6 cleanup reset_all deleted file");
    (void)rmdir(tmp_dir);
}

static void test_secure_content_and_core_integration(void) {
    CHECK(soh_abi_version() == SOH_ABI_VERSION, "linked ABI matches header v6");

    SohEngine *engine = NULL;
    CHECK(soh_engine_new(SOH_ABI_VERSION, &engine) == SOH_STATUS_OK && engine != NULL,
          "builtin engine opens");

    /* Test debounced 0600 personal learner store lifecycle + reload + reset. */
    char tmp_dir[] = "/tmp/soh-linux-host-test-XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL, "mkdtemp succeeds");
    char learn_path[512];
    snprintf(learn_path, sizeof(learn_path), "%s/learning.sohlearn", tmp_dir);

    SohLearnerStore *store = soh_learner_store_new(learn_path, 40u);
    CHECK(store != NULL, "learner store opens");

    SohSession *s1 = NULL;
    CHECK(soh_session_new(engine, &s1) == SOH_STATUS_OK, "session 1 created");
    CHECK(soh_session_set_features(s1, SOH_IBUS_FEATURES_ALL) == SOH_STATUS_OK,
          "all features enabled");
    CHECK(soh_session_set_learner(s1, soh_learner_store_current(store)) == SOH_STATUS_OK,
          "learner attached");

    /* Convert "kanji", explicitly pick "幹事", commit, verify persistence + 0600 mode. */
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    type_ascii(s1, "kanji", &resp);
    SohKeyEvent sp = {SOH_KEY_SPACE, 0u, 0u};
    CHECK(soh_session_handle_key(s1, &sp, &resp) == SOH_STATUS_OK, "Space converts kanji");
    CHECK(soh_str_eq(resp.preedit, "漢字"), "baseline kanji -> 漢字");

    uint64_t kanji_alt_id = 0u;
    for (uint32_t i = 0u; i < resp.candidate_count; ++i) {
        SohCandidate cand;
        if (soh_session_candidate(s1, i, &cand) == SOH_STATUS_OK &&
            soh_str_eq(cand.text, "幹事")) {
            kanji_alt_id = cand.id;
            break;
        }
    }
    CHECK(kanji_alt_id != 0u, "幹事 present in builtin candidates");
    CHECK(soh_session_choose_candidate(s1, resp.candidate_list_id, kanji_alt_id, &resp) ==
              SOH_STATUS_OK,
          "choose 幹事 succeeds");
    CHECK(soh_str_eq(resp.commit, "幹事"), "choosing single segment commits 幹事");
    soh_learner_store_note_mutation(store);

    SohLearnerStats st_after = {0, 0, 0};
    CHECK(soh_learner_store_stats(store, &st_after) && st_after.unigram_count == 1u,
          "learner recorded 1 unigram");

    /* Shutdown flushes synchronously to disk with 0600 permissions. */
    soh_session_free(s1);
    soh_learner_store_shutdown_and_free(store);

    struct stat sb;
    CHECK(stat(learn_path, &sb) == 0, "learning.sohlearn written on flush");
    CHECK((sb.st_mode & 0777u) == 0600u, "learning.sohlearn permissions are strictly 0600");

    /* Reload in a brand-new store and verify 幹事 now ranks #1. */
    SohLearnerStore *store2 = soh_learner_store_new(learn_path, 40u);
    CHECK(store2 != NULL, "learner store reloads from disk");
    SohSession *s2 = NULL;
    CHECK(soh_session_new(engine, &s2) == SOH_STATUS_OK, "session 2 created");
    CHECK(soh_session_set_features(s2, SOH_IBUS_FEATURES_ALL) == SOH_STATUS_OK,
          "session 2 features enabled");
    CHECK(soh_session_set_learner(s2, soh_learner_store_current(store2)) == SOH_STATUS_OK,
          "session 2 learner attached");
    type_ascii(s2, "kanji", &resp);
    CHECK(soh_session_handle_key(s2, &sp, &resp) == SOH_STATUS_OK, "Space converts kanji");
    CHECK(soh_str_eq(resp.preedit, "幹事"), "persisted learning promotes 幹事 to #1");
    SohKeyEvent esc = {SOH_KEY_ESCAPE, 0u, 0u};
    (void)soh_session_handle_key(s2, &esc, &resp);
    (void)soh_session_cancel(s2, &resp);

    /* Secure field 5-layer cutoff suppresses personal learning immediately. */
    CHECK(soh_session_set_features(s2, 0u) == SOH_STATUS_OK, "secure cutoff features=0");
    CHECK(soh_session_clear_context(s2) == SOH_STATUS_OK, "secure cutoff clear_context");
    CHECK(soh_session_clear_adaptation(s2) == SOH_STATUS_OK, "secure cutoff clear_adaptation");
    CHECK(soh_session_set_lm(s2, NULL) == SOH_STATUS_OK, "secure cutoff detach lm");
    CHECK(soh_session_set_learner(s2, NULL) == SOH_STATUS_OK, "secure cutoff detach learner");
    type_ascii(s2, "kanji", &resp);
    CHECK(soh_session_handle_key(s2, &sp, &resp) == SOH_STATUS_OK, "secure Space converts");
    CHECK(soh_str_eq(resp.preedit, "漢字"), "secure field reverts to stateless 漢字");
    (void)soh_session_cancel(s2, &resp);

    /* Forget last undoes 幹事; reset_all deletes the persisted file cleanly. */
    CHECK(soh_learner_store_forget_last(store2), "forget_last undoes 1 entry");
    soh_learner_store_reset_all(store2);
    soh_session_free(s2);
    soh_learner_store_shutdown_and_free(store2);
    CHECK(stat(learn_path, &sb) != 0, "reset_all deleted learning.sohlearn on disk");

    (void)rmdir(tmp_dir);
    test_learner_reset_then_learn_shutdown(engine);
    soh_engine_free(engine);
}

static void test_real_dict_and_lm_if_present(const char *dict_path, const char *lm_path) {
    if (dict_path == NULL || lm_path == NULL) {
        return;
    }
    struct stat sb;
    if (stat(dict_path, &sb) != 0 || stat(lm_path, &sb) != 0) {
        return;
    }

    SohEngine *engine = NULL;
    CHECK(soh_engine_new_with_dictionary(SOH_ABI_VERSION,
                                         (const uint8_t *)dict_path,
                                         strlen(dict_path),
                                         &engine) == SOH_STATUS_OK &&
              engine != NULL,
          "system.sohdict opens through C ABI");

    SohLm *lm = NULL;
    CHECK(soh_lm_open(SOH_ABI_VERSION,
                      (const uint8_t *)lm_path,
                      strlen(lm_path),
                      &lm) == SOH_STATUS_OK &&
              lm != NULL,
          "system.sohlm opens through C ABI");

    SohSession *s = NULL;
    CHECK(soh_session_new(engine, &s) == SOH_STATUS_OK, "real-dict session created");
    CHECK(soh_session_set_features(s, SOH_IBUS_FEATURES_NO_LEARNING) == SOH_STATUS_OK,
          "real-dict features set");
    CHECK(soh_session_set_lm(s, lm) == SOH_STATUS_OK, "real LM attached");

    /* B3-Ctx left-context check through surrounding-text slicer + C ABI. */
    const char *ctx1 = "新しい論文をあとで読む";
    const uint8_t *slice_ptr = NULL;
    size_t slice_len = 0u;
    soh_ibus_slice_left_context((const uint8_t *)ctx1, strlen(ctx1), 6u, 6u,
                                SOH_IBUS_MAX_CONTEXT_BYTES, &slice_ptr, &slice_len);
    CHECK(soh_session_set_context(s, 1u, slice_ptr, slice_len) == SOH_STATUS_OK,
          "set_context 新しい論文を");
    SohResponse resp;
    memset(&resp, 0, sizeof(resp));
    type_ascii(s, "kaki", &resp);
    SohKeyEvent sp = {SOH_KEY_SPACE, 0u, 0u};
    CHECK(soh_session_handle_key(s, &sp, &resp) == SOH_STATUS_OK, "Space converts kaki");
    CHECK(soh_str_eq(resp.preedit, "書き"), "B3-Ctx: 新しい論文を + kaki -> 書き");
    (void)soh_session_cancel(s, &resp);

    const char *ctx2 = "詳細は";
    CHECK(soh_session_set_context(s, 2u, (const uint8_t *)ctx2, strlen(ctx2)) == SOH_STATUS_OK,
          "set_context 詳細は");
    type_ascii(s, "kaki", &resp);
    CHECK(soh_session_handle_key(s, &sp, &resp) == SOH_STATUS_OK, "Space converts kaki (details)");
    CHECK(soh_str_eq(resp.preedit, "下記"), "B3-Ctx: 詳細は + kaki -> 下記");
    (void)soh_session_cancel(s, &resp);

    /* Direct-mode left-context fallback through C ABI (Linux NULL-surrounding pattern). */
    CHECK(soh_session_clear_context(s) == SOH_STATUS_OK, "clear_context before Direct test");
    CHECK(soh_session_set_input_mode(s, SOH_INPUT_MODE_DIRECT, &resp) == SOH_STATUS_OK,
          "enter Direct mode");
    type_ascii(s, "2", &resp);
    CHECK(soh_session_set_input_mode(s, SOH_INPUT_MODE_HIRAGANA, &resp) == SOH_STATUS_OK,
          "return to Hiragana after Direct 2");
    CHECK(soh_session_clear_context(s) == SOH_STATUS_OK, "NULL surrounding clear_context");
    type_ascii(s, "shuukan", &resp);
    CHECK(soh_session_handle_key(s, &sp, &resp) == SOH_STATUS_OK, "Space converts shuukan");
    CHECK(soh_str_eq(resp.preedit, "週間"), "Direct 2 + shuukan -> 週間");
    (void)soh_session_cancel(s, &resp);

    /* Colloquial LM check ("これへいき？" -> "これ平気？", not base-dict "これ兵器？"). */
    type_ascii(s, "koreheiki?", &resp);
    CHECK(soh_session_handle_key(s, &sp, &resp) == SOH_STATUS_OK, "Space converts koreheiki?");
    CHECK(soh_str_eq(resp.preedit, "これ平気？"), "LM: koreheiki? -> これ平気？");
    (void)soh_session_cancel(s, &resp);

    /* Interpersonal 向こう + Shift+Left/Right segment resize check. */
    type_ascii(s, "mukounionegaisurukotoaru?", &resp);
    CHECK(soh_session_handle_key(s, &sp, &resp) == SOH_STATUS_OK,
          "Space converts mukounionegaisurukotoaru?");
    CHECK(soh_str_eq(resp.preedit, "向こうにお願いすることある？"),
          "mukounionegaisurukotoaru? -> 向こうにお願いすることある？");
    SohKeyEvent sh_left = {SOH_KEY_LEFT, 0u, SOH_MOD_SHIFT};
    SohKeyEvent sh_right = {SOH_KEY_RIGHT, 0u, SOH_MOD_SHIFT};
    CHECK(soh_session_handle_key(s, &sh_left, &resp) == SOH_STATUS_OK,
          "Shift+Left shrinks first segment to むこう");
    SohSegment seg1;
    memset(&seg1, 0, sizeof(seg1));
    CHECK(soh_session_segment(s, 1u, &seg1) == SOH_STATUS_OK &&
              soh_str_eq(seg1.text, "に"),
          "Shift+Left preserves particle に (never digit 2) at segment 1");
    CHECK(soh_session_handle_key(s, &sh_right, &resp) == SOH_STATUS_OK,
          "Shift+Right restores むこうに");
    CHECK(soh_str_eq(resp.preedit, "向こうにお願いすることある？"),
          "Shift+Right restores 向こうにお願いすることある？");
    (void)soh_session_cancel(s, &resp);

    soh_session_free(s);
    soh_lm_free(lm);
    soh_engine_free(engine);

    /* Verify multi-path fallback skips corrupt/missing files and opens valid slot. */
    char tmp_tmpl[] = "/tmp/soh-ibus-fallback-XXXXXX";
    char *tmp_dir = mkdtemp(tmp_tmpl);
    CHECK(tmp_dir != NULL, "mkdtemp for multi-path fallback");
    if (tmp_dir != NULL) {
        char bad_dict[SOH_IBUS_MAX_PATH_BYTES];
        char bad_lm[SOH_IBUS_MAX_PATH_BYTES];
        snprintf(bad_dict, sizeof(bad_dict), "%s/stale-v1.sohdict", tmp_dir);
        snprintf(bad_lm, sizeof(bad_lm), "%s/corrupt.sohlm", tmp_dir);
        FILE *fd = fopen(bad_dict, "wb");
        if (fd != NULL) {
            (void)fwrite("SOHDICT\x01corrupt", 1u, 15u, fd);
            (void)fclose(fd);
        }
        FILE *fl = fopen(bad_lm, "wb");
        if (fl != NULL) {
            (void)fwrite("SOHLM\x00\x00\x01corrupt", 1u, 15u, fl);
            (void)fclose(fl);
        }

        SohIBusPathSlot dict_slots[SOH_IBUS_MAX_DATA_CANDIDATES];
        memset(dict_slots, 0, sizeof(dict_slots));
        snprintf(dict_slots[0].path, SOH_IBUS_MAX_PATH_BYTES, "%s", bad_dict);
        snprintf(dict_slots[1].path, SOH_IBUS_MAX_PATH_BYTES, "%s/missing.sohdict", tmp_dir);
        snprintf(dict_slots[2].path, SOH_IBUS_MAX_PATH_BYTES, "%s", dict_path);

        SohEngine *fb_eng = NULL;
        size_t chosen_dict = 99u;
        CHECK(soh_ibus_open_engine_from_candidates(dict_slots, 3u, &fb_eng, &chosen_dict) ==
                  SOH_STATUS_OK &&
                  fb_eng != NULL,
              "multi-path engine loader skips corrupt & missing slots");
        CHECK(chosen_dict == 2u, "multi-path engine loader selects valid slot 2");
        soh_engine_free(fb_eng);

        /* All-invalid slots return SOH_STATUS_DICTIONARY and NULL engine. */
        SohEngine *none_eng = NULL;
        CHECK(soh_ibus_open_engine_from_candidates(dict_slots, 2u, &none_eng, NULL) !=
                  SOH_STATUS_OK &&
                  none_eng == NULL,
              "all-invalid dictionary slots fail cleanly without crashing");

        SohIBusPathSlot lm_slots[SOH_IBUS_MAX_DATA_CANDIDATES];
        memset(lm_slots, 0, sizeof(lm_slots));
        snprintf(lm_slots[0].path, SOH_IBUS_MAX_PATH_BYTES, "%s", bad_lm);
        snprintf(lm_slots[1].path, SOH_IBUS_MAX_PATH_BYTES, "%s/missing.sohlm", tmp_dir);
        snprintf(lm_slots[2].path, SOH_IBUS_MAX_PATH_BYTES, "%s", lm_path);

        SohLm *fb_lm = NULL;
        size_t chosen_lm = 99u;
        CHECK(soh_ibus_open_lm_from_candidates(lm_slots, 3u, &fb_lm, &chosen_lm) ==
                  SOH_STATUS_OK &&
                  fb_lm != NULL,
              "multi-path LM loader skips corrupt & missing slots");
        CHECK(chosen_lm == 2u, "multi-path LM loader selects valid slot 2");
        soh_lm_free(fb_lm);

        (void)unlink(bad_dict);
        (void)unlink(bad_lm);
        (void)rmdir(tmp_dir);
    }
}

static void test_data_candidate_resolution(void) {
    SohIBusPathSlot paths[SOH_IBUS_MAX_DATA_CANDIDATES];

    /* 1. Debian .deb binary (/usr/libexec/ibus-engine-soh) MUST prioritize
     *    /usr/share/soh ahead of ~/.local/share/soh and /usr/local/share/soh,
     *    and deduplicate the trailing /usr/share/soh entry. */
    size_t n = soh_ibus_build_data_candidates(
        NULL,
        "/usr/libexec/ibus-engine-soh",
        NULL,
        "/home/alice",
        "/usr/local/share/soh",
        "system.sohdict",
        paths);
    CHECK(n == 3u, ".deb binary yields 3 deduplicated candidate paths");
    CHECK(strcmp(paths[0].path, "/usr/share/soh/system.sohdict") == 0,
          ".deb slot 0 is /usr/share/soh/system.sohdict");
    CHECK(strcmp(paths[1].path, "/home/alice/.local/share/soh/system.sohdict") == 0,
          ".deb slot 1 is ~/.local/share/soh/system.sohdict");
    CHECK(strcmp(paths[2].path, "/usr/local/share/soh/system.sohdict") == 0,
          ".deb slot 2 is /usr/local/share/soh/system.sohdict");

    /* 2. Explicit env override ($SOH_DICT_PATH) always comes first. */
    n = soh_ibus_build_data_candidates(
        "/opt/custom/my.sohdict",
        "/usr/libexec/ibus-engine-soh",
        "/run/xdg/",
        "/home/alice",
        "/usr/local/share/soh/",
        "system.sohdict",
        paths);
    CHECK(n == 4u, "env override + .deb yields 4 deduplicated paths");
    CHECK(strcmp(paths[0].path, "/opt/custom/my.sohdict") == 0,
          "env override occupies slot 0");
    CHECK(strcmp(paths[1].path, "/usr/share/soh/system.sohdict") == 0,
          ".deb sibling share/soh occupies slot 1");
    CHECK(strcmp(paths[2].path, "/run/xdg/soh/system.sohdict") == 0,
          "XDG_DATA_HOME (trailing slash stripped) occupies slot 2");
    CHECK(strcmp(paths[3].path, "/usr/local/share/soh/system.sohdict") == 0,
          "default_datadir (trailing slash stripped) occupies slot 3");

    /* 3. Developer system install (/usr/local/libexec/ibus-engine-soh) prefers
     *    /usr/local/share/soh first and deduplicates step 4. */
    n = soh_ibus_build_data_candidates(
        "",
        "/usr/local/libexec/ibus-engine-soh",
        NULL,
        "/home/alice",
        "/usr/local/share/soh",
        "system.sohlm",
        paths);
    CHECK(n == 3u, "/usr/local/libexec binary yields 3 deduplicated paths");
    CHECK(strcmp(paths[0].path, "/usr/local/share/soh/system.sohlm") == 0,
          "/usr/local/libexec slot 0 is /usr/local/share/soh/system.sohlm");
    CHECK(strcmp(paths[1].path, "/home/alice/.local/share/soh/system.sohlm") == 0,
          "/usr/local/libexec slot 1 is ~/.local/share/soh/system.sohlm");
    CHECK(strcmp(paths[2].path, "/usr/share/soh/system.sohlm") == 0,
          "/usr/share/soh/system.sohlm occupies slot 2");

    /* 4. User rootless install (~/.local/libexec/ibus-engine-soh) deduplicates XDG/HOME. */
    n = soh_ibus_build_data_candidates(
        NULL,
        "/home/alice/.local/libexec/ibus-engine-soh",
        NULL,
        "/home/alice",
        "/usr/local/share/soh",
        "system.sohdict",
        paths);
    CHECK(n == 3u, "~/.local/libexec binary yields 3 deduplicated paths");
    CHECK(strcmp(paths[0].path, "/home/alice/.local/share/soh/system.sohdict") == 0,
          "~/.local/libexec slot 0 is ~/.local/share/soh/system.sohdict");
}

static void test_blas_thread_cap(void) {
    CHECK(soh_ibus_default_blas_threads(-1L) == 1, "ncpu=-1 -> 1 BLAS thread");
    CHECK(soh_ibus_default_blas_threads(0L) == 1, "ncpu=0 -> 1 BLAS thread");
    CHECK(soh_ibus_default_blas_threads(1L) == 1, "ncpu=1 -> 1 BLAS thread");
    CHECK(soh_ibus_default_blas_threads(2L) == 1, "ncpu=2 -> 1 BLAS thread");
    CHECK(soh_ibus_default_blas_threads(3L) == 1, "ncpu=3 -> 1 BLAS thread");
    CHECK(soh_ibus_default_blas_threads(4L) == 2, "ncpu=4 -> 2 BLAS threads");
    CHECK(soh_ibus_default_blas_threads(8L) == 4, "ncpu=8 -> 4 BLAS threads");
    CHECK(soh_ibus_default_blas_threads(12L) == 6, "ncpu=12 -> 6 BLAS threads");
    CHECK(soh_ibus_default_blas_threads(32L) == 6, "ncpu=32 -> 6 BLAS threads (capped)");
}

int main(int argc, char **argv) {
    const char *dict_path = (argc >= 2 && argv[1][0] != '\0') ? argv[1] : NULL;
    const char *lm_path = (argc >= 3 && argv[2][0] != '\0') ? argv[2] : NULL;

    test_key_classification();
    test_utf16_and_surrounding_slicing();
    test_focus_and_secure_content_lifecycle();
    test_secure_content_and_core_integration();
    test_blas_thread_cap();
    test_data_candidate_resolution();
    test_real_dict_and_lm_if_present(dict_path, lm_path);

    printf("linux host harness: %d checks, %d failed\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
