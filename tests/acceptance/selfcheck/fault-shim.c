/* Fault-injecting shim around the real core (ABI 6).
 *
 * Used ONLY by tests/acceptance/selfcheck/run.sh to confirm that the
 * acceptance runner's always-on checks notice a violation when one exists.
 * It is not a second implementation of the core and is never linked into the
 * product or into the normal acceptance run.
 *
 * Every soh_* function forwards to the real one (renamed real_soh_* in a
 * private copy of the static library) and then, depending on the environment
 * variable SOH_FAULT, corrupts the result in one specific way. Each fault is a
 * contract violation the runner is expected to report. The numbers are listed
 * in docs/evaluation/m2-acceptance.md. */
#include "soh_core.h"
#include <stdlib.h>
#include <string.h>

uint32_t real_soh_abi_version(void);
int32_t real_soh_engine_new(uint32_t, SohEngine **);
int32_t real_soh_engine_new_with_dictionary(uint32_t, const uint8_t *, size_t, SohEngine **);
int32_t real_soh_engine_dictionary_label(const SohEngine *, SohStr *);
void real_soh_engine_free(SohEngine *);
int32_t real_soh_session_new(const SohEngine *, SohSession **);
void real_soh_session_free(SohSession *);
int32_t real_soh_session_handle_key(SohSession *, const SohKeyEvent *, SohResponse *);
int32_t real_soh_session_commit(SohSession *, SohResponse *);
int32_t real_soh_session_cancel(SohSession *, SohResponse *);
int32_t real_soh_session_snapshot(const SohSession *, SohResponse *);
int32_t real_soh_session_set_input_mode(SohSession *, uint32_t, SohResponse *);
int32_t real_soh_session_select_candidate(SohSession *, uint64_t, uint64_t, SohResponse *);
int32_t real_soh_session_choose_candidate(SohSession *, uint64_t, uint64_t, SohResponse *);
int32_t real_soh_session_candidate(const SohSession *, uint32_t, SohCandidate *);
int32_t real_soh_session_segment(const SohSession *, uint32_t, SohSegment *);
int32_t real_soh_session_reconvert(SohSession *, const uint8_t *, size_t, SohResponse *);
int32_t real_soh_session_set_features(SohSession *, uint32_t);
int32_t real_soh_session_set_context(SohSession *, uint64_t, const uint8_t *, size_t);
int32_t real_soh_session_clear_context(SohSession *);
int32_t real_soh_session_clear_adaptation(SohSession *);
int32_t real_soh_lm_open(uint32_t, const uint8_t *, size_t, SohLm **);
int32_t real_soh_lm_label(const SohLm *, SohStr *);
void real_soh_lm_free(SohLm *);
int32_t real_soh_session_set_lm(SohSession *, const SohLm *);
int32_t real_soh_learner_new(uint32_t, SohLearner **);
int32_t real_soh_learner_open_file(uint32_t, const uint8_t *, size_t, SohLearner **);
int32_t real_soh_learner_save_file(const SohLearner *, const uint8_t *, size_t);
int32_t real_soh_learner_delete_file(const uint8_t *, size_t);
void real_soh_learner_free(SohLearner *);
int32_t real_soh_session_set_learner(SohSession *, SohLearner *);
int32_t real_soh_learner_forget_last(SohLearner *, uint32_t *);
int32_t real_soh_learner_forget_reading(SohLearner *, const uint8_t *, size_t, uint32_t *);
int32_t real_soh_learner_clear(SohLearner *);
int32_t real_soh_learner_stats(const SohLearner *, SohLearnerStats *);

static int fault(void) {
    static int f = -1;
    if (f < 0) { const char *e = getenv("SOH_FAULT"); f = e ? atoi(e) : 0; }
    return f;
}
static uint64_t counter = 0;
static uint8_t buf[1 << 16];
static const uint8_t bad_utf8[] = {0xff, 0xfe};

/* Faults that corrupt the view every response carries. */
static void mutate_view(SohResponse *o) {
    switch (fault()) {
    case 1: o->preedit_len_utf16 = (uint32_t)o->preedit.len_bytes; break;
    case 2: if (o->preedit.len_bytes) o->caret_utf16 = 0; break;
    case 3: o->generation = 5; break;
    case 5: if (o->state == SOH_STATE_COMPOSING) o->focus_len_utf16 = 1; break;
    case 9: if (o->candidate_list_id) o->candidate_list_id = 7; break;
    case 10: if (o->candidate_count) o->selected_index = o->candidate_count; break;
    case 20: if (o->state == SOH_STATE_COMPOSING) o->state = 3; break;
    case 21: if (o->preedit.len_bytes) { o->preedit.ptr = bad_utf8; o->preedit.len_bytes = 2; } break;
    case 27: if (o->state == SOH_STATE_CONVERTING) o->focus_start_utf16 += 1; break;
    case 44: if (o->state == SOH_STATE_CONVERTING) o->segment_count += 1; break;
    case 45: if (o->state == SOH_STATE_CONVERTING) o->focused_segment = o->segment_count; break;
    case 46: if (o->state == SOH_STATE_CONVERTING) o->flags |= SOH_RESPONSE_SHOW_CANDIDATES; break;
    case 47: o->flags &= ~SOH_RESPONSE_SHOW_CANDIDATES; break;
    case 48: o->flags |= 4u; break;
    case 49: o->input_mode = 0; break;
    case 50: if (o->state == SOH_STATE_COMPOSING) o->input_mode = SOH_INPUT_MODE_DIRECT; break;
    case 57: if (o->state == SOH_STATE_COMPOSING) o->caret_utf16 = o->preedit_len_utf16; break;
    case 63: if (o->state == SOH_STATE_CONVERTING) o->flags |= SOH_RESPONSE_RECONVERTING; break;
    /* 70: the flag of a reconversion stays on the response that ends a conversion. */
    case 70: if (o->state == SOH_STATE_IDLE && o->commit.len_bytes) o->flags |= SOH_RESPONSE_RECONVERTING; break;
    default: break;
    }
}

uint32_t soh_abi_version(void) { return real_soh_abi_version(); }
int32_t soh_engine_new(uint32_t v, SohEngine **o) { return real_soh_engine_new(v, o); }
void soh_engine_free(SohEngine *e) { real_soh_engine_free(e); }
int32_t soh_session_new(const SohEngine *e, SohSession **o) { return real_soh_session_new(e, o); }
void soh_session_free(SohSession *s) { real_soh_session_free(s); }
int32_t soh_session_set_features(SohSession *s, uint32_t f) { return real_soh_session_set_features(s, f); }
int32_t soh_session_set_context(SohSession *s, uint64_t scope, const uint8_t *t, size_t n) { return real_soh_session_set_context(s, scope, t, n); }
int32_t soh_session_clear_context(SohSession *s) { return real_soh_session_clear_context(s); }
int32_t soh_session_clear_adaptation(SohSession *s) { return real_soh_session_clear_adaptation(s); }
int32_t soh_lm_open(uint32_t v, const uint8_t *p, size_t n, SohLm **o) {
    int32_t st = real_soh_lm_open(v, p, n, o);
    /* 72: the model file is looked at before the ABI version. */
    if (st == SOH_STATUS_ABI_MISMATCH && fault() == 72) return SOH_STATUS_MODEL;
    /* 73: non-OK soh_lm_open leaves *out_lm non-NULL. */
    if (st == SOH_STATUS_MODEL && fault() == 73 && o) *o = (SohLm *)(uintptr_t)0x10;
    return st;
}
int32_t soh_lm_label(const SohLm *lm, SohStr *o) { return real_soh_lm_label(lm, o); }
void soh_lm_free(SohLm *lm) { real_soh_lm_free(lm); }
int32_t soh_session_set_lm(SohSession *s, const SohLm *lm) { return real_soh_session_set_lm(s, lm); }
int32_t soh_learner_new(uint32_t v, SohLearner **o) { return real_soh_learner_new(v, o); }
int32_t soh_learner_open_file(uint32_t v, const uint8_t *p, size_t n, SohLearner **o) {
    int32_t st = real_soh_learner_open_file(v, p, n, o);
    /* 74: the personal learning file is looked at before the ABI version. */
    if (st == SOH_STATUS_ABI_MISMATCH && fault() == 74) return SOH_STATUS_STORAGE;
    /* 75: non-OK soh_learner_open_file leaves *out_learner non-NULL. */
    if (st == SOH_STATUS_STORAGE && fault() == 75 && o) *o = (SohLearner *)(uintptr_t)0x10;
    return st;
}
int32_t soh_learner_save_file(const SohLearner *l, const uint8_t *p, size_t n) { return real_soh_learner_save_file(l, p, n); }
int32_t soh_learner_delete_file(const uint8_t *p, size_t n) { return real_soh_learner_delete_file(p, n); }
void soh_learner_free(SohLearner *l) { real_soh_learner_free(l); }
int32_t soh_session_set_learner(SohSession *s, SohLearner *l) { return real_soh_session_set_learner(s, l); }
int32_t soh_learner_forget_last(SohLearner *l, uint32_t *o) {
    int32_t st = real_soh_learner_forget_last(l, o);
    /* 77: non-OK soh_learner_forget_last leaves *out_removed non-zero. */
    if (st != SOH_STATUS_OK && fault() == 77 && o) *o = 1;
    return st;
}
int32_t soh_learner_forget_reading(SohLearner *l, const uint8_t *r, size_t n, uint32_t *o) { return real_soh_learner_forget_reading(l, r, n, o); }
int32_t soh_learner_clear(SohLearner *l) { return real_soh_learner_clear(l); }
int32_t soh_learner_stats(const SohLearner *l, SohLearnerStats *o) {
    int32_t st = real_soh_learner_stats(l, o);
    /* 76: non-OK soh_learner_stats leaves *out non-zeroed. */
    if (st != SOH_STATUS_OK && fault() == 76 && o) o->unigram_count = 1;
    return st;
}

int32_t soh_engine_new_with_dictionary(uint32_t v, const uint8_t *p, size_t n, SohEngine **o) {
    int32_t st = real_soh_engine_new_with_dictionary(v, p, n, o);
    /* 60: an unreadable dictionary silently yields the built-in engine. */
    if (st == SOH_STATUS_DICTIONARY && fault() == 60 && o) return real_soh_engine_new(v, o);
    /* 71: the dictionary file is looked at before the ABI version. */
    if (st == SOH_STATUS_ABI_MISMATCH && fault() == 71) return SOH_STATUS_DICTIONARY;
    return st;
}

int32_t soh_engine_dictionary_label(const SohEngine *e, SohStr *o) {
    int32_t st = real_soh_engine_dictionary_label(e, o);
    if (st == SOH_STATUS_OK && fault() == 61) o->len_bytes = 0;
    return st;
}

int32_t soh_session_handle_key(SohSession *s, const SohKeyEvent *ev, SohResponse *o) {
    int32_t st = real_soh_session_handle_key(s, ev, o);
    if (st != SOH_STATUS_OK) {
        if (fault() == 16 && o) o->handled = 1;
        return st;
    }
    counter++;
    mutate_view(o);
    switch (fault()) {
    case 4: o->generation = 1000000 - counter; break;
    case 6: if (o->state == SOH_STATE_COMPOSING) o->handled = 0; break;
    case 7:
        if (o->commit.len_bytes && o->commit.len_bytes * 2 < sizeof buf) {
            memcpy(buf, o->commit.ptr, o->commit.len_bytes);
            memcpy(buf + o->commit.len_bytes, o->commit.ptr, o->commit.len_bytes);
            o->commit.ptr = buf; o->commit.len_bytes *= 2;
        }
        break;
    case 8: o->commit.len_bytes = 0; break;
    case 11: if (ev->kind == SOH_KEY_LEFT && o->handled) { o->commit.ptr = (const uint8_t *)"x"; o->commit.len_bytes = 1; } break;
    case 17: if (ev->modifiers & (SOH_MOD_CONTROL | SOH_MOD_OPTION | SOH_MOD_COMMAND)) o->handled = 1; break;
    /* 33: the commit that goes with a passed-through event is dropped. */
    case 33: if (o->handled == 0) o->commit.len_bytes = 0; break;
    /* 69: only the response of soh_session_reconvert carries the flag; the
     * key responses of the same conversion lose it. */
    case 69: o->flags &= ~SOH_RESPONSE_RECONVERTING; break;
    /* 68: a character that cannot start a composition is swallowed after it committed. */
    case 68:
        if (o->handled == 0 && o->commit.len_bytes && ev->kind == SOH_KEY_CHAR
            && !(ev->modifiers & (SOH_MOD_CONTROL | SOH_MOD_OPTION | SOH_MOD_COMMAND))) o->handled = 1;
        break;
    default: break;
    }
    return st;
}

int32_t soh_session_commit(SohSession *s, SohResponse *o) {
    if (fault() == 26 && o) { int32_t st = real_soh_session_snapshot(s, o); if (st == SOH_STATUS_OK) o->handled = 1; return st; }
    int32_t st = real_soh_session_commit(s, o);
    if (st == SOH_STATUS_OK) {
        mutate_view(o);
        if (fault() == 24) o->commit.len_bytes = 0;
        if (fault() == 28 && o->commit.len_bytes > 3) o->commit.len_bytes -= 3;
        if (fault() == 67 && o->commit.len_bytes && o->commit.len_bytes + 1 < sizeof buf) {
            memcpy(buf, o->commit.ptr, o->commit.len_bytes);
            buf[o->commit.len_bytes] = '!';
            o->commit.ptr = buf; o->commit.len_bytes += 1;
        }
    }
    return st;
}

int32_t soh_session_cancel(SohSession *s, SohResponse *o) {
    int32_t st = real_soh_session_cancel(s, o);
    if (st == SOH_STATUS_OK) {
        mutate_view(o);
        if (fault() == 25) { o->commit.ptr = (const uint8_t *)"x"; o->commit.len_bytes = 1; }
    }
    return st;
}

int32_t soh_session_snapshot(const SohSession *s, SohResponse *o) {
    int32_t st = real_soh_session_snapshot(s, o);
    if (st == SOH_STATUS_OK) {
        mutate_view(o);
        if (fault() == 14) o->generation += 1;
        if (fault() == 29) o->handled = 1;
        /* 62: the snapshot forgets the flags of the last response. */
        if (fault() == 62) o->flags = 0;
    }
    return st;
}

int32_t soh_session_set_input_mode(SohSession *s, uint32_t m, SohResponse *o) {
    int32_t st = real_soh_session_set_input_mode(s, m, o);
    if (st == SOH_STATUS_OK) {
        mutate_view(o);
        /* 51: switching the mode loses the composition instead of committing it. */
        if (fault() == 51) o->commit.len_bytes = 0;
    }
    return st;
}

int32_t soh_session_select_candidate(SohSession *s, uint64_t l, uint64_t c, SohResponse *o) {
    int32_t st = real_soh_session_select_candidate(s, l, c, o);
    if (st == SOH_STATUS_STALE && fault() == 15 && o) return real_soh_session_snapshot(s, o) == SOH_STATUS_OK ? (o->handled = 1, SOH_STATUS_OK) : st;
    if (st == SOH_STATUS_OK) {
        mutate_view(o);
        if (fault() == 30) o->selected_index = 0;
    }
    return st;
}

int32_t soh_session_choose_candidate(SohSession *s, uint64_t l, uint64_t c, SohResponse *o) {
    /* 53: choose only selects; it neither moves on nor commits. */
    int32_t st = fault() == 53 ? real_soh_session_select_candidate(s, l, c, o)
                               : real_soh_session_choose_candidate(s, l, c, o);
    if (st == SOH_STATUS_OK) {
        mutate_view(o);
        /* 54: choosing in the last segment loses the text. */
        if (fault() == 54 && o->state == SOH_STATE_IDLE) o->commit.len_bytes = 0;
    }
    return st;
}

int32_t soh_session_reconvert(SohSession *s, const uint8_t *t, size_t n, SohResponse *o) {
    int32_t st = real_soh_session_reconvert(s, t, n, o);
    /* 56: a reconversion that must be refused reports success. */
    if (st == SOH_STATUS_UNSUPPORTED && fault() == 56 && o)
        return real_soh_session_snapshot(s, o) == SOH_STATUS_OK ? (o->handled = 1, SOH_STATUS_OK) : st;
    if (st == SOH_STATUS_OK) {
        mutate_view(o);
        if (fault() == 55) o->flags &= ~SOH_RESPONSE_RECONVERTING;
    }
    return st;
}

int32_t soh_session_candidate(const SohSession *s, uint32_t i, SohCandidate *o) {
    static uint64_t calls = 0;
    calls++;
    uint32_t idx = i;
    if (fault() == 12 && calls > 40 && i < 2) idx = 1 - i;
    int32_t st = real_soh_session_candidate(s, idx, o);
    if (st != SOH_STATUS_OK) {
        if (fault() == 23 && o && i > 0) return real_soh_session_candidate(s, 0, o);
        if (fault() == 16 && o) o->source = 9;
        return st;
    }
    switch (fault()) {
    case 13: o->id = 1; break;
    case 18: o->source = 5; break;
    case 22: o->reading = o->text; break;
    case 31: o->reserved = 1; break;
    case 32: o->text.len_bytes = 0; break;
    /* 66: the character forms are replaced by something else. */
    case 66: if (o->source == SOH_CANDIDATE_SOURCE_CHARACTER_FORM) { o->text.ptr = (const uint8_t *)"x"; o->text.len_bytes = 1; } break;
    default: break;
    }
    return st;
}

int32_t soh_session_segment(const SohSession *s, uint32_t i, SohSegment *o) {
    int32_t st = real_soh_session_segment(s, i, o);
    if (st != SOH_STATUS_OK) {
        /* 43: an index out of range reads the first segment. */
        if (fault() == 43 && o && i > 0) return real_soh_session_segment(s, 0, o);
        return st;
    }
    switch (fault()) {
    case 40: if (i > 0) o->start_utf16 += 1; break;
    case 41: o->len_utf16 = (uint32_t)o->text.len_bytes; break;
    case 42: o->reading = o->text; break;
    case 59: if (i == 0) o->text = o->reading; break;
    default: break;
    }
    return st;
}
