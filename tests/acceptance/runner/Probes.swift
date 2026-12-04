// Soh acceptance runner (ABI 6) — FFI robustness probes and deterministic fuzzing.
//
// The probes pass the kinds of arguments a host bug could produce (NULL
// pointers, unknown key kinds and input modes, invalid scalar values, invalid
// UTF-8, stale ids, unreadable dictionary files) and check the status and that
// nothing changed (contract section 6).

import Foundation

extension Harness {
    private func expectStatus(_ what: String, _ st: Int32, _ expected: Set<Int32>) {
        if !expected.contains(st) {
            fail("E01", "\(what): 期待 \(names(expected)) 実際 \(statusName(st))")
        }
    }

    func runFFI(_ step: Step) {
        let args = step.args
        let call = args["call"] as! String
        let expected = expectedStatuses(step.expect)
        func number(_ key: String, _ fallback: UInt64) -> UInt64 {
            return (args[key] as? NSNumber)?.uint64Value ?? fallback
        }

        switch call {
        case "abi_version":
            let want = (step.expect?["value"] as? NSNumber)?.uint32Value ?? UInt32(SOH_ABI_VERSION)
            let actual = soh_abi_version()
            if actual != want {
                fail("X:value", "soh_abi_version(): 期待 \(want) 実際 \(actual)")
            }
        case "engine_new_bad_abi":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION) + 1))
            var e: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
            let st = soh_engine_new(abi, &e)
            expectStatus("soh_engine_new(abi_version = \(abi))", st, expected)
            if st == kStatusOK {
                if let e = e { soh_engine_free(e) }
            } else if e != nil {
                fail("E03", "soh_engine_new(abi_version = \(abi)) → \(statusName(st)): OK 以外なのに *out_engine が NULL になっていない")
            }
        case "engine_new_null_out":
            let st = soh_engine_new(UInt32(SOH_ABI_VERSION), nil)
            expectStatus("soh_engine_new(out_engine = NULL)", st, expected)
        case "engine_dict":
            probeDictionary(kind: args["path"] as! String, abi: UInt32(SOH_ABI_VERSION), expected: expected)
        case "engine_dict_bad_abi":
            // Contract 6: after the null checks the ABI version is checked,
            // before the path's UTF-8 and before the file. "path" picks what
            // else is wrong with the call (default: a file that does not exist).
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION) + 1))
            probeDictionary(kind: (args["path"] as? String) ?? "missing", abi: abi, expected: expected)
        case "engine_dict_null_out":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION)))
            var path = Array("/nonexistent/soh-acceptance/dictionary".utf8)
            let st = path.withUnsafeMutableBufferPointer { p in
                soh_engine_new_with_dictionary(abi, p.baseAddress, p.count, nil)
            }
            expectStatus("soh_engine_new_with_dictionary(abi_version = \(abi), out_engine = NULL)", st, expected)
        case "label":
            probeLabel()
        case "label_null_engine":
            var out = sentinelStr()
            let st = soh_engine_dictionary_label(nil, &out)
            expectStatus("soh_engine_dictionary_label(engine = NULL)", st, expected)
            if st != kStatusOK && !isZeroed(out) {
                fail("E03", "soh_engine_dictionary_label(engine = NULL) → \(statusName(st)): OK 以外なのに出力（SohStr）がゼロで埋められていない")
            }
        case "label_null_out":
            guard let e = engine else {
                fail("R01", "ケースの誤り: エンジンがない")
                return
            }
            let st = soh_engine_dictionary_label(e, nil)
            expectStatus("soh_engine_dictionary_label(out = NULL)", st, expected)
        case "session_new_null_engine":
            var p: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
            let st = soh_session_new(nil, &p)
            expectStatus("soh_session_new(engine = NULL)", st, expected)
            if st == kStatusOK {
                if let p = p { soh_session_free(p) }
            } else if p != nil {
                fail("E03", "soh_session_new(engine = NULL) → \(statusName(st)): OK 以外なのに *out_session が NULL になっていない")
            }
        case "session_new_null_out":
            guard let e = engine else {
                fail("R01", "ケースの誤り: エンジンがない")
                return
            }
            let st = soh_session_new(e, nil)
            expectStatus("soh_session_new(out_session = NULL)", st, expected)
        case "handle_key_null_session":
            var ev = charKey("a")
            var out = sentinelResponse()
            let st = soh_session_handle_key(nil, &ev, &out)
            expectStatus("soh_session_handle_key(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_handle_key(session = NULL)", out) }
        case "commit_null_session":
            var out = sentinelResponse()
            let st = soh_session_commit(nil, &out)
            expectStatus("soh_session_commit(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_commit(session = NULL)", out) }
        case "cancel_null_session":
            var out = sentinelResponse()
            let st = soh_session_cancel(nil, &out)
            expectStatus("soh_session_cancel(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_cancel(session = NULL)", out) }
        case "snapshot_null_session":
            var out = sentinelResponse()
            let st = soh_session_snapshot(nil, &out)
            expectStatus("soh_session_snapshot(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_snapshot(session = NULL)", out) }
        case "select_null_session":
            var out = sentinelResponse()
            let st = soh_session_select_candidate(nil, 1, 1, &out)
            expectStatus("soh_session_select_candidate(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_select_candidate(session = NULL)", out) }
        case "choose_null_session":
            var out = sentinelResponse()
            let st = soh_session_choose_candidate(nil, 1, 1, &out)
            expectStatus("soh_session_choose_candidate(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_choose_candidate(session = NULL)", out) }
        case "candidate_null_session":
            var c = sentinelCandidate()
            let st = soh_session_candidate(nil, 0, &c)
            expectStatus("soh_session_candidate(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_candidate(session = NULL)", c) }
        case "segment_null_session":
            var g = sentinelSegment()
            let st = soh_session_segment(nil, 0, &g)
            expectStatus("soh_session_segment(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_segment(session = NULL)", g) }
        case "set_mode_null_session":
            var out = sentinelResponse()
            let st = soh_session_set_input_mode(nil, kModeDirect, &out)
            expectStatus("soh_session_set_input_mode(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_set_input_mode(session = NULL)", out) }
        case "reconvert_null_session":
            var out = sentinelResponse()
            var text = Array("にほんご".utf8)
            let st = text.withUnsafeMutableBufferPointer { p in
                soh_session_reconvert(nil, p.baseAddress, p.count, &out)
            }
            expectStatus("soh_session_reconvert(session = NULL)", st, expected)
            if st != kStatusOK { checkZeroed("soh_session_reconvert(session = NULL)", out) }
        case "set_features_null_session":
            let st = soh_session_set_features(nil, kFeatureWorkContext)
            expectStatus("soh_session_set_features(session = NULL)", st, expected)
        case "set_context_null_session":
            var text = Array("テスト".utf8)
            let st = text.withUnsafeMutableBufferPointer { p in
                soh_session_set_context(nil, 1, p.baseAddress, p.count)
            }
            expectStatus("soh_session_set_context(session = NULL)", st, expected)
        case "clear_context_null_session":
            let st = soh_session_clear_context(nil)
            expectStatus("soh_session_clear_context(session = NULL)", st, expected)
        case "clear_adaptation_null_session":
            let st = soh_session_clear_adaptation(nil)
            expectStatus("soh_session_clear_adaptation(session = NULL)", st, expected)
        case "lm_open":
            probeLm(kind: args["path"] as! String, abi: UInt32(SOH_ABI_VERSION), expected: expected)
        case "lm_open_bad_abi":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION) + 1))
            probeLm(kind: (args["path"] as? String) ?? "missing", abi: abi, expected: expected)
        case "lm_open_null_out":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION)))
            var path = Array("/nonexistent/soh-acceptance/model.sohlm".utf8)
            let st = path.withUnsafeMutableBufferPointer { p in
                soh_lm_open(abi, p.baseAddress, p.count, nil)
            }
            expectStatus("soh_lm_open(abi_version = \(abi), out_lm = NULL)", st, expected)
        case "lm_label_null_lm":
            var out = sentinelStr()
            let st = soh_lm_label(nil, &out)
            expectStatus("soh_lm_label(lm = NULL)", st, expected)
            if st != kStatusOK && !isZeroed(out) {
                fail("E03", "soh_lm_label(lm = NULL) → \(statusName(st)): OK 以外なのに出力（SohStr）がゼロで埋められていない")
            }
        case "lm_label_null_both":
            let st = soh_lm_label(nil, nil)
            expectStatus("soh_lm_label(lm = NULL, out = NULL)", st, expected)
        case "lm_free_null":
            soh_lm_free(nil)
        case "set_lm_null_session":
            let st = soh_session_set_lm(nil, nil)
            expectStatus("soh_session_set_lm(session = NULL, lm = NULL)", st, expected)
        case "learner_new_bad_abi":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION) + 1))
            var l: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
            let st = soh_learner_new(abi, &l)
            expectStatus("soh_learner_new(abi_version = \(abi))", st, expected)
            if st == kStatusOK {
                if let l = l { soh_learner_free(l) }
            } else if l != nil {
                fail("E03", "soh_learner_new(abi_version = \(abi)) → \(statusName(st)): OK 以外なのに *out_learner が NULL になっていない")
            }
        case "learner_new_null_out":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION)))
            let st = soh_learner_new(abi, nil)
            expectStatus("soh_learner_new(abi_version = \(abi), out_learner = NULL)", st, expected)
        case "learner_open":
            probeLearnerFile(op: "open", kind: args["path"] as! String, abi: UInt32(SOH_ABI_VERSION), expected: expected)
        case "learner_open_bad_abi":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION) + 1))
            probeLearnerFile(op: "open", kind: (args["path"] as? String) ?? "missing", abi: abi, expected: expected)
        case "learner_open_null_out":
            let abi = UInt32(truncatingIfNeeded: number("abi", UInt64(SOH_ABI_VERSION)))
            var path = Array("/nonexistent/soh-acceptance/personal.sohlearn".utf8)
            let st = path.withUnsafeMutableBufferPointer { p in
                soh_learner_open_file(abi, p.baseAddress, p.count, nil)
            }
            expectStatus("soh_learner_open_file(abi_version = \(abi), out_learner = NULL)", st, expected)
        case "learner_save_null_learner":
            var path = Array("/nonexistent/soh-acceptance/personal.sohlearn".utf8)
            let st = path.withUnsafeMutableBufferPointer { p in
                soh_learner_save_file(nil, p.baseAddress, p.count)
            }
            expectStatus("soh_learner_save_file(learner = NULL)", st, expected)
        case "learner_save_path":
            probeLearnerFile(op: "save", kind: args["path"] as! String, abi: UInt32(SOH_ABI_VERSION), expected: expected)
        case "learner_delete_path":
            probeLearnerFile(op: "delete", kind: args["path"] as! String, abi: UInt32(SOH_ABI_VERSION), expected: expected)
        case "learner_free_null":
            soh_learner_free(nil)
        case "set_learner_null_session":
            var tmp: OpaquePointer? = nil
            let st0 = soh_session_set_learner(nil, nil)
            expectStatus("soh_session_set_learner(session = NULL, learner = NULL)", st0, expected)
            if soh_learner_new(UInt32(SOH_ABI_VERSION), &tmp) == kStatusOK, let l = tmp {
                let st1 = soh_session_set_learner(nil, l)
                expectStatus("soh_session_set_learner(session = NULL, learner = valid)", st1, expected)
                soh_learner_free(l)
            }
        case "learner_forget_last_null_learner":
            var removed: UInt32 = 0xA5A5_A5A5
            let st = soh_learner_forget_last(nil, &removed)
            expectStatus("soh_learner_forget_last(learner = NULL)", st, expected)
            if st != kStatusOK && removed != 0 {
                fail("E03", "soh_learner_forget_last(learner = NULL) → \(statusName(st)): OK 以外なのに *out_removed が 0 でない（\(removed)）")
            }
        case "learner_forget_last_null_out":
            var l: OpaquePointer? = nil
            guard soh_learner_new(UInt32(SOH_ABI_VERSION), &l) == kStatusOK, let ptr = l else {
                fail("A00", "soh_learner_new が失敗した"); return
            }
            defer { soh_learner_free(ptr) }
            let st = soh_learner_forget_last(ptr, nil)
            expectStatus("soh_learner_forget_last(out_removed = NULL)", st, expected)
        case "learner_forget_reading_null_learner":
            var reading = Array("かんじ".utf8)
            var removed: UInt32 = 0xA5A5_A5A5
            let st = reading.withUnsafeMutableBufferPointer { p in
                soh_learner_forget_reading(nil, p.baseAddress, p.count, &removed)
            }
            expectStatus("soh_learner_forget_reading(learner = NULL)", st, expected)
            if st != kStatusOK && removed != 0 {
                fail("E03", "soh_learner_forget_reading(learner = NULL) → \(statusName(st)): OK 以外なのに *out_removed が 0 でない（\(removed)）")
            }
        case "learner_forget_reading_null_out":
            var l: OpaquePointer? = nil
            guard soh_learner_new(UInt32(SOH_ABI_VERSION), &l) == kStatusOK, let ptr = l else {
                fail("A00", "soh_learner_new が失敗した"); return
            }
            defer { soh_learner_free(ptr) }
            var reading = Array("かんじ".utf8)
            let st = reading.withUnsafeMutableBufferPointer { p in
                soh_learner_forget_reading(ptr, p.baseAddress, p.count, nil)
            }
            expectStatus("soh_learner_forget_reading(out_removed = NULL)", st, expected)
        case "learner_forget_reading_null_nonzero":
            var l: OpaquePointer? = nil
            guard soh_learner_new(UInt32(SOH_ABI_VERSION), &l) == kStatusOK, let ptr = l else {
                fail("A00", "soh_learner_new が失敗した"); return
            }
            defer { soh_learner_free(ptr) }
            var removed: UInt32 = 0xA5A5_A5A5
            let st = soh_learner_forget_reading(ptr, nil, 6, &removed)
            expectStatus("soh_learner_forget_reading(reading = NULL, len = 6)", st, expected)
            if st != kStatusOK && removed != 0 {
                fail("E03", "soh_learner_forget_reading(reading = NULL, len = 6) → \(statusName(st)): OK 以外なのに *out_removed が 0 でない（\(removed)）")
            }
        case "learner_forget_reading_null_empty":
            var l: OpaquePointer? = nil
            guard soh_learner_new(UInt32(SOH_ABI_VERSION), &l) == kStatusOK, let ptr = l else {
                fail("A00", "soh_learner_new が失敗した"); return
            }
            defer { soh_learner_free(ptr) }
            var removed: UInt32 = 0xA5A5_A5A5
            let st = soh_learner_forget_reading(ptr, nil, 0, &removed)
            expectStatus("soh_learner_forget_reading(reading = NULL, len = 0)", st, expected)
            if st == kStatusOK && removed != 0 {
                fail("X:value", "空読みの forget_reading removed: 期待 0 実際 \(removed)")
            }
        case "learner_forget_reading_invalid_utf8":
            var l: OpaquePointer? = nil
            guard soh_learner_new(UInt32(SOH_ABI_VERSION), &l) == kStatusOK, let ptr = l else {
                fail("A00", "soh_learner_new が失敗した"); return
            }
            defer { soh_learner_free(ptr) }
            var bad: [UInt8] = [0xFF, 0xFE]
            var removed: UInt32 = 0xA5A5_A5A5
            let st = bad.withUnsafeMutableBufferPointer { p in
                soh_learner_forget_reading(ptr, p.baseAddress, p.count, &removed)
            }
            expectStatus("soh_learner_forget_reading(invalid_utf8)", st, expected)
            if st != kStatusOK && removed != 0 {
                fail("E03", "soh_learner_forget_reading(invalid_utf8) → \(statusName(st)): OK 以外なのに *out_removed が 0 でない（\(removed)）")
            }
        case "learner_clear_null_learner":
            let st = soh_learner_clear(nil)
            expectStatus("soh_learner_clear(learner = NULL)", st, expected)
        case "learner_stats_null_learner":
            var out = sentinelLearnerStats()
            let st = soh_learner_stats(nil, &out)
            expectStatus("soh_learner_stats(learner = NULL)", st, expected)
            if st != kStatusOK && !isZeroed(out) {
                fail("E03", "soh_learner_stats(learner = NULL) → \(statusName(st)): OK 以外なのに SohLearnerStats がゼロで埋められていない")
            }
        case "learner_stats_null_out":
            var l: OpaquePointer? = nil
            guard soh_learner_new(UInt32(SOH_ABI_VERSION), &l) == kStatusOK, let ptr = l else {
                fail("A00", "soh_learner_new が失敗した"); return
            }
            defer { soh_learner_free(ptr) }
            let st = soh_learner_stats(ptr, nil)
            expectStatus("soh_learner_stats(out = NULL)", st, expected)
        case "learner_concurrent":
            probeLearnerConcurrent(threads: Int(number("threads", 6)), iterations: Int(number("iterations", 40)))
        case "engine_free_null":
            soh_engine_free(nil)
        case "session_free_null":
            soh_session_free(nil)
        case "many_sessions":
            probeManySessions(count: Int(number("count", 1000)))
        case "engine_churn":
            probeEngineChurn(count: Int(number("count", 1000)))
        case "concurrent":
            probeConcurrent(threads: Int(number("threads", 6)), iterations: Int(number("iterations", 100)))
        case "deterministic":
            probeDeterministic(keys: args["keys"] as! String)
        default:
            guard let s = session(step.session) else { return }
            switch call {
            case "handle_key_null_event":
                var out = sentinelResponse()
                let st = soh_session_handle_key(s.ptr, nil, &out)
                expectStatus("soh_session_handle_key(event = NULL)", st, expected)
                if st != kStatusOK {
                    checkZeroed("soh_session_handle_key(event = NULL)", out)
                    checkUnchangedAfterError(s, "soh_session_handle_key(event = NULL)")
                }
            case "handle_key_null_out":
                var ev = makeKey(kind: UInt32(truncatingIfNeeded: number("kind", UInt64(kKeyEnter))),
                                 codepoint: UInt32(truncatingIfNeeded: number("codepoint", 0)),
                                 modifiers: UInt32(truncatingIfNeeded: number("modifiers", 0)))
                let st = soh_session_handle_key(s.ptr, &ev, nil)
                expectStatus("soh_session_handle_key(\(describe(ev)), out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_handle_key(out = NULL)")
            case "commit_null_out":
                let st = soh_session_commit(s.ptr, nil)
                expectStatus("soh_session_commit(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_commit(out = NULL)")
            case "cancel_null_out":
                let st = soh_session_cancel(s.ptr, nil)
                expectStatus("soh_session_cancel(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_cancel(out = NULL)")
            case "snapshot_null_out":
                let st = soh_session_snapshot(s.ptr, nil)
                expectStatus("soh_session_snapshot(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_snapshot(out = NULL)")
            case "select_null_out", "choose_null_out":
                let listID = s.last?.listID ?? 0
                let candidateID = s.currentList.last?.id ?? 1
                let st = call == "select_null_out"
                    ? soh_session_select_candidate(s.ptr, listID == 0 ? 1 : listID, candidateID, nil)
                    : soh_session_choose_candidate(s.ptr, listID == 0 ? 1 : listID, candidateID, nil)
                expectStatus("soh_session_\(call == "select_null_out" ? "select" : "choose")_candidate(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "\(call)")
            case "candidate_null_out":
                let st = soh_session_candidate(s.ptr, 0, nil)
                expectStatus("soh_session_candidate(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_candidate(out = NULL)")
            case "segment_null_out":
                let st = soh_session_segment(s.ptr, 0, nil)
                expectStatus("soh_session_segment(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_segment(out = NULL)")
            case "set_mode_null_out":
                let other = s.mode == kModeHiragana ? kModeDirect : kModeHiragana
                let st = soh_session_set_input_mode(s.ptr, other, nil)
                expectStatus("soh_session_set_input_mode(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_set_input_mode(out = NULL)")
            case "reconvert_null_out":
                var text = Array("にほんご".utf8)
                let st = text.withUnsafeMutableBufferPointer { p in
                    soh_session_reconvert(s.ptr, p.baseAddress, p.count, nil)
                }
                expectStatus("soh_session_reconvert(out = NULL)", st, expected)
                checkUnchangedAfterError(s, "soh_session_reconvert(out = NULL)")
            case "reconvert_null_text":
                // A NULL text with a non-zero length.
                var out = sentinelResponse()
                let st = soh_session_reconvert(s.ptr, nil, 12, &out)
                expectStatus("soh_session_reconvert(text = NULL, len = 12)", st, expected)
                if st != kStatusOK {
                    checkZeroed("soh_session_reconvert(text = NULL, len = 12)", out)
                    checkUnchangedAfterError(s, "soh_session_reconvert(text = NULL, len = 12)")
                }
            case "reconvert_null_empty":
                // A NULL text with length 0 is an empty string (contract 5).
                var out = sentinelResponse()
                let st = soh_session_reconvert(s.ptr, nil, 0, &out)
                expectStatus("soh_session_reconvert(text = NULL, len = 0)", st, expected)
                if st != kStatusOK {
                    checkZeroed("soh_session_reconvert(text = NULL, len = 0)", out)
                    checkUnchangedAfterError(s, "soh_session_reconvert(text = NULL, len = 0)")
                }
            case "set_context_null_text":
                let st = soh_session_set_context(s.ptr, 1, nil, 12)
                expectStatus("soh_session_set_context(text = NULL, len = 12)", st, expected)
                checkViewFrozen(s, "soh_session_set_context(text = NULL, len = 12)")
            case "set_context_null_empty":
                let st = soh_session_set_context(s.ptr, 1, nil, 0)
                expectStatus("soh_session_set_context(text = NULL, len = 0)", st, expected)
                checkViewFrozen(s, "soh_session_set_context(text = NULL, len = 0)")
            case "set_lm_detach":
                let st = soh_session_set_lm(s.ptr, nil)
                expectStatus("soh_session_set_lm(lm = NULL)", st, expected)
                checkViewFrozen(s, "soh_session_set_lm(lm = NULL)")
            case "raw_mode":
                let mode = UInt32(truncatingIfNeeded: number("mode", 0))
                let pre = s.last
                let seen = Set(s.lists.keys)
                let (_, r) = doSetMode(s, mode, expected: expected)
                checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
            case "raw_key":
                let ev = makeKey(kind: UInt32(truncatingIfNeeded: number("kind", 0)),
                                 codepoint: UInt32(truncatingIfNeeded: number("codepoint", 0)),
                                 modifiers: UInt32(truncatingIfNeeded: number("modifiers", 0)))
                let pre = s.last
                let seen = Set(s.lists.keys)
                // When the case says the event must be accepted, it is checked against
                // the transition table like any other key. When the contract leaves the
                // status open, only the shape of the response is checked.
                let (_, r) = doKey(s, ev, raw: expected != [kStatusOK], expected: expected)
                checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
            case "borrow_check":
                probeBorrow(s, makeKey(kind: UInt32(truncatingIfNeeded: number("kind", UInt64(kKeyLeft))),
                                       codepoint: UInt32(truncatingIfNeeded: number("codepoint", 0)),
                                       modifiers: UInt32(truncatingIfNeeded: number("modifiers", 0))))
            default:
                fail("R01", "実行器の誤り: 未対応の ffi 呼び出し \(call)")
            }
        }
    }

    private func bytes(_ s: SohStr) -> [UInt8] {
        var problem: String? = nil
        return copyBorrowed(s, problem: &problem)
    }

    /// Contract 4.8: a file that cannot be opened or is not a dictionary gives
    /// SOH_STATUS_DICTIONARY and no engine. The files are written by the runner
    /// into a fresh temporary directory and removed afterwards.
    private func probeDictionary(kind: String, abi: UInt32, expected: Set<Int32>) {
        let fm = FileManager.default
        let dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("soh-acceptance-\(getpid())-\(UInt32.random(in: 0...UInt32.max))")
        do {
            try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
        } catch {
            fail("R01", "実行器の誤り: 一時ディレクトリを作れない")
            return
        }
        defer { try? fm.removeItem(atPath: dir) }
        var pathBytes: [UInt8] = []
        var passNull = false
        switch kind {
        case "missing":
            pathBytes = Array((dir as NSString).appendingPathComponent("no-such-dictionary.bin").utf8)
        case "garbage":
            let p = (dir as NSString).appendingPathComponent("garbage.bin")
            var rng = SplitMix64(seed: 0x50_48_44_49_43_54)
            var data = Data(capacity: 8192)
            for _ in 0..<8192 { data.append(UInt8(truncatingIfNeeded: rng.next())) }
            fm.createFile(atPath: p, contents: data)
            pathBytes = Array(p.utf8)
        case "empty":
            let p = (dir as NSString).appendingPathComponent("empty.bin")
            fm.createFile(atPath: p, contents: Data())
            pathBytes = Array(p.utf8)
        case "directory":
            pathBytes = Array(dir.utf8)
        case "invalid_utf8":
            pathBytes = Array(dir.utf8) + [0x2F, 0xFF, 0xFE, 0x2E, 0x62, 0x69, 0x6E]
        case "empty_path":
            pathBytes = []
        default:
            passNull = true
        }
        var e: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
        let st: Int32
        if kind == "null_nonzero" {
            // A null pointer with a length that is not zero (contract 5).
            st = soh_engine_new_with_dictionary(abi, nil, 8, &e)
        } else if passNull {
            st = soh_engine_new_with_dictionary(abi, nil, 0, &e)
        } else {
            var buffer = pathBytes.isEmpty ? [UInt8(0)] : pathBytes
            st = buffer.withUnsafeMutableBufferPointer { p in
                soh_engine_new_with_dictionary(abi, p.baseAddress, pathBytes.count, &e)
            }
        }
        let what = "soh_engine_new_with_dictionary(abi_version = \(abi), path = \(kind))"
        expectStatus(what, st, expected)
        if st == kStatusOK {
            if let e = e { soh_engine_free(e) }
        } else if e != nil {
            fail("E03", "\(what) → \(statusName(st)): OK 以外なのに *out_engine が NULL になっていない")
        }
    }

    /// Contract 4.11 & 6: soh_lm_open validation order (null -> ABI version -> UTF-8 -> model file)
    /// and zeroing of *out_lm on non-OK return.
    private func probeLm(kind: String, abi: UInt32, expected: Set<Int32>) {
        let fm = FileManager.default
        let dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("soh-acceptance-lm-\(getpid())-\(UInt32.random(in: 0...UInt32.max))")
        do {
            try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
        } catch {
            fail("R01", "実行器の誤り: 一時ディレクトリを作れない")
            return
        }
        defer { try? fm.removeItem(atPath: dir) }
        var pathBytes: [UInt8] = []
        var passNull = false
        switch kind {
        case "missing":
            pathBytes = Array((dir as NSString).appendingPathComponent("no-such-model.sohlm").utf8)
        case "garbage":
            let p = (dir as NSString).appendingPathComponent("garbage.sohlm")
            var rng = SplitMix64(seed: 0x50_48_4C_4D_5F_31)
            var data = Data(capacity: 4096)
            for _ in 0..<4096 { data.append(UInt8(truncatingIfNeeded: rng.next())) }
            fm.createFile(atPath: p, contents: data)
            pathBytes = Array(p.utf8)
        case "empty":
            let p = (dir as NSString).appendingPathComponent("empty.sohlm")
            fm.createFile(atPath: p, contents: Data())
            pathBytes = Array(p.utf8)
        case "directory":
            pathBytes = Array(dir.utf8)
        case "invalid_utf8":
            pathBytes = Array(dir.utf8) + [0x2F, 0xFF, 0xFE, 0x2E, 0x73, 0x6F, 0x68, 0x6C, 0x6D]
        case "empty_path":
            pathBytes = []
        default:
            passNull = true
        }
        var lm: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
        let st: Int32
        if kind == "null_nonzero" {
            st = soh_lm_open(abi, nil, 8, &lm)
        } else if passNull {
            st = soh_lm_open(abi, nil, 0, &lm)
        } else {
            var buffer = pathBytes.isEmpty ? [UInt8(0)] : pathBytes
            st = buffer.withUnsafeMutableBufferPointer { p in
                soh_lm_open(abi, p.baseAddress, pathBytes.count, &lm)
            }
        }
        let what = "soh_lm_open(abi_version = \(abi), path = \(kind))"
        expectStatus(what, st, expected)
        if st == kStatusOK {
            if let lm = lm { soh_lm_free(lm) }
        } else if lm != nil {
            fail("E03", "\(what) → \(statusName(st)): OK 以外なのに *out_lm が NULL になっていない")
        }
    }

    /// Contract 4.12, 5 & 6: soh_learner_{open,save,delete}_file validation order,
    /// storage error codes, and zeroing of *out_learner on non-OK return.
    private func probeLearnerFile(op: String, kind: String, abi: UInt32, expected: Set<Int32>) {
        let fm = FileManager.default
        let dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("soh-acceptance-learn-\(getpid())-\(UInt32.random(in: 0...UInt32.max))")
        do {
            try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
        } catch {
            fail("R01", "実行器の誤り: 一時ディレクトリを作れない")
            return
        }
        defer { try? fm.removeItem(atPath: dir) }
        var pathBytes: [UInt8] = []
        var passNull = false
        switch kind {
        case "missing":
            pathBytes = Array((dir as NSString).appendingPathComponent("no-such-store.sohlearn").utf8)
        case "garbage":
            let p = (dir as NSString).appendingPathComponent("garbage.sohlearn")
            var rng = SplitMix64(seed: 0x50_48_4C_52_4E_31)
            var data = Data(capacity: 256)
            for _ in 0..<256 { data.append(UInt8(truncatingIfNeeded: rng.next())) }
            fm.createFile(atPath: p, contents: data)
            pathBytes = Array(p.utf8)
        case "empty":
            let p = (dir as NSString).appendingPathComponent("empty.sohlearn")
            fm.createFile(atPath: p, contents: Data())
            pathBytes = Array(p.utf8)
        case "directory":
            pathBytes = Array(dir.utf8)
        case "invalid_utf8":
            pathBytes = Array(dir.utf8) + [0x2F, 0xFF, 0xFE, 0x2E, 0x73, 0x6F, 0x68, 0x6C, 0x65, 0x61, 0x72, 0x6E]
        case "empty_path":
            pathBytes = []
        default:
            passNull = true
        }

        if op == "open" {
            var l: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
            let st: Int32
            if kind == "null_nonzero" {
                st = soh_learner_open_file(abi, nil, 8, &l)
            } else if passNull {
                st = soh_learner_open_file(abi, nil, 0, &l)
            } else {
                var buffer = pathBytes.isEmpty ? [UInt8(0)] : pathBytes
                st = buffer.withUnsafeMutableBufferPointer { p in
                    soh_learner_open_file(abi, p.baseAddress, pathBytes.count, &l)
                }
            }
            let what = "soh_learner_open_file(abi_version = \(abi), path = \(kind))"
            expectStatus(what, st, expected)
            if st == kStatusOK {
                if let l = l { soh_learner_free(l) }
            } else if l != nil {
                fail("E03", "\(what) → \(statusName(st)): OK 以外なのに *out_learner が NULL になっていない")
            }
            return
        }

        if op == "save" {
            var tmp: OpaquePointer? = nil
            guard soh_learner_new(UInt32(SOH_ABI_VERSION), &tmp) == kStatusOK, let learner = tmp else {
                fail("A00", "soh_learner_new が失敗した"); return
            }
            defer { soh_learner_free(learner) }
            let st: Int32
            if kind == "null_nonzero" {
                st = soh_learner_save_file(learner, nil, 8)
            } else if passNull {
                st = soh_learner_save_file(learner, nil, 0)
            } else {
                var buffer = pathBytes.isEmpty ? [UInt8(0)] : pathBytes
                st = buffer.withUnsafeMutableBufferPointer { p in
                    soh_learner_save_file(learner, p.baseAddress, pathBytes.count)
                }
            }
            expectStatus("soh_learner_save_file(path = \(kind))", st, expected)
            return
        }

        // delete
        let st: Int32
        if kind == "null_nonzero" {
            st = soh_learner_delete_file(nil, 8)
        } else if passNull {
            st = soh_learner_delete_file(nil, 0)
        } else {
            var buffer = pathBytes.isEmpty ? [UInt8(0)] : pathBytes
            st = buffer.withUnsafeMutableBufferPointer { p in
                soh_learner_delete_file(p.baseAddress, pathBytes.count)
            }
        }
        expectStatus("soh_learner_delete_file(path = \(kind))", st, expected)
    }

    /// Contract 6: SohLearner is thread-safe across concurrent sessions and
    /// background saves. Smoke check (not a formal proof).
    private func probeLearnerConcurrent(threads: Int, iterations: Int) {
        guard let eng = engine else {
            fail("R01", "ケースの誤り: エンジンがない")
            return
        }
        guard let dir = ensureLearnerDir() else { return }
        let savePath = (dir as NSString).appendingPathComponent("concurrent.sohlearn")
        var lp: OpaquePointer? = nil
        let stNew = soh_learner_new(UInt32(SOH_ABI_VERSION), &lp)
        guard stNew == kStatusOK, let learner = lp else {
            fail("A00", "soh_learner_new が \(statusName(stNew))")
            return
        }
        defer { soh_learner_free(learner) }

        let lock = NSLock()
        var problems: [String] = []
        let engBits = UInt(bitPattern: eng)
        let learnerBits = UInt(bitPattern: learner)
        let pathBytes = Array(savePath.utf8)

        DispatchQueue.concurrentPerform(iterations: threads) { t in
            let sharedEng = OpaquePointer(bitPattern: engBits)
            let sharedLearner = OpaquePointer(bitPattern: learnerBits)
            if t == 0 {
                // Background save + stats thread
                for i in 0..<iterations {
                    var stats = SohLearnerStats()
                    let s1 = soh_learner_stats(sharedLearner, &stats)
                    let s2 = pathBytes.withUnsafeBufferPointer { buf in
                        soh_learner_save_file(sharedLearner, buf.baseAddress, buf.count)
                    }
                    if s1 != kStatusOK || s2 != kStatusOK {
                        lock.lock()
                        if problems.count < 10 { problems.append("保存スレッド \(i) 回目: stats=\(statusName(s1)) save=\(statusName(s2))") }
                        lock.unlock()
                    }
                }
                return
            }
            var sp: OpaquePointer? = nil
            let sst = soh_session_new(sharedEng, &sp)
            guard sst == kStatusOK, let ptr = sp else {
                lock.lock(); problems.append("スレッド \(t): soh_session_new が \(statusName(sst))"); lock.unlock()
                return
            }
            defer { soh_session_free(ptr) }
            if soh_session_set_learner(ptr, sharedLearner) != kStatusOK
                || soh_session_set_features(ptr, kFeaturePersonalLearning) != kStatusOK {
                lock.lock(); problems.append("スレッド \(t): learner/feature 設定失敗"); lock.unlock()
                return
            }
            for i in 0..<iterations {
                var out = SohResponse()
                var bad = false
                for u in "kanji".unicodeScalars {
                    var ev = charKey(u)
                    if soh_session_handle_key(ptr, &ev, &out) != kStatusOK { bad = true }
                }
                var space = makeKey(kind: kKeySpace)
                if soh_session_handle_key(ptr, &space, &out) != kStatusOK { bad = true }
                if i % 3 == 0 && out.candidate_count >= 2 {
                    var cand = SohCandidate()
                    if soh_session_candidate(ptr, 1, &cand) == kStatusOK {
                        if soh_session_select_candidate(ptr, out.candidate_list_id, cand.id, &out) != kStatusOK { bad = true }
                    }
                }
                var enter = makeKey(kind: kKeyEnter)
                if soh_session_handle_key(ptr, &enter, &out) != kStatusOK { bad = true }
                if bad || out.state != kStateIdle {
                    lock.lock()
                    if problems.count < 10 { problems.append("スレッド \(t) の \(i) 回目でエラーまたは非 IDLE") }
                    lock.unlock()
                    break
                }
            }
        }
        // Final save and reload verification
        let finalSave = pathBytes.withUnsafeBufferPointer { buf in
            soh_learner_save_file(learner, buf.baseAddress, buf.count)
        }
        if finalSave != kStatusOK {
            problems.append("最終保存が \(statusName(finalSave))")
        } else {
            var reloaded: OpaquePointer? = nil
            let stOpen = pathBytes.withUnsafeBufferPointer { buf in
                soh_learner_open_file(UInt32(SOH_ABI_VERSION), buf.baseAddress, buf.count, &reloaded)
            }
            if stOpen != kStatusOK || reloaded == nil {
                problems.append("並行保存後の再読込が \(statusName(stOpen))")
            } else {
                var stats = SohLearnerStats()
                if soh_learner_stats(reloaded, &stats) != kStatusOK || stats.unigram_count == 0 {
                    problems.append("再読込後の stats が不正（unigram=\(stats.unigram_count)）")
                }
                soh_learner_free(reloaded)
            }
        }
        for p in problems.prefix(10) { fail("X:concurrent", p) }
    }

    /// Contract 4.8: the label is a short name owned by the engine.
    private func probeLabel() {
        guard let e = engine else {
            fail("R01", "ケースの誤り: エンジンがない")
            return
        }
        var out = sentinelStr()
        let st = soh_engine_dictionary_label(e, &out)
        guard st == kStatusOK else {
            fail("E01", "soh_engine_dictionary_label: 期待 OK 実際 \(statusName(st))")
            return
        }
        var problem: String? = nil
        let first = copyBorrowed(out, problem: &problem)
        if let p = problem { fail("X:label", "辞書の名前の記述子が不正: \(p)") }
        guard let text = decodeUTF8(first), !text.isEmpty else {
            fail("X:label", "辞書の名前が空、または UTF-8 として不正（\(first.count) バイト）")
            return
        }
        if text.unicodeScalars.count > 200 || text.unicodeScalars.contains(where: { isControlCharacter($0.value) }) {
            fail("X:label", "辞書の名前が短い名前でない（\(text.unicodeScalars.count) スカラー値、または制御文字を含む）")
        }
        // The text is owned by the engine: it survives session work and a second call.
        if let s = session("label") {
            for u in "kanji".unicodeScalars { doKey(s, charKey(u)) }
            doKey(s, makeKey(kind: kKeySpace))
            doCommit(s)
        }
        var again = sentinelStr()
        let st2 = soh_engine_dictionary_label(e, &again)
        if st2 != kStatusOK || bytes(again) != first || bytes(out) != first {
            fail("X:label", "辞書の名前が、セッションの操作や 2 回目の呼び出しの後で変わった（最初: \(show(text))）")
        }
    }

    /// Contract 5: borrowed text stays valid across soh_session_snapshot,
    /// soh_session_candidate and soh_session_segment. The response, every
    /// candidate and every segment are read again through the original pointers
    /// after many such calls.
    private func probeBorrow(_ s: Sess, _ ev: SohKeyEvent) {
        var e = ev
        var out = SohResponse()
        let st = soh_session_handle_key(s.ptr, &e, &out)
        guard st == kStatusOK else {
            fail("E01", "soh_session_handle_key(\(describe(ev))): 期待 OK 実際 \(statusName(st))")
            return
        }
        let copied = Resp(out)
        let commit0 = bytes(out.commit)
        let preedit0 = bytes(out.preedit)

        var firstSnapshot = SohResponse()
        let sst = soh_session_snapshot(s.ptr, &firstSnapshot)
        guard sst == kStatusOK else {
            fail("A06", "soh_session_snapshot が \(statusName(sst)) を返した")
            return
        }
        let snapshotPreedit0 = bytes(firstSnapshot.preedit)

        var rawCandidates: [SohCandidate] = []
        var candidateCopies: [(text: [UInt8], reading: [UInt8])] = []
        var rawSegments: [SohSegment] = []
        var segmentCopies: [(text: [UInt8], reading: [UInt8])] = []
        let count = min(out.candidate_count, 256)
        let segmentCount = min(out.segment_count, 256)
        for _ in 0..<3 {
            for i in 0..<count {
                var c = SohCandidate()
                if soh_session_candidate(s.ptr, i, &c) == kStatusOK {
                    rawCandidates.append(c)
                    candidateCopies.append((bytes(c.text), bytes(c.reading)))
                }
            }
            for i in 0..<segmentCount {
                var g = SohSegment()
                if soh_session_segment(s.ptr, i, &g) == kStatusOK {
                    rawSegments.append(g)
                    segmentCopies.append((bytes(g.text), bytes(g.reading)))
                }
            }
            var c = SohCandidate()
            _ = soh_session_candidate(s.ptr, count, &c)
            _ = soh_session_candidate(s.ptr, UInt32.max, &c)
            var g = SohSegment()
            _ = soh_session_segment(s.ptr, segmentCount, &g)
            _ = soh_session_segment(s.ptr, UInt32.max, &g)
            var again = SohResponse()
            _ = soh_session_snapshot(s.ptr, &again)
        }

        if bytes(out.commit) != commit0 || bytes(out.preedit) != preedit0 {
            fail("B01", "snapshot / candidate / segment の後で、直前の応答の借用文字列の内容が変わった（preedit = \(show(decodeUTF8(preedit0)))）")
        }
        if bytes(firstSnapshot.preedit) != snapshotPreedit0 {
            fail("B01", "candidate / segment / snapshot の後で、先に取った snapshot の借用文字列の内容が変わった")
        }
        for (i, c) in rawCandidates.enumerated() where bytes(c.text) != candidateCopies[i].text || bytes(c.reading) != candidateCopies[i].reading {
            fail("B01", "他の候補、文節、snapshot を読んだ後で、候補の借用文字列の内容が変わった（\(show(decodeUTF8(candidateCopies[i].text)))）")
            break
        }
        for (i, g) in rawSegments.enumerated() where bytes(g.text) != segmentCopies[i].text || bytes(g.reading) != segmentCopies[i].reading {
            fail("B01", "他の候補、文節、snapshot を読んだ後で、文節の借用文字列の内容が変わった（\(show(decodeUTF8(segmentCopies[i].text)))）")
            break
        }
        observe(s, copied, .key(ev))
    }

    private func typeText(_ s: Sess, _ text: String) {
        for u in text.unicodeScalars { doKey(s, charKey(u)) }
    }

    private func probeManySessions(count: Int) {
        var list: [Sess] = []
        for i in 0..<count {
            guard let s = createSession("#\(i)") else { return }
            list.append(s)
        }
        for (i, s) in list.enumerated() {
            typeText(s, i % 2 == 0 ? "ka" : "ni")
        }
        for (i, s) in list.enumerated() {
            let want = i % 2 == 0 ? "か" : "に"
            if !same(s.last?.preedit, want) {
                fail("X:many_sessions", "セッション \(i) の preedit: 期待 \(show(want)) 実際 \(show(s.last?.preedit))")
            }
            typeText(s, "nji")
        }
        for (i, s) in list.enumerated() {
            let want = i % 2 == 0 ? "かんじ" : "にんじ"
            if !same(s.last?.preedit, want) {
                fail("X:many_sessions", "セッション \(i) の preedit: 期待 \(show(want)) 実際 \(show(s.last?.preedit))")
            }
            if i % 3 == 0 { doKey(s, makeKey(kind: kKeySpace)) }
        }
        for (i, s) in list.enumerated() {
            let shown = s.last?.preedit
            let (_, r) = doCommit(s)
            if i % 3 != 0 {
                let want = i % 2 == 0 ? "かんじ" : "にんじ"
                if !same(r?.commit, want) {
                    fail("X:many_sessions", "セッション \(i) の commit: 期待 \(show(want)) 実際 \(show(r?.commit))")
                }
            } else if !same(r?.commit, shown) {
                fail("X:many_sessions", "セッション \(i) の commit: 期待（表示していた文字列）\(show(shown)) 実際 \(show(r?.commit))")
            }
        }
        // Release in an order unrelated to creation order.
        for i in stride(from: 0, to: count, by: 2) {
            soh_session_free(list[i].ptr)
            list[i].ptr = nil
            sessions["#\(i)"] = nil
        }
        for i in stride(from: count - 1, through: 0, by: -1) where i % 2 == 1 {
            soh_session_free(list[i].ptr)
            list[i].ptr = nil
            sessions["#\(i)"] = nil
        }
    }

    /// Contract 3: sessions stay valid after their engine is released.
    private func probeEngineChurn(count: Int) {
        for i in 0..<count {
            var e: OpaquePointer? = nil
            var st = soh_engine_new(UInt32(SOH_ABI_VERSION), &e)
            guard st == kStatusOK, let eng = e else {
                fail("X:engine_churn", "\(i) 回目の soh_engine_new が \(statusName(st))")
                return
            }
            var p: OpaquePointer? = nil
            st = soh_session_new(eng, &p)
            soh_engine_free(eng)
            guard st == kStatusOK, let ptr = p else {
                fail("X:engine_churn", "\(i) 回目の soh_session_new が \(statusName(st))")
                return
            }
            let s = Sess(name: "churn", ptr: ptr)
            var out = SohResponse()
            if soh_session_snapshot(ptr, &out) == kStatusOK { observe(s, Resp(out), .create) }
            if i % 50 == 0 {
                typeText(s, "nihongo")
                let (_, r) = doKey(s, makeKey(kind: kKeySpace))
                if r == nil || !same(r?.preedit, "日本語") {
                    fail("X:engine_churn", "エンジン解放後の変換（\(i) 回目）の表示が \(show("日本語")) でない: \(show(r?.preedit))")
                }
                let (_, c) = doKey(s, makeKey(kind: kKeyEnter))
                if !same(c?.commit, "日本語") {
                    fail("X:engine_churn", "エンジン解放後の確定（\(i) 回目）: 期待 \(show("日本語")) 実際 \(show(c?.commit))")
                }
            } else {
                typeText(s, "ka")
                let (_, c) = doKey(s, makeKey(kind: kKeyEnter))
                if !same(c?.commit, "か") {
                    fail("X:engine_churn", "エンジン解放後の確定（\(i) 回目）: 期待 \(show("か")) 実際 \(show(c?.commit))")
                }
            }
            soh_session_free(ptr)
            s.ptr = nil
            if failureCount > 20 { return }
        }
    }

    /// Everything a conversion shows: the segments and the candidates of each one.
    private func conversionShape(_ s: Sess) -> [String] {
        var out: [String] = []
        guard let start = s.last, start.state == kStateConverting else { return ["変換中でない"] }
        doKey(s, makeKey(kind: kKeyHome))
        for i in 0..<Int(start.segmentCount) {
            let g = i < s.segments.count ? s.segments[i] : nil
            let texts = s.currentList.map { $0.text ?? "?" }.joined(separator: ",")
            out.append("\(g?.reading ?? "?")→\(g?.text ?? "?")[\(texts)]")
            doKey(s, makeKey(kind: kKeyRight))
        }
        return out
    }

    /// Contract 4.2: without learning or context, the same reading always gives
    /// the same segments and the same candidate order — in a later conversion,
    /// in another session, and with another engine built the same way.
    private func probeDeterministic(keys: String) {
        func convert(_ s: Sess) -> [String] {
            typeText(s, keys)
            doKey(s, makeKey(kind: kKeySpace))
            return conversionShape(s)
        }
        guard let a = session("det-A") else { return }
        let first = convert(a)
        doKey(a, makeKey(kind: kKeyEnter))
        // Selecting other candidates and committing them must not change what
        // the next conversion shows (no learning).
        typeText(a, keys)
        doKey(a, makeKey(kind: kKeySpace))
        doKey(a, makeKey(kind: kKeySpace))
        doKey(a, makeKey(kind: kKeySpace))
        doKey(a, makeKey(kind: kKeyEnter))
        let second = convert(a)
        doKey(a, makeKey(kind: kKeyEscape))
        doKey(a, makeKey(kind: kKeyEscape))
        guard let b = session("det-B") else { return }
        let third = convert(b)
        doCancel(b)
        var e: OpaquePointer? = nil
        var fourth = first
        if soh_engine_new(UInt32(SOH_ABI_VERSION), &e) == kStatusOK, let eng = e {
            var p: OpaquePointer? = nil
            if soh_session_new(eng, &p) == kStatusOK, let ptr = p {
                let c = Sess(name: "det-C", ptr: ptr)
                var out = SohResponse()
                if soh_session_snapshot(ptr, &out) == kStatusOK { observe(c, Resp(out), .create) }
                fourth = convert(c)
                soh_session_free(ptr)
                c.ptr = nil
            }
            soh_engine_free(eng)
        } else {
            fail("A00", "2 個目の soh_engine_new が失敗した")
        }
        for (name, other) in [("別の候補を選んで確定した後の変換", second), ("別のセッション", third), ("別のエンジン", fourth)] where other != first {
            fail("X:deterministic", "\(show(keys)) の変換が \(name) で違う。最初: \(first.joined(separator: " ｜ ")) / 今回: \(other.joined(separator: " ｜ "))")
        }
    }

    /// Contract 6: different sessions may be used from different threads at the
    /// same time, and the engine is immutable. This is a smoke check, not a
    /// proof of thread safety.
    private func probeConcurrent(threads: Int, iterations: Int) {
        guard let eng = engine else {
            fail("R01", "ケースの誤り: エンジンがない")
            return
        }
        // Keys and the display right after Space, from the required examples (4.4).
        let words: [(keys: String, first: String)] = [
            ("nihongo", "日本語"), ("kanji", "漢字"), ("kousuruhitsuyougaaru", "こうする必要がある"),
            ("yoshinoya", "𠮷野家"), ("sushi", "寿司"), ("henyo", "へにょ"),
            ("kyouhaishaniiku", "今日は医者に行く"), ("3nin", "3人"),
        ]
        let lock = NSLock()
        var problems: [String] = []
        let engineBits = UInt(bitPattern: eng)
        DispatchQueue.concurrentPerform(iterations: threads) { t in
            let word = words[t % words.count]
            let shared = OpaquePointer(bitPattern: engineBits)
            var p: OpaquePointer? = nil
            let st = soh_session_new(shared, &p)
            guard st == kStatusOK, let ptr = p else {
                lock.lock(); problems.append("スレッド \(t): soh_session_new が \(statusName(st))"); lock.unlock()
                return
            }
            var local: [String] = []
            for i in 0..<iterations {
                var out = SohResponse()
                var bad = false
                for u in word.keys.unicodeScalars {
                    var ev = charKey(u)
                    if soh_session_handle_key(ptr, &ev, &out) != kStatusOK { bad = true }
                }
                var space = makeKey(kind: kKeySpace)
                if soh_session_handle_key(ptr, &space, &out) != kStatusOK { bad = true }
                let shown = decodeUTF8(self.bytes(out.preedit))
                var enter = makeKey(kind: kKeyEnter)
                if soh_session_handle_key(ptr, &enter, &out) != kStatusOK { bad = true }
                let committed = decodeUTF8(self.bytes(out.commit))
                if bad || !same(shown, word.first) || !same(committed, word.first) || out.state != kStateIdle {
                    if local.count < 3 {
                        local.append("スレッド \(t) の \(i) 回目（\(word.keys)）: 期待 \(show(word.first)) 表示 \(show(shown)) 確定 \(show(committed))\(bad ? "、OK 以外の戻り値あり" : "")")
                    }
                }
            }
            soh_session_free(ptr)
            if !local.isEmpty {
                lock.lock(); problems.append(contentsOf: local); lock.unlock()
            }
        }
        for p in problems.prefix(10) { fail("X:concurrent", p) }
    }

    // MARK: Fuzz

    private enum FuzzAction {
        case key(SohKeyEvent)
        case commit
        case cancel
        case snapshot
        case selectValid
        case chooseValid
        case selectStale
        case toggleMode
        case reconvert(String)

        var text: String {
            switch self {
            case .key(let ev): return describe(ev)
            case .commit: return "commit()"
            case .cancel: return "cancel()"
            case .snapshot: return "snapshot()"
            case .selectValid: return "select(valid)"
            case .chooseValid: return "choose(valid)"
            case .selectStale: return "select(stale)"
            case .toggleMode: return "set_input_mode(toggle)"
            case .reconvert(let t): return "reconvert(\(t.unicodeScalars.count) スカラー値)"
            }
        }
    }

    private static let romajiLetters = Array("aaaiiiuuueeeoookkssttnnnnhhmmyyrrwggzzddbbppjfcxlqv'-,.0123456789!?()[]/~:;".unicodeScalars)
    /// Spellings contract 4.3 guarantees, each of which leaves nothing
    /// unfinished except a lone n. Used by the profiles that compare the preedit
    /// with what the typed keys must show.
    private static let syllables: [String] = [
        "a", "i", "u", "e", "o", "ka", "ki", "ku", "ke", "ko", "sa", "shi", "si", "su", "se", "so",
        "ta", "chi", "ti", "tsu", "tu", "te", "to", "na", "ni", "nu", "ne", "no", "n", "nn", "n'",
        "ha", "hi", "fu", "hu", "he", "ho", "ma", "mi", "mu", "me", "mo", "ya", "yu", "yo",
        "ra", "ri", "ru", "re", "ro", "wa", "wo", "ga", "gi", "gu", "ge", "go", "za", "ji", "zi", "zu",
        "da", "di", "du", "de", "do", "ba", "bi", "bu", "be", "bo", "pa", "pi", "pu", "pe", "po",
        "kya", "kyu", "kyo", "sha", "sya", "shu", "sho", "cha", "tya", "chu", "cho", "ja", "zya", "jya",
        "nya", "nyo", "hyo", "myu", "ryo", "gya", "byo", "pyu", "tte", "kko", "ssa", "ppu", "tcha", "tchi",
        "xa", "la", "xtu", "ltu", "xyo", "-", ",", ".", "!", "?", "(", ")", "[", "]", "/", "~", ":", ";",
        "fa", "fi", "fe", "fo", "she", "che", "je", "thi", "dhi", "wi", "we", "va", "vi", "vu", "ve", "vo",
        "0", "3", "10", "2026", "3.5", "1,000", "10:30", "3-5", "1/2", "3.", "5,",
        "@", "#", "%", "+", "=",
        "nihongo", "kanji", "kousuruhitsuyougaaru", "posuta-wosuru", "kyouhaishaniiku",
        "watashinonamaehanakanodesu", "yoshinoya", "sushi", "henyo", "3nin",
    ]
    private static let uppercaseWords: [String] = ["Mac", "GitHub", "README.md", "A4", "No.1", "OK", "X-1"]
    private static let sentences: [String] = [
        "kousuruhitsuyougaaru", "kyouhaishaniiku", "watashinonamaehanakanodesu", "posuta-wosuru",
        "kanjinihongo", "sushikanji", "nihongonokanji", "yoshinoyasushi", "3ninkanji",
    ]
    private static let reconvertTexts: [String] = ["にほんご", "カンジ", "日本語", "漢字", "すし", "ぽすたー", "abc", "3にん", ""]

    func runFuzz(_ step: Step) {
        let args = step.args
        let seed = (args["seed"] as! NSNumber).uint64Value
        let count = (args["count"] as! NSNumber).intValue
        let profile = args["profile"] as! String
        guard let s = session(step.session) else { return }
        var rng = SplitMix64(seed: seed)
        var recent: [String] = []
        var pending: [SohKeyEvent] = []
        let base = step.label
        let before = failureCount
        var reported = false

        // What the typed keys must show (check M01). `typedPrefix` is text that is
        // already fixed, `typedKeys` the keys typed after it, and `typedClean`
        // says that nothing else has touched the composition.
        var typedPrefix = ""
        var typedKeys = ""
        var typedClean = false

        func navKey() -> SohKeyEvent {
            let kind = rng.pick([kKeyTab, kKeyLeft, kKeyRight, kKeyUp, kKeyDown, kKeyDeleteForward, kKeyHome, kKeyEnd, kKeyOther])
            return makeKey(kind: kind, modifiers: rng.below(4) == 0 ? kModShift : 0)
        }
        func controlTableKey() -> SohKeyEvent {
            let ch = rng.pick(Array("hdbfaepnmiojkl;:".unicodeScalars))
            var mods = kModControl
            if (ch == ";" || ch == ":") && rng.below(2) == 0 { mods |= kModShift }
            if rng.below(8) == 0 { mods |= kModCapsLock }
            return charKey(ch, modifiers: mods)
        }
        func modifiedKey() -> SohKeyEvent {
            let kinds = [kKeyChar, kKeySpace, kKeyEnter, kKeyEscape, kKeyBackspace, kKeyTab, kKeyLeft, kKeyRight,
                         kKeyUp, kKeyDown, kKeyDeleteForward, kKeyHome, kKeyEnd, kKeyOther]
            let kind = rng.pick(kinds)
            var mods = rng.pick([kModControl, kModOption, kModCommand, kModControl | kModOption, kModCommand | kModShift,
                                 kModCommand | kModCapsLock, kModControl | kModShift])
            if rng.below(4) == 0 { mods |= kModShift }
            let cp: UInt32 = kind == kKeyChar ? rng.pick(Harness.romajiLetters).value : 0
            return makeKey(kind: kind, codepoint: cp, modifiers: mods)
        }

        func nextKeysProfile() -> FuzzAction {
            // In direct mode nothing composes; go back to hiragana soon.
            if s.mode == kModeDirect && rng.below(3) == 0 { return .toggleMode }
            let roll = rng.below(100)
            switch roll {
            case 0..<44:
                return .key(charKey(rng.pick(Harness.romajiLetters)))
            case 44..<49:
                let cp = UInt32(0x21 + rng.below(0x7E - 0x21 + 1))
                let upper = cp >= 0x41 && cp <= 0x5A
                return .key(makeKey(kind: kKeyChar, codepoint: cp, modifiers: upper ? kModShift : 0))
            case 49..<58:
                return .key(makeKey(kind: kKeySpace))
            case 58..<61:
                return .key(makeKey(kind: kKeySpace, modifiers: kModShift))
            case 61..<66:
                return .key(makeKey(kind: kKeyEnter))
            case 66..<71:
                return .key(makeKey(kind: kKeyBackspace))
            case 71..<74:
                return .key(makeKey(kind: kKeyEscape))
            case 74..<82:
                return .key(navKey())
            case 82..<88:
                return .key(controlTableKey())
            case 88..<92:
                return .key(modifiedKey())
            case 92:
                return .commit
            case 93:
                return .cancel
            case 94:
                return .snapshot
            case 95, 96:
                return rng.below(2) == 0 ? .selectValid : .chooseValid
            case 97:
                return .selectStale
            case 98:
                return .toggleMode
            default:
                return .reconvert(rng.pick(Harness.reconvertTexts))
            }
        }

        func convertingAction(_ roll: Int) -> FuzzAction? {
            switch roll {
            case 0..<14: return .key(makeKey(kind: kKeySpace))
            case 14..<19: return .key(makeKey(kind: kKeyDown))
            case 19..<24: return .key(makeKey(kind: kKeyUp))
            case 24..<27: return .key(makeKey(kind: kKeySpace, modifiers: kModShift))
            case 27..<37: return .key(makeKey(kind: kKeyLeft))
            case 37..<47: return .key(makeKey(kind: kKeyRight))
            case 47..<50: return .key(makeKey(kind: rng.below(2) == 0 ? kKeyHome : kKeyEnd))
            case 50..<57: return .key(makeKey(kind: kKeyLeft, modifiers: kModShift))
            case 57..<64: return .key(makeKey(kind: kKeyRight, modifiers: kModShift))
            case 64..<67: return .key(charKey(rng.below(2) == 0 ? "i" : "o", modifiers: kModControl))
            case 67..<73: return .key(charKey(rng.pick(Array("jkl;:".unicodeScalars)), modifiers: kModControl))
            case 73..<79: return .selectValid
            case 79..<84: return .chooseValid
            case 84..<86: return .selectStale
            case 86..<93: return .key(makeKey(kind: kKeyEnter))
            case 93..<96: return .key(makeKey(kind: kKeyEscape))
            case 96..<98: return .key(makeKey(kind: kKeyBackspace))
            default: return nil
            }
        }

        func queue(_ word: String) -> FuzzAction {
            pending = word.unicodeScalars.map { charKey($0) }
            return .key(pending.removeFirst())
        }

        func nextTypingProfile() -> FuzzAction {
            if !pending.isEmpty { return .key(pending.removeFirst()) }
            let state = s.last?.state ?? kStateIdle
            let roll = rng.below(100)
            if state == kStateConverting {
                switch roll {
                case 0..<25: return .key(makeKey(kind: kKeySpace))
                case 25..<32: return .key(makeKey(kind: kKeyDown))
                case 32..<39: return .key(makeKey(kind: kKeyUp))
                case 39..<43: return .key(makeKey(kind: kKeySpace, modifiers: kModShift))
                case 43..<63: return .key(makeKey(kind: kKeyEnter))
                case 63..<70: return .key(makeKey(kind: kKeyEscape))
                case 70..<74: return .key(makeKey(kind: kKeyBackspace))
                case 74..<80: return .selectValid
                case 80..<84: return .chooseValid
                case 84..<86: return .selectStale
                default: break
                }
            } else {
                switch roll {
                case 0..<12: return .key(makeKey(kind: kKeySpace))
                case 12..<18: return .key(makeKey(kind: kKeyEnter))
                case 18..<21: return .key(makeKey(kind: kKeyBackspace))
                case 21..<22: return .key(makeKey(kind: kKeyEscape))
                case 22..<23: return .commit
                case 23..<26: return queue(rng.pick(Harness.uppercaseWords))
                default: break
                }
            }
            return queue(rng.pick(Harness.syllables))
        }

        func nextEditingProfile() -> FuzzAction {
            if !pending.isEmpty { return .key(pending.removeFirst()) }
            let state = s.last?.state ?? kStateIdle
            let roll = rng.below(100)
            if state == kStateConverting {
                return .key(makeKey(kind: rng.pick([kKeyEscape, kKeyEscape, kKeyBackspace, kKeyEnter])))
            }
            if state == kStateComposing {
                switch roll {
                case 0..<14: return .key(makeKey(kind: kKeyLeft, modifiers: rng.below(5) == 0 ? kModShift : 0))
                case 14..<24: return .key(makeKey(kind: kKeyRight, modifiers: rng.below(5) == 0 ? kModShift : 0))
                case 24..<28: return .key(makeKey(kind: kKeyHome))
                case 28..<32: return .key(makeKey(kind: kKeyEnd))
                case 32..<42: return .key(makeKey(kind: kKeyBackspace))
                case 42..<50: return .key(makeKey(kind: kKeyDeleteForward))
                case 50..<58: return .key(charKey(rng.pick(Array("hdbfae".unicodeScalars)), modifiers: kModControl))
                case 58..<61: return .key(makeKey(kind: rng.pick([kKeyTab, kKeyUp, kKeyDown, kKeyOther])))
                case 61..<64: return .key(makeKey(kind: kKeyEnter))
                case 64..<67: return .key(makeKey(kind: kKeySpace))
                case 67..<68: return .key(makeKey(kind: kKeyEscape))
                case 68..<69: return .commit
                case 69..<71: return .key(charKey(rng.pick(Array("jkl;:".unicodeScalars)), modifiers: kModControl))
                case 71..<76: return .key(charKey(rng.pick(Harness.romajiLetters)))
                default: break
                }
            }
            return queue(rng.pick(Harness.syllables))
        }

        func nextSegmentsProfile() -> FuzzAction {
            if !pending.isEmpty { return .key(pending.removeFirst()) }
            let state = s.last?.state ?? kStateIdle
            let roll = rng.below(100)
            if state == kStateConverting {
                if let a = convertingAction(roll) { return a }
                return .key(charKey(rng.pick(Array("ks3.@".unicodeScalars))))
            }
            if state == kStateComposing {
                switch roll {
                case 0..<70: return .key(makeKey(kind: kKeySpace))
                case 70..<78: return .key(charKey(rng.pick(Array("jkl;:".unicodeScalars)), modifiers: kModControl))
                case 78..<82: return .key(makeKey(kind: kKeyEnter))
                default: return queue(rng.pick(Harness.syllables))
                }
            }
            if roll < 6 { return .reconvert(rng.pick(Harness.reconvertTexts)) }
            if roll < 70 { return queue(rng.pick(Harness.sentences)) }
            return queue(rng.pick(Harness.syllables) + rng.pick(Harness.syllables) + rng.pick(Harness.syllables))
        }

        /// M01: after a whole syllable, the preedit is what the keys must show.
        func checkTyped(_ what: String, _ actual: String?, fixed: Bool) {
            guard typedClean, let model = modelTyped(typedKeys) else { return }
            let want = typedPrefix + (fixed ? model.fixed : model.display)
            if !same(actual, want) {
                fail("M01", "\(what): 期待（打鍵 \(show(typedKeys)) から）\(show(want)) 実際 \(show(actual))")
            }
        }

        for i in 0..<count {
            let action: FuzzAction
            switch profile {
            case "typing": action = nextTypingProfile()
            case "editing": action = nextEditingProfile()
            case "segments": action = nextSegmentsProfile()
            default: action = nextKeysProfile()
            }
            recent.append(action.text)
            if recent.count > 14 { recent.removeFirst() }
            stepLabel = "\(base) #\(i) \(action.text)"
            let pre = s.last
            switch action {
            case .key(let ev):
                let (_, r) = doKey(s, ev)
                if profile == "typing", let p = pre, let r = r {
                    let key = classify(ev)
                    if case .char(let cp) = key.op, let u = Unicode.Scalar(cp), s.mode == kModeHiragana {
                        if p.state != kStateComposing {
                            typedPrefix = ""
                            typedKeys = ""
                            typedClean = p.state == kStateIdle || startsComposition(cp)
                        }
                        typedKeys.unicodeScalars.append(u)
                        if pending.isEmpty && r.state == kStateComposing {
                            checkTyped("音節を打ち終えた後の preedit", r.preedit, fixed: false)
                        }
                    } else if p.state == kStateComposing {
                        switch key.op {
                        case .enter:
                            checkTyped("Enter の commit", r.commit, fixed: true)
                            typedClean = false
                        case .space:
                            if r.state == kStateConverting {
                                checkTyped("Space で変換した読み", s.segments.compactMap { $0.reading }.joined(), fixed: true)
                            }
                        default:
                            typedClean = false
                        }
                    } else if p.state == kStateConverting, r.state == kStateComposing {
                        // Back to the reading: it is fixed text now. Only a plain
                        // kana reading is carried on, so that no rule about symbols
                        // and digits across the boundary is assumed.
                        typedPrefix = r.preedit ?? ""
                        typedKeys = ""
                        typedClean = typedClean && isPureKana(typedPrefix)
                    } else if r.state != kStateConverting {
                        typedClean = false
                    }
                }
            case .commit:
                let (_, r) = doCommit(s)
                if profile == "typing", let p = pre, p.state == kStateComposing {
                    checkTyped("soh_session_commit の commit", r?.commit, fixed: true)
                }
                typedClean = false
            case .cancel:
                doCancel(s)
                typedClean = false
            case .snapshot:
                doSnapshot(s)
            case .selectValid, .chooseValid:
                var choose = false
                if case .chooseValid = action { choose = true }
                if let cur = s.last, cur.count > 0, !s.currentList.isEmpty {
                    let c = s.currentList[rng.below(s.currentList.count)]
                    doSelect(s, listID: cur.listID, candidateID: c.id, choose: choose)
                } else {
                    doSelect(s, listID: 0x5EED_0000_0000_0001, candidateID: 1, choose: choose, expected: [kStatusStale])
                }
                if s.last?.state != kStateConverting { typedClean = false }
            case .selectStale:
                let current = s.last?.listID ?? 0
                let choose = rng.below(2) == 0
                if let old = s.closedOrder.last, old != current {
                    let id = s.lists[old]?.first?.id ?? 1
                    doSelect(s, listID: old, candidateID: id, choose: choose, expected: [kStatusStale])
                } else {
                    var v: UInt64 = 0x5EED_0000_0000_0002
                    while v == current { v &+= 1 }
                    doSelect(s, listID: v, candidateID: 1, choose: choose, expected: [kStatusStale])
                }
            case .toggleMode:
                doSetMode(s, s.mode == kModeHiragana ? kModeDirect : kModeHiragana)
                typedClean = false
            case .reconvert(let text):
                // 4.7: only an idle session in hiragana mode can start. Whether a
                // reading can be derived for kanji depends on the dictionary, so
                // both results are accepted for those texts; explicit cases pin
                // the required examples.
                let idle = s.last?.state == kStateIdle && s.mode == kModeHiragana
                var expected: Set<Int32> = [kStatusUnsupported]
                if idle && !text.isEmpty {
                    let kanaOnly = text.unicodeScalars.allSatisfy {
                        isHiraganaScalar($0) || ($0.value >= 0x30A1 && $0.value <= 0x30F6) || $0 == "ー" || $0.isASCII
                    }
                    expected = kanaOnly ? [kStatusOK] : [kStatusOK, kStatusUnsupported]
                }
                doReconvert(s, bytes: Array(text.utf8), expected: expected)
                typedClean = false
            }
            if failureCount > before && !reported {
                reported = true
                note("fuzz seed = \(seed) profile = \(profile): 最初の失敗は #\(i)。直近のイベント: \(recent.joined(separator: " → "))")
            }
            if failureCount - before > 60 || fatal { break }
        }
        stepLabel = "\(base) 終了時の commit"
        doCommit(s)
    }
}
