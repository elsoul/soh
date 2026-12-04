// Soh acceptance runner (ABI 6) — case file model and validation.
//
// Case files are JSON written from the contract (docs/architecture/core-boundary.md)
// and the header (include/soh_core.h), never from the implementation. Unknown
// keys are rejected so that a mistyped expectation cannot pass silently.

import Foundation

typealias JSONObject = [String: Any]

struct CaseFileError: Error, CustomStringConvertible {
    let description: String
}

struct Step {
    let index: Int
    let op: String
    let session: String
    let args: JSONObject
    let expect: JSONObject?

    /// Short label used in failure lines. Contains synthetic test input only.
    var label: String {
        var parts = ["step \(index + 1)", op]
        switch op {
        case "key":
            if let k = args["kind"] as? String { parts.append(k) }
            if let c = args["char"] as? String { parts.append("'\(c)'") }
            if let cp = args["codepoint"] as? NSNumber { parts.append(String(format: "U+%04X", cp.uint32Value)) }
            if let m = args["mods"] as? [String], !m.isEmpty { parts.append("+" + m.joined(separator: "+")) }
        case "type":
            if let t = args["text"] as? String {
                parts.append(t.count > 24 ? "'\(t.prefix(24))…'" : "'\(t)'")
            }
            if let n = args["repeat"] as? NSNumber { parts.append("x\(n.intValue)") }
        case "ffi":
            if let c = args["call"] as? String { parts.append(c) }
        case "select", "choose", "move_to":
            if let t = args["text"] as? String { parts.append("'\(t)'") }
            if let i = args["index"] { parts.append("index \(i)") }
        case "select_raw":
            parts.append("\(args["fn"] ?? "select") list=\(args["list"] ?? "?") id=\(args["id"] ?? "?")")
        case "segment", "focus_to":
            if let i = args["index"] { parts.append("index \(i)") }
        case "resize_to":
            if let t = args["reading"] as? String { parts.append("'\(t)'") }
        case "set_mode":
            if let m = args["mode"] { parts.append("\(m)") }
        case "set_features":
            if let f = args["features"] as? [String] { parts.append(f.isEmpty ? "NONE" : f.joined(separator: "+")) }
            if let b = args["bits"] as? NSNumber { parts.append(String(format: "bits=0x%X", b.uint32Value)) }
        case "set_context":
            if let sc = args["scope"] as? NSNumber { parts.append("scope=\(sc.uint64Value)") }
            if let t = args["text"] as? String {
                parts.append(t.count > 16 ? "'\(t.prefix(16))…'" : "'\(t)'")
            }
            if let n = args["repeat"] as? NSNumber { parts.append("x\(n.intValue)") }
            if args["bytes"] != nil { parts.append("bytes") }
        case "reconvert":
            if let t = args["text"] as? String { parts.append(t.count > 16 ? "'\(t.prefix(16))…'" : "'\(t)'") }
            if args["bytes"] != nil { parts.append("bytes") }
        case "walk":
            if let v = args["via"] as? String { parts.append(v) }
        case "learner_new", "learner_free", "set_learner", "learner_save", "learner_open",
             "learner_forget_last", "learner_forget_reading", "learner_clear", "learner_stats":
            if let l = args["learner"] as? String { parts.append(l) }
            if let f = args["file"] as? String { parts.append(f) }
            if let r = args["reading"] as? String { parts.append("'\(r)'") }
        case "learner_delete":
            if let f = args["file"] as? String { parts.append(f) }
        default:
            break
        }
        if session != "A" { parts.append("@\(session)") }
        return parts.joined(separator: " ")
    }
}

struct TestCase {
    let file: String
    let suite: String
    let id: String
    let purpose: String
    let contract: [String]
    let basis: String
    let timeout: Double
    let steps: [Step]
    let final: [String: JSONObject]
}

struct CaseFile {
    let path: String
    let suite: String
    let title: String
    let cases: [TestCase]
}

enum Schema {
    static let version = 2

    static let fileKeys: Set<String> = [
        "schema", "suite", "title", "origin", "terms", "method", "created", "context", "notes", "cases",
    ]
    static let caseKeys: Set<String> = [
        "id", "purpose", "contract", "basis", "note", "timeout_s", "steps", "final",
    ]
    static let bases: Set<String> = ["explicit", "standard", "derived", "robustness"]
    static let commonStepKeys: Set<String> = ["op", "session", "expect", "note", "remember"]
    static let opKeys: [String: Set<String>] = [
        "key": ["kind", "char", "codepoint", "mods", "repeat"],
        "type": ["text", "repeat", "mods"],
        "commit": [],
        "cancel": [],
        "snapshot": [],
        "select": ["text", "index"],
        "choose": ["text", "index"],
        "select_all": [],
        "select_raw": ["list", "id", "fn", "name"],
        "move_to": ["text", "via"],
        "walk": ["via", "presses"],
        "candidate": ["index"],
        "segment": ["index"],
        "resize_to": ["reading"],
        "focus_to": ["index"],
        "set_mode": ["mode"],
        "set_features": ["features", "bits"],
        "set_context": ["scope", "text", "bytes", "repeat", "prefix", "suffix"],
        "clear_context": [],
        "clear_adaptation": [],
        "learner_new": ["learner", "abi"],
        "learner_free": ["learner"],
        "set_learner": ["learner"],
        "learner_save": ["learner", "file", "check_perms"],
        "learner_open": ["learner", "file", "abi"],
        "learner_delete": ["file"],
        "learner_forget_last": ["learner"],
        "learner_forget_reading": ["learner", "reading", "bytes"],
        "learner_clear": ["learner"],
        "learner_stats": ["learner"],
        "reconvert": ["text", "bytes"],
        "new_session": [],
        "free_session": [],
        "free_engine": [],
        "ffi": ["call", "abi", "kind", "codepoint", "modifiers", "count", "threads", "iterations", "mode", "path", "keys"],
        "fuzz": ["seed", "count", "profile"],
    ]
    static let expectKeys: Set<String> = [
        "status", "status_any_of", "handled", "state", "state_any_of",
        "commit", "commit_any_of", "preedit", "preedit_any_of",
        "preedit_len_utf16", "caret_utf16", "focus_start_utf16", "focus_len_utf16",
        "candidate_count", "candidate_count_min", "selected_index", "selected_text", "selected_source",
        "first_candidate", "first_candidate_source", "candidates_include", "candidates_exclude", "candidates_reading",
        "candidates_groups", "candidates_exact",
        "list_id", "same_list_as", "different_list_from", "same_selection_as",
        "unchanged", "value", "value_min",
        "unigram_count", "unigram_count_min", "pair_count", "pair_count_min",
        "revision", "revision_gt", "revision_eq",
        "segment_count", "focused_segment", "segments", "segment_readings",
        "focused_text", "focused_reading",
        "input_mode", "flags",
    ]
    static let finalKeys: Set<String> = [
        "committed", "committed_any_of", "client", "state", "preedit", "input_mode",
    ]
    static let keyKinds: Set<String> = [
        "char", "space", "enter", "escape", "backspace", "tab",
        "left", "right", "up", "down", "delete_forward", "home", "end", "other",
    ]
    static let modes: Set<String> = ["HIRAGANA", "DIRECT"]
    static let flags: Set<String> = ["SHOW_CANDIDATES", "RECONVERTING"]
    static let features: Set<String> = ["WORK_CONTEXT", "SESSION_ADAPTATION", "LM_RERANK", "PERSONAL_LEARNING"]
    static let sources: Set<String> = [
        "BASE_VOCABULARY", "COMPOSED", "KANA_FALLBACK", "KATAKANA_FALLBACK",
        "EPHEMERAL_VOCABULARY", "CHARACTER_FORM",
    ]
    static let rawFns: Set<String> = ["select", "choose"]
    static let dictionaryPaths: Set<String> = [
        "missing", "garbage", "empty", "directory", "invalid_utf8", "null", "empty_path", "null_nonzero",
    ]
    static let mods: Set<String> = ["shift", "control", "option", "command", "caps_lock"]
    static let states: Set<String> = ["IDLE", "COMPOSING", "CONVERTING"]
    static let statuses: Set<String> = [
        "OK", "INVALID_ARGUMENT", "PANIC", "POISONED", "ABI_MISMATCH", "STALE", "DICTIONARY", "UNSUPPORTED", "MODEL", "STORAGE",
    ]
    static let listIDKinds: Set<String> = ["zero", "nonzero", "same", "new"]
    static let vias: Set<String> = ["space", "down", "shift_space", "up"]
    static let rawLists: Set<String> = ["current", "previous", "bogus", "zero", "remembered"]
    static let ffiCalls: Set<String> = [
        "abi_version", "engine_new_bad_abi", "engine_new_null_out",
        "session_new_null_engine", "session_new_null_out",
        "handle_key_null_session", "handle_key_null_event", "handle_key_null_out",
        "commit_null_session", "commit_null_out",
        "cancel_null_session", "cancel_null_out",
        "snapshot_null_session", "snapshot_null_out",
        "select_null_session", "select_null_out",
        "choose_null_session", "choose_null_out",
        "candidate_null_session", "candidate_null_out",
        "segment_null_session", "segment_null_out",
        "set_mode_null_session", "set_mode_null_out",
        "set_features_null_session",
        "set_context_null_session", "set_context_null_text", "set_context_null_empty",
        "clear_context_null_session", "clear_adaptation_null_session",
        "lm_open", "lm_open_bad_abi", "lm_open_null_out",
        "lm_label_null_lm", "lm_label_null_both", "lm_free_null",
        "set_lm_null_session", "set_lm_detach",
        "learner_new_bad_abi", "learner_new_null_out",
        "learner_open", "learner_open_bad_abi", "learner_open_null_out",
        "learner_save_null_learner", "learner_save_path",
        "learner_delete_path",
        "learner_free_null",
        "set_learner_null_session",
        "learner_forget_last_null_learner", "learner_forget_last_null_out",
        "learner_forget_reading_null_learner", "learner_forget_reading_null_out",
        "learner_forget_reading_null_nonzero", "learner_forget_reading_null_empty",
        "learner_forget_reading_invalid_utf8",
        "learner_clear_null_learner",
        "learner_stats_null_learner", "learner_stats_null_out",
        "learner_concurrent",
        "reconvert_null_session", "reconvert_null_out", "reconvert_null_text", "reconvert_null_empty",
        "label", "label_null_engine", "label_null_out",
        "engine_dict", "engine_dict_bad_abi", "engine_dict_null_out",
        "engine_free_null", "session_free_null",
        "raw_key", "raw_mode", "borrow_check", "many_sessions", "engine_churn", "concurrent",
        "deterministic",
    ]
    static let fuzzProfiles: Set<String> = ["keys", "typing", "editing", "segments"]
}

private func requireString(_ o: JSONObject, _ key: String, _ ctx: String) throws -> String {
    guard let v = o[key] as? String, !v.isEmpty else {
        throw CaseFileError(description: "\(ctx): \"\(key)\" must be a non-empty string")
    }
    return v
}

private func checkKeys(_ o: JSONObject, _ allowed: Set<String>, _ ctx: String) throws {
    for k in o.keys where !allowed.contains(k) {
        throw CaseFileError(description: "\(ctx): unknown key \"\(k)\"")
    }
}

private func checkStringArray(_ v: Any?, _ ctx: String, allowed: Set<String>? = nil) throws {
    guard let a = v as? [String] else {
        throw CaseFileError(description: "\(ctx): must be an array of strings")
    }
    if let allowed = allowed {
        for s in a where !allowed.contains(s) {
            throw CaseFileError(description: "\(ctx): unknown value \"\(s)\"")
        }
    }
}

private func isNumber(_ v: Any?) -> Bool {
    guard let n = v as? NSNumber else { return false }
    return CFGetTypeID(n) != CFBooleanGetTypeID()
}

private func validateExpect(_ e: JSONObject, _ ctx: String) throws {
    try checkKeys(e, Schema.expectKeys, ctx)
    for (k, v) in e {
        let c = "\(ctx).\(k)"
        switch k {
        case "status":
            guard let s = v as? String, Schema.statuses.contains(s) else {
                throw CaseFileError(description: "\(c): unknown status")
            }
        case "status_any_of":
            try checkStringArray(v, c, allowed: Schema.statuses)
        case "state":
            guard let s = v as? String, Schema.states.contains(s) else {
                throw CaseFileError(description: "\(c): unknown state")
            }
        case "state_any_of":
            try checkStringArray(v, c, allowed: Schema.states)
        case "commit", "preedit", "selected_text", "first_candidate", "candidates_reading",
             "same_list_as", "different_list_from", "same_selection_as", "focused_text", "focused_reading":
            guard v is String else { throw CaseFileError(description: "\(c): must be a string") }
        case "commit_any_of", "preedit_any_of", "candidates_include", "candidates_exclude",
             "candidates_exact", "segments", "segment_readings":
            try checkStringArray(v, c)
        case "candidates_groups":
            guard let groups = v as? [[String]], groups.count >= 2, groups.allSatisfy({ !$0.isEmpty }) else {
                throw CaseFileError(description: "\(c): must be two or more non-empty arrays of strings")
            }
        case "flags":
            try checkStringArray(v, c, allowed: Schema.flags)
        case "input_mode":
            guard let s = v as? String, Schema.modes.contains(s) else {
                throw CaseFileError(description: "\(c): unknown input mode")
            }
        case "first_candidate_source", "selected_source":
            guard let s = v as? String, Schema.sources.contains(s) else {
                throw CaseFileError(description: "\(c): unknown candidate source")
            }
        case "handled", "preedit_len_utf16", "caret_utf16", "focus_start_utf16", "focus_len_utf16",
             "candidate_count", "candidate_count_min", "value", "value_min",
             "unigram_count", "unigram_count_min", "pair_count", "pair_count_min", "revision",
             "segment_count", "focused_segment":
            guard isNumber(v) else { throw CaseFileError(description: "\(c): must be a number") }
        case "revision_gt", "revision_eq":
            if !(isNumber(v) || v is String) {
                throw CaseFileError(description: "\(c): must be a number or remembered revision name")
            }
        case "selected_index":
            if let s = v as? String {
                guard s == "last" else { throw CaseFileError(description: "\(c): must be a number or \"last\"") }
            } else if !isNumber(v) {
                throw CaseFileError(description: "\(c): must be a number or \"last\"")
            }
        case "list_id":
            guard let s = v as? String, Schema.listIDKinds.contains(s) else {
                throw CaseFileError(description: "\(c): must be one of \(Schema.listIDKinds.sorted())")
            }
        case "unchanged":
            guard let n = v as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID(), n.boolValue else {
                throw CaseFileError(description: "\(c): must be true when present")
            }
        default:
            break
        }
    }
}

private func validateStep(_ raw: JSONObject, index: Int, _ ctx: String) throws -> Step {
    let c = "\(ctx) step \(index + 1)"
    let op = try requireString(raw, "op", c)
    guard let opKeys = Schema.opKeys[op] else {
        throw CaseFileError(description: "\(c): unknown op \"\(op)\"")
    }
    try checkKeys(raw, opKeys.union(Schema.commonStepKeys), "\(c) (\(op))")
    let session = (raw["session"] as? String) ?? "A"
    var expect: JSONObject? = nil
    if let e = raw["expect"] {
        guard let eo = e as? JSONObject else {
            throw CaseFileError(description: "\(c): \"expect\" must be an object")
        }
        try validateExpect(eo, "\(c) expect")
        expect = eo
    }
    switch op {
    case "key":
        let kind = try requireString(raw, "kind", c)
        guard Schema.keyKinds.contains(kind) else {
            throw CaseFileError(description: "\(c): unknown key kind \"\(kind)\"")
        }
        if kind == "char" {
            let hasChar = raw["char"] != nil
            let hasCP = raw["codepoint"] != nil
            guard hasChar != hasCP else {
                throw CaseFileError(description: "\(c): a char key needs exactly one of \"char\" or \"codepoint\"")
            }
            if hasChar {
                guard let s = raw["char"] as? String, s.unicodeScalars.count == 1 else {
                    throw CaseFileError(description: "\(c): \"char\" must be one Unicode scalar")
                }
            } else if !isNumber(raw["codepoint"]) {
                throw CaseFileError(description: "\(c): \"codepoint\" must be a number")
            }
        } else if raw["char"] != nil || raw["codepoint"] != nil {
            throw CaseFileError(description: "\(c): only char keys carry a character")
        }
        if let m = raw["mods"] { try checkStringArray(m, "\(c) mods", allowed: Schema.mods) }
        if let r = raw["repeat"], !isNumber(r) {
            throw CaseFileError(description: "\(c): \"repeat\" must be a number")
        }
    case "type":
        _ = try requireString(raw, "text", c)
        if let r = raw["repeat"], !isNumber(r) {
            throw CaseFileError(description: "\(c): \"repeat\" must be a number")
        }
        if let m = raw["mods"] { try checkStringArray(m, "\(c) mods", allowed: Schema.mods) }
    case "select", "choose":
        let hasText = raw["text"] != nil
        let hasIndex = raw["index"] != nil
        guard hasText != hasIndex else {
            throw CaseFileError(description: "\(c): \(op) needs exactly one of \"text\" or \"index\"")
        }
        if hasIndex, !(isNumber(raw["index"]) || (raw["index"] as? String) == "last") {
            throw CaseFileError(description: "\(c): \"index\" must be a number or \"last\"")
        }
    case "select_raw":
        let list = try requireString(raw, "list", c)
        guard Schema.rawLists.contains(list) else {
            throw CaseFileError(description: "\(c): unknown list \"\(list)\"")
        }
        let id = try requireString(raw, "id", c)
        guard id == "bogus" || id.hasPrefix("index:") else {
            throw CaseFileError(description: "\(c): \"id\" must be \"bogus\" or \"index:N\"")
        }
        if id.hasPrefix("index:"), Int(id.dropFirst(6)) == nil {
            throw CaseFileError(description: "\(c): \"id\" index is not a number")
        }
        guard expect?["status"] != nil || expect?["status_any_of"] != nil else {
            throw CaseFileError(description: "\(c): select_raw must state the expected status")
        }
        if let fn = raw["fn"] {
            guard let f = fn as? String, Schema.rawFns.contains(f) else {
                throw CaseFileError(description: "\(c): \"fn\" must be one of \(Schema.rawFns.sorted())")
            }
        }
        if list == "remembered" { _ = try requireString(raw, "name", c) }
    case "segment":
        guard let i = raw["index"] else { throw CaseFileError(description: "\(c): segment needs \"index\"") }
        if let s = i as? String {
            guard s == "count" || s == "max" || s == "last" else {
                throw CaseFileError(description: "\(c): \"index\" must be a number, \"count\", \"last\" or \"max\"")
            }
        } else if !isNumber(i) {
            throw CaseFileError(description: "\(c): \"index\" must be a number, \"count\", \"last\" or \"max\"")
        }
    case "resize_to":
        _ = try requireString(raw, "reading", c)
    case "focus_to":
        guard isNumber(raw["index"]) else { throw CaseFileError(description: "\(c): focus_to needs numeric \"index\"") }
    case "set_mode":
        let mode = try requireString(raw, "mode", c)
        guard Schema.modes.contains(mode) else {
            throw CaseFileError(description: "\(c): unknown input mode \"\(mode)\"")
        }
    case "set_features":
        let hasFeatures = raw["features"] != nil
        let hasBits = raw["bits"] != nil
        guard hasFeatures != hasBits else {
            throw CaseFileError(description: "\(c): set_features needs exactly one of \"features\" or \"bits\"")
        }
        if hasFeatures {
            try checkStringArray(raw["features"], "\(c) features", allowed: Schema.features)
        } else if !isNumber(raw["bits"]) {
            throw CaseFileError(description: "\(c): \"bits\" must be a number")
        }
    case "set_context":
        let hasText = raw["text"] != nil
        let hasBytes = raw["bytes"] != nil
        guard hasText != hasBytes else {
            throw CaseFileError(description: "\(c): set_context needs exactly one of \"text\" or \"bytes\"")
        }
        if let sc = raw["scope"], !isNumber(sc) {
            throw CaseFileError(description: "\(c): \"scope\" must be a number")
        }
        if hasText, !(raw["text"] is String) {
            throw CaseFileError(description: "\(c): \"text\" must be a string")
        }
        if let r = raw["repeat"], !isNumber(r) {
            throw CaseFileError(description: "\(c): \"repeat\" must be a number")
        }
        if let p = raw["prefix"], !(p is String) {
            throw CaseFileError(description: "\(c): \"prefix\" must be a string")
        }
        if let s = raw["suffix"], !(s is String) {
            throw CaseFileError(description: "\(c): \"suffix\" must be a string")
        }
        if hasBytes {
            guard let a = raw["bytes"] as? [NSNumber], a.allSatisfy({ $0.intValue >= 0 && $0.intValue <= 255 }) else {
                throw CaseFileError(description: "\(c): \"bytes\" must be an array of byte values")
            }
        }
    case "clear_context", "clear_adaptation":
        break
    case "learner_new":
        if let l = raw["learner"], !(l is String) {
            throw CaseFileError(description: "\(c): \"learner\" must be a string")
        }
        if let a = raw["abi"], !isNumber(a) {
            throw CaseFileError(description: "\(c): \"abi\" must be a number")
        }
    case "learner_free", "learner_forget_last", "learner_clear", "learner_stats":
        if let l = raw["learner"], !(l is String) {
            throw CaseFileError(description: "\(c): \"learner\" must be a string")
        }
    case "set_learner":
        if let l = raw["learner"], !(l is String) {
            throw CaseFileError(description: "\(c): \"learner\" must be a string (or \"none\")")
        }
    case "learner_save":
        _ = try requireString(raw, "file", c)
        if let l = raw["learner"], !(l is String) {
            throw CaseFileError(description: "\(c): \"learner\" must be a string")
        }
        if let cp = raw["check_perms"] {
            guard let n = cp as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() else {
                throw CaseFileError(description: "\(c): \"check_perms\" must be a boolean")
            }
        }
    case "learner_open":
        _ = try requireString(raw, "file", c)
        if let l = raw["learner"], !(l is String) {
            throw CaseFileError(description: "\(c): \"learner\" must be a string")
        }
        if let a = raw["abi"], !isNumber(a) {
            throw CaseFileError(description: "\(c): \"abi\" must be a number")
        }
    case "learner_delete":
        _ = try requireString(raw, "file", c)
    case "learner_forget_reading":
        if let l = raw["learner"], !(l is String) {
            throw CaseFileError(description: "\(c): \"learner\" must be a string")
        }
        let hasReading = raw["reading"] != nil
        let hasBytes = raw["bytes"] != nil
        guard hasReading != hasBytes else {
            throw CaseFileError(description: "\(c): learner_forget_reading needs exactly one of \"reading\" or \"bytes\"")
        }
        if hasReading, !(raw["reading"] is String) {
            throw CaseFileError(description: "\(c): \"reading\" must be a string")
        }
        if hasBytes {
            guard let a = raw["bytes"] as? [NSNumber], a.allSatisfy({ $0.intValue >= 0 && $0.intValue <= 255 }) else {
                throw CaseFileError(description: "\(c): \"bytes\" must be an array of byte values")
            }
        }
    case "reconvert":
        let hasText = raw["text"] != nil
        let hasBytes = raw["bytes"] != nil
        guard hasText != hasBytes else {
            throw CaseFileError(description: "\(c): reconvert needs exactly one of \"text\" or \"bytes\"")
        }
        if hasText, !(raw["text"] is String) {
            throw CaseFileError(description: "\(c): \"text\" must be a string")
        }
        if hasBytes {
            guard let a = raw["bytes"] as? [NSNumber], a.allSatisfy({ $0.intValue >= 0 && $0.intValue <= 255 }) else {
                throw CaseFileError(description: "\(c): \"bytes\" must be an array of byte values")
            }
        }
    case "move_to":
        _ = try requireString(raw, "text", c)
        let via = try requireString(raw, "via", c)
        guard Schema.vias.contains(via) else { throw CaseFileError(description: "\(c): unknown via \"\(via)\"") }
    case "walk":
        let via = try requireString(raw, "via", c)
        guard Schema.vias.contains(via) else { throw CaseFileError(description: "\(c): unknown via \"\(via)\"") }
        if let p = raw["presses"], !(isNumber(p) || (p as? String) == "full") {
            throw CaseFileError(description: "\(c): \"presses\" must be a number or \"full\"")
        }
    case "candidate":
        guard let i = raw["index"] else { throw CaseFileError(description: "\(c): candidate needs \"index\"") }
        if let s = i as? String {
            guard s == "count" || s == "max" || s == "last" else {
                throw CaseFileError(description: "\(c): \"index\" must be a number, \"count\", \"last\" or \"max\"")
            }
        } else if !isNumber(i) {
            throw CaseFileError(description: "\(c): \"index\" must be a number, \"count\", \"last\" or \"max\"")
        }
    case "ffi":
        let call = try requireString(raw, "call", c)
        guard Schema.ffiCalls.contains(call) else {
            throw CaseFileError(description: "\(c): unknown ffi call \"\(call)\"")
        }
        if call == "raw_key" {
            for k in ["kind", "codepoint", "modifiers"] where !isNumber(raw[k]) {
                throw CaseFileError(description: "\(c): raw_key needs numeric \"\(k)\"")
            }
            guard expect?["status"] != nil || expect?["status_any_of"] != nil else {
                throw CaseFileError(description: "\(c): raw_key must state the expected status")
            }
        }
        if call == "raw_mode" {
            guard isNumber(raw["mode"]) else {
                throw CaseFileError(description: "\(c): raw_mode needs numeric \"mode\"")
            }
            guard expect?["status"] != nil || expect?["status_any_of"] != nil else {
                throw CaseFileError(description: "\(c): raw_mode must state the expected status")
            }
        }
        if call == "deterministic" { _ = try requireString(raw, "keys", c) }
        if call == "engine_dict_bad_abi", let path = raw["path"] {
            guard let kind = path as? String, Schema.dictionaryPaths.contains(kind) else {
                throw CaseFileError(description: "\(c): unknown dictionary path kind for engine_dict_bad_abi")
            }
        }
        if call == "engine_dict" || call == "lm_open" || call == "learner_open" || call == "learner_save_path" || call == "learner_delete_path" {
            let path = try requireString(raw, "path", c)
            guard Schema.dictionaryPaths.contains(path) else {
                throw CaseFileError(description: "\(c): unknown path kind \"\(path)\"")
            }
            guard expect?["status"] != nil || expect?["status_any_of"] != nil else {
                throw CaseFileError(description: "\(c): \(call) must state the expected status")
            }
        }
        if call == "lm_open_bad_abi" || call == "learner_open_bad_abi", let path = raw["path"] {
            guard let kind = path as? String, Schema.dictionaryPaths.contains(kind) else {
                throw CaseFileError(description: "\(c): unknown path kind for \(call)")
            }
        }
    case "fuzz":
        guard isNumber(raw["seed"]), isNumber(raw["count"]) else {
            throw CaseFileError(description: "\(c): fuzz needs numeric \"seed\" and \"count\"")
        }
        let profile = try requireString(raw, "profile", c)
        guard Schema.fuzzProfiles.contains(profile) else {
            throw CaseFileError(description: "\(c): unknown fuzz profile \"\(profile)\"")
        }
    default:
        break
    }
    if let r = raw["remember"], !(r is String) {
        throw CaseFileError(description: "\(c): \"remember\" must be a string")
    }
    return Step(index: index, op: op, session: session, args: raw, expect: expect)
}

func loadCaseFile(path: String) throws -> CaseFile {
    let url = URL(fileURLWithPath: path)
    let data: Data
    do {
        data = try Data(contentsOf: url)
    } catch {
        throw CaseFileError(description: "\(path): cannot read (\(error.localizedDescription))")
    }
    let rootAny: Any
    do {
        rootAny = try JSONSerialization.jsonObject(with: data, options: [])
    } catch {
        throw CaseFileError(description: "\(path): invalid JSON (\(error.localizedDescription))")
    }
    guard let root = rootAny as? JSONObject else {
        throw CaseFileError(description: "\(path): top level must be an object")
    }
    let name = url.lastPathComponent
    try checkKeys(root, Schema.fileKeys, name)
    guard let schema = root["schema"] as? NSNumber, schema.intValue == Schema.version else {
        throw CaseFileError(description: "\(name): \"schema\" must be \(Schema.version)")
    }
    let suite = try requireString(root, "suite", name)
    let title = try requireString(root, "title", name)
    // Provenance is mandatory: every example must say where it came from.
    for k in ["origin", "terms", "method", "created", "context"] {
        _ = try requireString(root, k, name)
    }
    guard let rawCases = root["cases"] as? [JSONObject], !rawCases.isEmpty else {
        throw CaseFileError(description: "\(name): \"cases\" must be a non-empty array of objects")
    }
    var cases: [TestCase] = []
    var seen = Set<String>()
    for rc in rawCases {
        let id = try requireString(rc, "id", name)
        let ctx = "\(name) \(id)"
        guard seen.insert(id).inserted else {
            throw CaseFileError(description: "\(ctx): duplicate case id")
        }
        try checkKeys(rc, Schema.caseKeys, ctx)
        let purpose = try requireString(rc, "purpose", ctx)
        guard let contract = rc["contract"] as? [String], !contract.isEmpty else {
            throw CaseFileError(description: "\(ctx): \"contract\" must list at least one clause")
        }
        let basis = try requireString(rc, "basis", ctx)
        guard Schema.bases.contains(basis) else {
            throw CaseFileError(description: "\(ctx): \"basis\" must be one of \(Schema.bases.sorted())")
        }
        guard let rawSteps = rc["steps"] as? [JSONObject], !rawSteps.isEmpty else {
            throw CaseFileError(description: "\(ctx): \"steps\" must be a non-empty array of objects")
        }
        var steps: [Step] = []
        for (i, rs) in rawSteps.enumerated() {
            steps.append(try validateStep(rs, index: i, ctx))
        }
        var final: [String: JSONObject] = [:]
        if let f = rc["final"] {
            guard let fo = f as? [String: JSONObject] else {
                throw CaseFileError(description: "\(ctx): \"final\" must map session names to objects")
            }
            for (sessionName, v) in fo {
                try checkKeys(v, Schema.finalKeys, "\(ctx) final.\(sessionName)")
                for (k, value) in v {
                    if k == "committed_any_of" {
                        try checkStringArray(value, "\(ctx) final.\(sessionName).\(k)")
                    } else if k == "state" {
                        guard let s = value as? String, Schema.states.contains(s) else {
                            throw CaseFileError(description: "\(ctx) final.\(sessionName).state: unknown state")
                        }
                    } else if k == "input_mode" {
                        guard let s = value as? String, Schema.modes.contains(s) else {
                            throw CaseFileError(description: "\(ctx) final.\(sessionName).input_mode: unknown input mode")
                        }
                    } else if !(value is String) {
                        throw CaseFileError(description: "\(ctx) final.\(sessionName).\(k): must be a string")
                    }
                }
            }
            final = fo
        }
        let timeout = (rc["timeout_s"] as? NSNumber)?.doubleValue ?? 120
        cases.append(TestCase(file: path, suite: suite, id: id, purpose: purpose, contract: contract,
                              basis: basis, timeout: timeout, steps: steps, final: final))
    }
    return CaseFile(path: path, suite: suite, title: title, cases: cases)
}

func listCaseFiles(in directory: String) throws -> [String] {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: directory, isDirectory: &isDir) else {
        throw CaseFileError(description: "\(directory): no such file or directory")
    }
    if !isDir.boolValue { return [directory] }
    let names = try fm.contentsOfDirectory(atPath: directory).filter { $0.hasSuffix(".json") }.sorted()
    return names.map { (directory as NSString).appendingPathComponent($0) }
}
