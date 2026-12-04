// Soh acceptance runner (ABI 6) — thin helpers over the C ABI.
//
// Everything here goes through include/soh_core.h only. No core-internal API
// is used, so the runner sees exactly what the macOS host sees.

import Foundation

let kStatusOK = Int32(SOH_STATUS_OK)
let kStatusInvalidArgument = Int32(SOH_STATUS_INVALID_ARGUMENT)
let kStatusPanic = Int32(SOH_STATUS_PANIC)
let kStatusPoisoned = Int32(SOH_STATUS_POISONED)
let kStatusABIMismatch = Int32(SOH_STATUS_ABI_MISMATCH)
let kStatusStale = Int32(SOH_STATUS_STALE)
let kStatusDictionary = Int32(SOH_STATUS_DICTIONARY)
let kStatusUnsupported = Int32(SOH_STATUS_UNSUPPORTED)
let kStatusModel = Int32(SOH_STATUS_MODEL)
let kStatusStorage = Int32(SOH_STATUS_STORAGE)

let kStateIdle = UInt32(SOH_STATE_IDLE)
let kStateComposing = UInt32(SOH_STATE_COMPOSING)
let kStateConverting = UInt32(SOH_STATE_CONVERTING)

let kModeHiragana = UInt32(SOH_INPUT_MODE_HIRAGANA)
let kModeDirect = UInt32(SOH_INPUT_MODE_DIRECT)

let kFlagShowCandidates = UInt32(SOH_RESPONSE_SHOW_CANDIDATES)
let kFlagReconverting = UInt32(SOH_RESPONSE_RECONVERTING)
let kKnownFlags = kFlagShowCandidates | kFlagReconverting

let kFeatureWorkContext = UInt32(SOH_FEATURE_WORK_CONTEXT)
let kFeatureSessionAdaptation = UInt32(SOH_FEATURE_SESSION_ADAPTATION)
let kFeatureLmRerank = UInt32(SOH_FEATURE_LM_RERANK)
let kFeaturePersonalLearning = UInt32(SOH_FEATURE_PERSONAL_LEARNING)
let kKnownFeatures = kFeatureWorkContext | kFeatureSessionAdaptation | kFeatureLmRerank | kFeaturePersonalLearning

let kSourceBaseVocabulary = UInt32(SOH_CANDIDATE_SOURCE_BASE_VOCABULARY)
let kSourceComposed = UInt32(SOH_CANDIDATE_SOURCE_COMPOSED)
let kSourceKanaFallback = UInt32(SOH_CANDIDATE_SOURCE_KANA_FALLBACK)
let kSourceKatakanaFallback = UInt32(SOH_CANDIDATE_SOURCE_KATAKANA_FALLBACK)
let kSourceEphemeralVocabulary = UInt32(SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY)
let kSourceCharacterForm = UInt32(SOH_CANDIDATE_SOURCE_CHARACTER_FORM)

let kKeyChar = UInt32(SOH_KEY_CHAR)
let kKeySpace = UInt32(SOH_KEY_SPACE)
let kKeyEnter = UInt32(SOH_KEY_ENTER)
let kKeyEscape = UInt32(SOH_KEY_ESCAPE)
let kKeyBackspace = UInt32(SOH_KEY_BACKSPACE)
let kKeyTab = UInt32(SOH_KEY_TAB)
let kKeyLeft = UInt32(SOH_KEY_LEFT)
let kKeyRight = UInt32(SOH_KEY_RIGHT)
let kKeyUp = UInt32(SOH_KEY_UP)
let kKeyDown = UInt32(SOH_KEY_DOWN)
let kKeyDeleteForward = UInt32(SOH_KEY_DELETE_FORWARD)
let kKeyHome = UInt32(SOH_KEY_HOME)
let kKeyEnd = UInt32(SOH_KEY_END)
let kKeyOther = UInt32(SOH_KEY_OTHER)

let kModShift = UInt32(SOH_MOD_SHIFT)
let kModControl = UInt32(SOH_MOD_CONTROL)
let kModOption = UInt32(SOH_MOD_OPTION)
let kModCommand = UInt32(SOH_MOD_COMMAND)
let kModCapsLock = UInt32(SOH_MOD_CAPS_LOCK)
let kModCommandLike = kModControl | kModOption | kModCommand

let keyKindByName: [String: UInt32] = [
    "char": kKeyChar, "space": kKeySpace, "enter": kKeyEnter, "escape": kKeyEscape,
    "backspace": kKeyBackspace, "tab": kKeyTab, "left": kKeyLeft, "right": kKeyRight,
    "up": kKeyUp, "down": kKeyDown, "delete_forward": kKeyDeleteForward,
    "home": kKeyHome, "end": kKeyEnd, "other": kKeyOther,
]
let modByName: [String: UInt32] = [
    "shift": kModShift, "control": kModControl, "option": kModOption,
    "command": kModCommand, "caps_lock": kModCapsLock,
]
let statusByName: [String: Int32] = [
    "OK": kStatusOK, "INVALID_ARGUMENT": kStatusInvalidArgument, "PANIC": kStatusPanic,
    "POISONED": kStatusPoisoned, "ABI_MISMATCH": kStatusABIMismatch, "STALE": kStatusStale,
    "DICTIONARY": kStatusDictionary, "UNSUPPORTED": kStatusUnsupported, "MODEL": kStatusModel,
    "STORAGE": kStatusStorage,
]
let stateByName: [String: UInt32] = [
    "IDLE": kStateIdle, "COMPOSING": kStateComposing, "CONVERTING": kStateConverting,
]
let modeByName: [String: UInt32] = ["HIRAGANA": kModeHiragana, "DIRECT": kModeDirect]
let flagByName: [String: UInt32] = [
    "SHOW_CANDIDATES": kFlagShowCandidates, "RECONVERTING": kFlagReconverting,
]
let featureByName: [String: UInt32] = [
    "WORK_CONTEXT": kFeatureWorkContext, "SESSION_ADAPTATION": kFeatureSessionAdaptation,
    "LM_RERANK": kFeatureLmRerank, "PERSONAL_LEARNING": kFeaturePersonalLearning,
]
let sourceByName: [String: UInt32] = [
    "BASE_VOCABULARY": kSourceBaseVocabulary,
    "COMPOSED": kSourceComposed,
    "KANA_FALLBACK": kSourceKanaFallback,
    "KATAKANA_FALLBACK": kSourceKatakanaFallback,
    "EPHEMERAL_VOCABULARY": kSourceEphemeralVocabulary,
    "CHARACTER_FORM": kSourceCharacterForm,
]

func sourceName(_ s: UInt32) -> String {
    for (k, v) in sourceByName where v == s { return k }
    return "source(\(s))"
}

func statusName(_ s: Int32) -> String {
    for (k, v) in statusByName where v == s { return k }
    return "status(\(s))"
}

func stateName(_ s: UInt32) -> String {
    for (k, v) in stateByName where v == s { return k }
    return "state(\(s))"
}

func modeName(_ m: UInt32) -> String {
    for (k, v) in modeByName where v == m { return k }
    return "mode(\(m))"
}

func flagsName(_ f: UInt32) -> String {
    var names: [String] = []
    if f & kFlagShowCandidates != 0 { names.append("SHOW_CANDIDATES") }
    if f & kFlagReconverting != 0 { names.append("RECONVERTING") }
    if f & ~kKnownFlags != 0 { names.append(String(format: "未定義ビット0x%X", f & ~kKnownFlags)) }
    return names.isEmpty ? "なし" : names.joined(separator: "+")
}

func keyKindName(_ k: UInt32) -> String {
    for (name, v) in keyKindByName where v == k { return name }
    return "kind(\(k))"
}

func describe(_ ev: SohKeyEvent) -> String {
    var s = keyKindName(ev.kind)
    if ev.kind == kKeyChar {
        if let u = Unicode.Scalar(ev.codepoint), ev.codepoint > 0x20, ev.codepoint < 0x7F {
            s += " '\(Character(u))'"
        } else {
            s += String(format: " U+%04X", ev.codepoint)
        }
    } else if ev.codepoint != 0 {
        s += String(format: " cp=U+%04X", ev.codepoint)
    }
    if ev.modifiers != 0 {
        var names: [String] = []
        for name in ["shift", "control", "option", "command", "caps_lock"] where ev.modifiers & modByName[name]! != 0 {
            names.append(name)
        }
        let known = kModShift | kModControl | kModOption | kModCommand | kModCapsLock
        if ev.modifiers & ~known != 0 { names.append(String(format: "未定義ビット0x%X", ev.modifiers & ~known)) }
        s += " +" + names.joined(separator: "+")
    }
    return s
}

/// Quotes synthetic test text for a failure line.
func show(_ s: String?) -> String {
    guard let s = s else { return "<UTF-8として不正>" }
    if s.count > 48 {
        return "\"\(s.prefix(20))…\(s.suffix(8))\"（\(s.unicodeScalars.count) スカラー値）"
    }
    return "\"\(s)\""
}

func show(_ list: [String]) -> String {
    return list.map { show($0) }.joined(separator: " または ")
}

/// Strict UTF-8 decoding: nil when the bytes are not well-formed UTF-8.
func decodeUTF8(_ bytes: [UInt8]) -> String? {
    let s = String(decoding: bytes, as: UTF8.self)
    return Array(s.utf8) == bytes ? s : nil
}

let kMaxBorrowedBytes = 64 * 1024 * 1024

/// Copies a borrowed string out of session memory. `problem` is set when the
/// descriptor itself is unusable (NULL with a length, or an absurd length).
func copyBorrowed(_ s: SohStr, problem: inout String?) -> [UInt8] {
    if s.len_bytes == 0 { return [] }
    guard let p = s.ptr else {
        problem = "ptr が NULL なのに len_bytes = \(s.len_bytes)"
        return []
    }
    guard s.len_bytes <= kMaxBorrowedBytes else {
        problem = "len_bytes = \(s.len_bytes) が大きすぎる"
        return []
    }
    return Array(UnsafeBufferPointer(start: p, count: s.len_bytes))
}

/// A response copied out of the session, so later calls cannot invalidate it.
struct Resp {
    var handled: UInt32
    var state: UInt32
    var generation: UInt64
    var commitBytes: [UInt8]
    var preeditBytes: [UInt8]
    var preeditLen: UInt32
    var caret: UInt32
    var focusStart: UInt32
    var focusLen: UInt32
    var listID: UInt64
    var count: UInt32
    var selected: UInt32
    var segmentCount: UInt32
    var focusedSegment: UInt32
    var inputMode: UInt32
    var flags: UInt32
    var borrowProblem: String?

    init(_ r: SohResponse) {
        handled = r.handled
        state = r.state
        generation = r.generation
        var problem: String? = nil
        commitBytes = copyBorrowed(r.commit, problem: &problem)
        preeditBytes = copyBorrowed(r.preedit, problem: &problem)
        preeditLen = r.preedit_len_utf16
        caret = r.caret_utf16
        focusStart = r.focus_start_utf16
        focusLen = r.focus_len_utf16
        listID = r.candidate_list_id
        count = r.candidate_count
        selected = r.selected_index
        segmentCount = r.segment_count
        focusedSegment = r.focused_segment
        inputMode = r.input_mode
        flags = r.flags
        borrowProblem = problem
    }

    var commit: String? { decodeUTF8(commitBytes) }
    var preedit: String? { decodeUTF8(preeditBytes) }
    var showsCandidates: Bool { flags & kFlagShowCandidates != 0 }
    var reconverting: Bool { flags & kFlagReconverting != 0 }

    /// Everything a host would render: state, text, caret, ranges, segments,
    /// list, selection, input mode and flags.
    func sameView(as o: Resp) -> Bool {
        return state == o.state && preeditBytes == o.preeditBytes && preeditLen == o.preeditLen
            && caret == o.caret && focusStart == o.focusStart && focusLen == o.focusLen
            && listID == o.listID && count == o.count && (count == 0 || selected == o.selected)
            && segmentCount == o.segmentCount && (segmentCount == 0 || focusedSegment == o.focusedSegment)
            && inputMode == o.inputMode && flags == o.flags
    }

    var viewDescription: String {
        var s = "\(stateName(state)) preedit=\(show(preedit)) len16=\(preeditLen) caret=\(caret)"
        if segmentCount > 0 { s += " segments=\(segmentCount) focused=\(focusedSegment)" }
        s += " focus=\(focusStart)+\(focusLen) list=\(listID) count=\(count)"
        if count > 0 { s += " selected=\(selected)" }
        s += " mode=\(modeName(inputMode)) flags=\(flagsName(flags)) gen=\(generation)"
        return s
    }
}

struct Cand: Equatable {
    var id: UInt64
    var textBytes: [UInt8]
    var readingBytes: [UInt8]
    var source: UInt32
    var reserved: UInt32

    var text: String? { decodeUTF8(textBytes) }
    var reading: String? { decodeUTF8(readingBytes) }
}

/// One segment copied out of the session.
struct Seg: Equatable {
    var textBytes: [UInt8]
    var readingBytes: [UInt8]
    var start: UInt32
    var len: UInt32

    var text: String? { decodeUTF8(textBytes) }
    var reading: String? { decodeUTF8(readingBytes) }
    func sameContent(as o: Seg) -> Bool { return textBytes == o.textBytes && readingBytes == o.readingBytes }
}

func describeSegments(_ segs: [Seg]) -> String {
    return segs.map { "\($0.text ?? "?")〔\($0.reading ?? "?")〕" }.joined(separator: "｜")
}

// Outputs are pre-filled with a recognisable pattern before every call, so a
// status other than OK that leaves the output untouched is detected (contract
// section 6: a non-NULL output is filled with zeroes).
let kSentinelPointer = UnsafePointer<UInt8>(bitPattern: 0x10)

func sentinelResponse() -> SohResponse {
    var r = SohResponse()
    r.handled = 0xA5A5_A5A5
    r.state = 0xA5A5_A5A5
    r.generation = 0xA5A5_A5A5_A5A5_A5A5
    r.commit = SohStr(ptr: kSentinelPointer, len_bytes: 0)
    r.preedit = SohStr(ptr: kSentinelPointer, len_bytes: 0)
    r.preedit_len_utf16 = 0xA5A5_A5A5
    r.caret_utf16 = 0xA5A5_A5A5
    r.focus_start_utf16 = 0xA5A5_A5A5
    r.focus_len_utf16 = 0xA5A5_A5A5
    r.candidate_list_id = 0xA5A5_A5A5_A5A5_A5A5
    r.candidate_count = 0xA5A5_A5A5
    r.selected_index = 0xA5A5_A5A5
    r.segment_count = 0xA5A5_A5A5
    r.focused_segment = 0xA5A5_A5A5
    r.input_mode = 0xA5A5_A5A5
    r.flags = 0xA5A5_A5A5
    return r
}

func isZeroed(_ r: SohResponse) -> Bool {
    return r.handled == 0 && r.state == 0 && r.generation == 0
        && r.commit.ptr == nil && r.commit.len_bytes == 0
        && r.preedit.ptr == nil && r.preedit.len_bytes == 0
        && r.preedit_len_utf16 == 0 && r.caret_utf16 == 0
        && r.focus_start_utf16 == 0 && r.focus_len_utf16 == 0
        && r.candidate_list_id == 0 && r.candidate_count == 0 && r.selected_index == 0
        && r.segment_count == 0 && r.focused_segment == 0 && r.input_mode == 0 && r.flags == 0
}

func sentinelCandidate() -> SohCandidate {
    var c = SohCandidate()
    c.id = 0xA5A5_A5A5_A5A5_A5A5
    c.text = SohStr(ptr: kSentinelPointer, len_bytes: 0)
    c.reading = SohStr(ptr: kSentinelPointer, len_bytes: 0)
    c.source = 0xA5A5_A5A5
    c.reserved = 0xA5A5_A5A5
    return c
}

func isZeroed(_ c: SohCandidate) -> Bool {
    return c.id == 0 && c.text.ptr == nil && c.text.len_bytes == 0
        && c.reading.ptr == nil && c.reading.len_bytes == 0 && c.source == 0 && c.reserved == 0
}

func sentinelSegment() -> SohSegment {
    var g = SohSegment()
    g.text = SohStr(ptr: kSentinelPointer, len_bytes: 0)
    g.reading = SohStr(ptr: kSentinelPointer, len_bytes: 0)
    g.start_utf16 = 0xA5A5_A5A5
    g.len_utf16 = 0xA5A5_A5A5
    return g
}

func isZeroed(_ g: SohSegment) -> Bool {
    return g.text.ptr == nil && g.text.len_bytes == 0 && g.reading.ptr == nil && g.reading.len_bytes == 0
        && g.start_utf16 == 0 && g.len_utf16 == 0
}

func sentinelStr() -> SohStr {
    return SohStr(ptr: kSentinelPointer, len_bytes: 0xA5A5)
}

func isZeroed(_ s: SohStr) -> Bool { return s.ptr == nil && s.len_bytes == 0 }

func sentinelLearnerStats() -> SohLearnerStats {
    return SohLearnerStats(unigram_count: 0xA5A5_A5A5, pair_count: 0xA5A5_A5A5, revision: 0xA5A5_A5A5_A5A5_A5A5)
}

func isZeroed(_ st: SohLearnerStats) -> Bool {
    return st.unigram_count == 0 && st.pair_count == 0 && st.revision == 0
}

func makeKey(kind: UInt32, codepoint: UInt32 = 0, modifiers: UInt32 = 0) -> SohKeyEvent {
    var ev = SohKeyEvent()
    ev.kind = kind
    ev.codepoint = codepoint
    ev.modifiers = modifiers
    return ev
}

func charKey(_ scalar: Unicode.Scalar, modifiers: UInt32 = 0) -> SohKeyEvent {
    return makeKey(kind: kKeyChar, codepoint: scalar.value, modifiers: modifiers)
}

func isControlCharacter(_ cp: UInt32) -> Bool {
    return cp <= 0x1F || (cp >= 0x7F && cp <= 0x9F)
}

/// The kind the core must act on (include/soh_core.h, SohKeyEvent.codepoint):
/// a char key carrying U+0020 is a Space key, and a char key carrying a control
/// character (U+0000-001F, U+007F-009F) is SOH_KEY_OTHER.
func effectiveKind(_ ev: SohKeyEvent) -> UInt32 {
    if ev.kind == kKeyChar {
        if ev.codepoint == 0x20 { return kKeySpace }
        if isControlCharacter(ev.codepoint) { return kKeyOther }
    }
    return ev.kind
}

let kKnownModifiers = kModShift | kModControl | kModOption | kModCommand | kModCapsLock

/// The event as the contract says the core reads it (4.1): undefined modifier
/// bits are ignored, and so is the code point of every kind other than CHAR.
func normalized(_ ev: SohKeyEvent) -> SohKeyEvent {
    let kind = effectiveKind(ev)
    return makeKey(kind: kind, codepoint: kind == kKeyChar ? ev.codepoint : 0,
                   modifiers: ev.modifiers & kKnownModifiers)
}

/// A character the core treats as text (contract 4.1 and 6): any valid scalar
/// value that is not a control character and not U+0020. Non-characters,
/// combining marks, zero-width characters and the private use area count;
/// choosing what to pass is the host's responsibility.
func isPrintable(_ cp: UInt32) -> Bool {
    if cp <= 0x20 || isControlCharacter(cp) { return false }
    return Unicode.Scalar(cp) != nil
}

/// Exact comparison of two texts by their encoded bytes. Swift's `==` on String
/// treats canonically equivalent strings as equal, which would hide a difference
/// in what the host is told to insert.
func same(_ a: String?, _ b: String?) -> Bool {
    guard let a = a, let b = b else { return a == nil && b == nil }
    return a.utf8.elementsEqual(b.utf8)
}

func isASCIILetter(_ cp: UInt32) -> Bool {
    return (cp >= 0x41 && cp <= 0x5A) || (cp >= 0x61 && cp <= 0x7A)
}

func isASCIIDigit(_ cp: UInt32) -> Bool { return cp >= 0x30 && cp <= 0x39 }

/// Contract 4.3, the symbol table: typed ASCII → the character shown.
let symbolTable: [UInt32: Unicode.Scalar] = [
    0x2C: "、", 0x2E: "。", 0x2D: "ー", 0x21: "！", 0x3F: "？", 0x28: "（", 0x29: "）",
    0x5B: "「", 0x5D: "」", 0x2F: "・", 0x7E: "\u{301C}", 0x3A: "：", 0x3B: "；",
]

/// Contract 4.1, IDLE: English letters, digits and the symbols of the 4.3
/// table start a composition. Nothing else does.
func startsComposition(_ cp: UInt32) -> Bool {
    return isASCIILetter(cp) || isASCIIDigit(cp) || symbolTable[cp] != nil
}

// MARK: Key classification (contract 4.1)

enum ScriptForm: String {
    case hiragana, katakana, fullAlnum, halfKatakana, halfAlnum
}

enum KeyOp {
    /// Control, Option or Command that the Control table does not define.
    case modified
    case char(UInt32)
    case space
    case enter, escape, backspace, deleteForward, tab, up, down, home, end, other
    case left, right
    case script(ScriptForm)
}

struct ClassifiedKey {
    var op: KeyOp
    /// Shift is held (or implied by Control+I / Control+O).
    var shift: Bool
    /// The event is one of the keys of the Control table in 4.1.
    var fromControlTable: Bool
    /// Control+I or Control+O (the table says "Shift+←, Shift+→").
    var controlResize: Bool
}

/// Reads an event the way contract 4.1 does: undefined modifier bits and the
/// code point of non-character kinds are ignored, the Control table replaces
/// its keys, and anything else with Control, Option or Command is "modified".
func classify(_ original: SohKeyEvent) -> ClassifiedKey {
    let ev = normalized(original)
    let shift = ev.modifiers & kModShift != 0
    if ev.modifiers & kModCommandLike != 0 {
        let controlOnly = ev.modifiers & kModCommandLike == kModControl
        if controlOnly && ev.kind == kKeyChar {
            let cp = ev.codepoint
            if cp == 0x3B { return ClassifiedKey(op: .script(.halfKatakana), shift: false, fromControlTable: true, controlResize: false) }
            if cp == 0x3A { return ClassifiedKey(op: .script(.halfAlnum), shift: false, fromControlTable: true, controlResize: false) }
            if isASCIILetter(cp) && !shift {
                let lower = cp | 0x20
                var op: KeyOp? = nil
                var impliedShift = false
                switch Character(Unicode.Scalar(lower)!) {
                case "h": op = .backspace
                case "d": op = .deleteForward
                case "b": op = .left
                case "f": op = .right
                case "a": op = .home
                case "e": op = .end
                case "p": op = .up
                case "n": op = .down
                case "m": op = .enter
                case "i": op = .left; impliedShift = true
                case "o": op = .right; impliedShift = true
                case "j": op = .script(.hiragana)
                case "k": op = .script(.katakana)
                case "l": op = .script(.fullAlnum)
                default: break
                }
                if let op = op {
                    return ClassifiedKey(op: op, shift: impliedShift, fromControlTable: true, controlResize: impliedShift)
                }
            }
        }
        return ClassifiedKey(op: .modified, shift: shift, fromControlTable: false, controlResize: false)
    }
    let op: KeyOp
    switch ev.kind {
    case kKeyChar: op = .char(ev.codepoint)
    case kKeySpace: op = .space
    case kKeyEnter: op = .enter
    case kKeyEscape: op = .escape
    case kKeyBackspace: op = .backspace
    case kKeyDeleteForward: op = .deleteForward
    case kKeyTab: op = .tab
    case kKeyLeft: op = .left
    case kKeyRight: op = .right
    case kKeyUp: op = .up
    case kKeyDown: op = .down
    case kKeyHome: op = .home
    case kKeyEnd: op = .end
    default: op = .other
    }
    return ClassifiedKey(op: op, shift: shift, fromControlTable: false, controlResize: false)
}

// MARK: Text helpers

func utf16Length(_ u: Unicode.Scalar) -> Int { return u.value > 0xFFFF ? 2 : 1 }

/// The scalar index that a UTF-16 offset points at, or nil when the offset is
/// inside a surrogate pair or beyond the end.
func scalarIndex(of text: String, utf16Offset: Int) -> Int? {
    var units = 0
    var index = 0
    for u in text.unicodeScalars {
        if units == utf16Offset { return index }
        units += utf16Length(u)
        index += 1
    }
    return units == utf16Offset ? index : nil
}

/// Contract 4.3 "途中の綴りの確定": the unfinished spelling right before the
/// caret is fixed. A lone `n` becomes ん and an unfinished `ny` becomes んy;
/// every other spelling stays as typed. From the displayed text alone the
/// runner cannot tell a pending `n` from a literal one (typed after an
/// uppercase letter, or already fixed), so this returns every text the rule
/// can produce. Explicit cases pin the exact one.
func fixVariants(_ text: String, caretUTF16: Int) -> [String] {
    var out = [text]
    let scalars = Array(text.unicodeScalars)
    guard let i = scalarIndex(of: text, utf16Offset: caretUTF16), i > 0 else { return out }
    func build(_ replaceAt: Int) -> String {
        var view = String.UnicodeScalarView()
        for (k, u) in scalars.enumerated() { view.append(k == replaceAt ? "ん" : u) }
        return String(view)
    }
    if scalars[i - 1] == "n" { out.append(build(i - 1)) }
    if i >= 2, scalars[i - 2] == "n", scalars[i - 1] == "y" { out.append(build(i - 2)) }
    return out
}

func isHiraganaScalar(_ u: Unicode.Scalar) -> Bool { return u.value >= 0x3041 && u.value <= 0x3096 }

func isKatakanaScalar(_ u: Unicode.Scalar) -> Bool { return u.value >= 0x30A1 && u.value <= 0x30F6 }

/// Hiragana, katakana, and kana iteration marks. Excludes the long vowel mark
/// ー (U+30FC), which is a symbol on its own (contract 4.2).
func isKanaScalar(_ u: Unicode.Scalar) -> Bool {
    return isHiraganaScalar(u) || isKatakanaScalar(u)
        || u.value == 0x309D || u.value == 0x309E || u.value == 0x30FD || u.value == 0x30FE
}

/// Only hiragana and the long vowel mark, with at least one hiragana.
/// A lone ー (U+30FC) is a symbol, not kana (contract 4.2).
func isPureKana(_ s: String) -> Bool {
    return containsHiragana(s) && s.unicodeScalars.allSatisfy { isHiraganaScalar($0) || $0 == "ー" }
}

func containsHiragana(_ s: String) -> Bool {
    return s.unicodeScalars.contains { isHiraganaScalar($0) }
}

func containsKana(_ s: String) -> Bool {
    return s.unicodeScalars.contains { isKanaScalar($0) }
}

func toKatakana(_ s: String) -> String {
    var view = String.UnicodeScalarView()
    for u in s.unicodeScalars {
        view.append(isHiraganaScalar(u) ? Unicode.Scalar(u.value + 0x60)! : u)
    }
    return String(view)
}

private let halfKatakanaTable: [Character: String] = {
    var t: [Character: String] = [:]
    let plain = Array("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん")
    let half = Array("ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜｦﾝ")
    for (a, b) in zip(plain, half) { t[a] = String(b) }
    let small = Array("ぁぃぅぇぉゃゅょっ")
    let smallHalf = Array("ｧｨｩｪｫｬｭｮｯ")
    for (a, b) in zip(small, smallHalf) { t[a] = String(b) }
    let voiced = Array("がぎぐげござじずぜぞだぢづでどばびぶべぼ")
    let voicedBase = Array("ｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾊﾋﾌﾍﾎ")
    for (a, b) in zip(voiced, voicedBase) { t[a] = String(b) + "ﾞ" }
    let semi = Array("ぱぴぷぺぽ")
    let semiBase = Array("ﾊﾋﾌﾍﾎ")
    for (a, b) in zip(semi, semiBase) { t[a] = String(b) + "ﾟ" }
    t["ゔ"] = "ｳﾞ"
    t["ー"] = "ｰ"
    return t
}()

/// Half-width katakana for a pure-kana reading (JIS X 0201), or nil when a
/// character has no half-width form.
func toHalfKatakana(_ s: String) -> String? {
    var out = ""
    for ch in s {
        guard let h = halfKatakanaTable[ch] else { return nil }
        out += h
    }
    return out
}

/// Full-width form of printable ASCII (U+0021-007E → U+FF01-FF5E).
func toFullWidthASCII(_ s: String) -> String {
    var view = String.UnicodeScalarView()
    for u in s.unicodeScalars {
        view.append(u.value >= 0x21 && u.value <= 0x7E ? Unicode.Scalar(u.value + 0xFEE0)! : u)
    }
    return String(view)
}

/// Deterministic generator so that every fuzz sequence can be replayed.
struct SplitMix64 {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state = state &+ 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func below(_ n: Int) -> Int {
        return Int(next() % UInt64(n))
    }
    mutating func pick<T>(_ a: [T]) -> T {
        return a[below(a.count)]
    }
}
