// Soh acceptance runner (ABI 6) — session tracking, always-on checks, and step execution.
//
// Every response that crosses the boundary is checked against the rules of
// docs/architecture/core-boundary.md and include/soh_core.h, whether or not the
// case states an expectation for it. Check IDs (U.., T.., S.., C.., A.., E.., B.., M..)
// are listed in docs/evaluation/m2-acceptance.md.

import Foundation

struct Failure {
    let id: String
    let step: String
    let message: String
}

/// What the runner knows about the conversion in progress.
final class Conversion {
    /// Concatenation of the segment readings. It never changes during one conversion.
    var reading: String?
    var byReconvert = false
    /// The text handed to soh_session_reconvert (Escape commits it back).
    var originalText: String?
    /// The candidate list of each segment the focus has visited.
    var listByIndex: [Int: UInt64] = [:]
    var selectedByList: [UInt64: UInt32] = [:]
    /// Whether WORK_CONTEXT was enabled when this conversion started (and per-segment overrides on resize).
    var defaultAllowEphemeral = false
    var allowEphemeralByIndex: [Int: Bool] = [:]
}

/// What the runner knows about one core session, learned only from responses.
final class Sess {
    let name: String
    var ptr: OpaquePointer?
    var last: Resp?
    var segments: [Seg] = []
    var currentList: [Cand] = []
    var lists: [UInt64: [Cand]] = [:]
    var closedOrder: [UInt64] = []
    var closedSet = Set<UInt64>()
    var conv: Conversion?
    var mode: UInt32 = kModeHiragana
    var features: UInt32 = 0
    /// Concatenation of every `commit` the host was told to insert.
    var committed = ""
    /// A minimal client document: commits plus keys returned with handled = 0.
    var client = ""
    var remembered: [String: (list: UInt64, selected: UInt32)] = [:]

    init(name: String, ptr: OpaquePointer) {
        self.name = name
        self.ptr = ptr
    }

    var selectedText: String? {
        guard let l = last, l.count > 0, Int(l.selected) < currentList.count else { return nil }
        return currentList[Int(l.selected)].text
    }
}

enum Origin {
    case create
    case key(SohKeyEvent)
    case rawKey(SohKeyEvent)
    case commit
    case cancel
    case select(candidateID: UInt64)
    case choose(candidateID: UInt64)
    case setMode(UInt32)
    case reconvert(String)
    case snapshot
}

final class Harness {
    var engine: OpaquePointer?
    var sessions: [String: Sess] = [:]
    var learners: [String: OpaquePointer] = [:]
    var rememberedRevisions: [String: UInt64] = [:]
    var learnerDir: String?
    private(set) var failures: [Failure] = []
    private(set) var failureCount = 0
    private(set) var tally: [String: Int] = [:]
    private(set) var notes: [String] = []
    var stepLabel = "setup"
    var fatal = false
    let maxRecorded = 30
    let maxCandidates: UInt32 = 100_000
    let maxSegments: UInt32 = 10_000

    func fail(_ id: String, _ message: String) {
        failureCount += 1
        tally[id, default: 0] += 1
        if failures.count < maxRecorded {
            failures.append(Failure(id: id, step: stepLabel, message: message))
        }
    }

    func note(_ message: String) {
        if notes.count < 20 { notes.append(message) }
    }

    // MARK: Engine and sessions

    func setUp() -> Bool {
        var e: OpaquePointer? = nil
        let st = soh_engine_new(UInt32(SOH_ABI_VERSION), &e)
        guard st == kStatusOK, e != nil else {
            fail("A00", "soh_engine_new(SOH_ABI_VERSION) が \(statusName(st)) を返した、または engine が NULL")
            fatal = true
            return false
        }
        engine = e
        return true
    }

    func tearDown() {
        for (_, s) in sessions {
            soh_session_free(s.ptr)
            s.ptr = nil
        }
        sessions.removeAll()
        for (_, l) in learners {
            soh_learner_free(l)
        }
        learners.removeAll()
        if let dir = learnerDir {
            try? FileManager.default.removeItem(atPath: dir)
            learnerDir = nil
        }
        if let e = engine {
            soh_engine_free(e)
            engine = nil
        }
    }

    func ensureLearnerDir() -> String? {
        if let d = learnerDir { return d }
        let d = (NSTemporaryDirectory() as NSString).appendingPathComponent(
            "soh-acceptance-learner-\(getpid())-\(UInt32.random(in: 0...UInt32.max))"
        )
        do {
            try FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
            learnerDir = d
            return d
        } catch {
            fail("R01", "実行器の誤り: 個人学習用一時ディレクトリを作れない")
            return nil
        }
    }

    @discardableResult
    func createSession(_ name: String) -> Sess? {
        guard let e = engine else {
            fail("R01", "ケースの誤り: エンジン解放後に新しいセッション \(name) を作ろうとした")
            fatal = true
            return nil
        }
        var p: OpaquePointer? = nil
        let st = soh_session_new(e, &p)
        guard st == kStatusOK, let ptr = p else {
            fail("A00", "soh_session_new が \(statusName(st)) を返した、または session が NULL")
            fatal = true
            return nil
        }
        let s = Sess(name: name, ptr: ptr)
        sessions[name] = s
        var out = SohResponse()
        let sst = soh_session_snapshot(ptr, &out)
        if sst == kStatusOK {
            observe(s, Resp(out), .create)
        } else {
            fail("A01", "作成直後の soh_session_snapshot が \(statusName(sst)) を返した")
            fatal = true
        }
        return s
    }

    func session(_ name: String) -> Sess? {
        if let s = sessions[name] { return s }
        return createSession(name)
    }

    // MARK: Checks on every response

    private func checkShape(_ r: Resp) {
        if let p = r.borrowProblem { fail("U03", "借用文字列の記述子が不正: \(p)") }
        if r.state != kStateIdle && r.state != kStateComposing && r.state != kStateConverting {
            fail("U01", "state = \(r.state) は SOH_STATE_* のどれでもない")
        }
        if r.handled > 1 { fail("U02", "handled = \(r.handled)（0 か 1 のはず）") }
        if r.commit == nil { fail("U03", "commit が UTF-8 として不正（\(r.commitBytes.count) バイト）") }
        let preedit = r.preedit
        var actualLen = Int(r.preeditLen)
        if let p = preedit {
            actualLen = p.utf16.count
            if Int(r.preeditLen) != actualLen {
                fail("U04", "preedit_len_utf16: 期待 \(actualLen) 実際 \(r.preeditLen)（preedit = \(show(p))）")
            }
        } else {
            fail("U03", "preedit が UTF-8 として不正（\(r.preeditBytes.count) バイト）")
        }
        if Int(r.caret) > actualLen {
            fail("U05", "caret_utf16 = \(r.caret) が範囲外（preedit は UTF-16 で \(actualLen) 単位）")
        } else if r.state == kStateConverting {
            if Int(r.caret) != actualLen {
                fail("U06", "CONVERTING の caret_utf16 = \(r.caret) が未確定文字列の末尾（\(actualLen)）を指していない")
            }
        } else if let p = preedit, scalarIndex(of: p, utf16Offset: Int(r.caret)) == nil {
            fail("U06", "caret_utf16 = \(r.caret) がサロゲートペアの途中を指している（preedit = \(show(p))）")
        }
        if Int(r.focusStart) + Int(r.focusLen) > actualLen {
            fail("U07", "focus = \(r.focusStart)+\(r.focusLen) が preedit（UTF-16 で \(actualLen) 単位）の外に出ている")
        }
        if r.state != kStateConverting && r.focusLen != 0 {
            fail("U08", "\(stateName(r.state)) なのに focus_len_utf16 = \(r.focusLen)")
        }
        if r.flags & ~kKnownFlags != 0 {
            fail("U22", String(format: "flags = 0x%X に未定義のビットがある", r.flags))
        }
        if r.inputMode != kModeHiragana && r.inputMode != kModeDirect {
            fail("U21", "input_mode = \(r.inputMode) は SOH_INPUT_MODE_* のどれでもない")
        }
        switch r.state {
        case kStateIdle:
            if !r.preeditBytes.isEmpty || r.preeditLen != 0 || r.count != 0 || r.listID != 0
                || r.segmentCount != 0 || r.flags != 0 || r.caret != 0 {
                fail("U11", "IDLE なのに preedit、候補一覧、文節、flags のどれかが残っている: \(r.viewDescription)")
            }
        case kStateComposing:
            if r.preeditBytes.isEmpty || r.count != 0 || r.listID != 0 || r.segmentCount != 0 || r.flags != 0 {
                fail("U12", "COMPOSING は空でない preedit を持ち、候補一覧、文節、flags を持たないはず: \(r.viewDescription)")
            }
            if r.inputMode == kModeDirect {
                fail("U21", "英数モードなのに COMPOSING: \(r.viewDescription)")
            }
        case kStateConverting:
            if r.preeditBytes.isEmpty || r.count == 0 || r.listID == 0 || r.segmentCount == 0 {
                fail("U13", "CONVERTING は preedit、1 個以上の文節、1 件以上の候補、0 でない candidate_list_id を持つはず: \(r.viewDescription)")
            }
            if r.segmentCount > 0 && r.focusedSegment >= r.segmentCount {
                fail("U13", "focused_segment = \(r.focusedSegment) が segment_count = \(r.segmentCount) 以上")
            }
            if r.inputMode == kModeDirect {
                fail("U21", "英数モードなのに CONVERTING: \(r.viewDescription)")
            }
        default:
            break
        }
        if r.count > 0 && r.selected >= r.count {
            fail("U14", "selected_index = \(r.selected) が candidate_count = \(r.count) 以上")
        }
    }

    private func passthrough(_ s: Sess, _ ev: SohKeyEvent) {
        // The host hands an unhandled event to the client application. Model the
        // plain-text effect of the keys that insert or delete text.
        if ev.modifiers & kModCommandLike != 0 { return }
        switch effectiveKind(ev) {
        case kKeyChar:
            if let u = Unicode.Scalar(ev.codepoint) { s.client.unicodeScalars.append(u) }
        case kKeySpace:
            s.client += " "
        case kKeyEnter:
            s.client += "\n"
        case kKeyTab:
            s.client += "\t"
        case kKeyBackspace:
            if !s.client.isEmpty { s.client.unicodeScalars.removeLast() }
        default:
            break
        }
    }

    // MARK: Segments and candidates

    private func fetchSegments(_ s: Sess, count: UInt32) -> [Seg] {
        var out: [Seg] = []
        if count > maxSegments {
            fail("S01", "segment_count = \(count) が大きすぎるため取得を打ち切った")
            return out
        }
        for i in 0..<count {
            var g = sentinelSegment()
            let st = soh_session_segment(s.ptr, i, &g)
            if st != kStatusOK {
                fail("S01", "soh_session_segment(index = \(i)) が \(statusName(st))（segment_count = \(count)）")
                continue
            }
            var problem: String? = nil
            let seg = Seg(textBytes: copyBorrowed(g.text, problem: &problem),
                          readingBytes: copyBorrowed(g.reading, problem: &problem),
                          start: g.start_utf16, len: g.len_utf16)
            if let p = problem { fail("S03", "文節 \(i) の借用文字列の記述子が不正: \(p)") }
            out.append(seg)
        }
        var g = sentinelSegment()
        let st = soh_session_segment(s.ptr, count, &g)
        if st != kStatusInvalidArgument {
            if count == 0 {
                fail("S05", "変換中でないのに soh_session_segment(0) が \(statusName(st))（INVALID_ARGUMENT のはず）")
            } else {
                fail("S01", "範囲外の soh_session_segment(index = \(count)) が \(statusName(st))（INVALID_ARGUMENT のはず）")
            }
        }
        if st != kStatusOK { checkZeroed("soh_session_segment(index = \(count)) → \(statusName(st))", g) }
        return out
    }

    /// Contract 4.5 and 5: the segments tile the preedit, and the focus fields
    /// describe the focused one.
    private func checkSegments(_ r: Resp, _ segs: [Seg], _ list: [Cand]) {
        guard r.state == kStateConverting else { return }
        guard segs.count == Int(r.segmentCount), !segs.isEmpty else { return }
        var offset: UInt32 = 0
        var joined: [UInt8] = []
        for (i, g) in segs.enumerated() {
            guard let text = g.text, !text.isEmpty else {
                fail("S03", "文節 \(i) の text が空、または UTF-8 として不正")
                continue
            }
            if g.reading == nil || g.readingBytes.isEmpty {
                fail("S03", "文節 \(i)（\(show(text))）の reading が空、または UTF-8 として不正")
            }
            if g.start != offset {
                fail("S02", "文節 \(i)（\(show(text))）の start_utf16 = \(g.start)。左から隙間なく並ぶなら \(offset) のはず")
            }
            if Int(g.len) != text.utf16.count {
                fail("S02", "文節 \(i)（\(show(text))）の len_utf16 = \(g.len)。text の UTF-16 長は \(text.utf16.count)")
            }
            offset = g.start &+ g.len
            joined += g.textBytes
        }
        if offset != r.preeditLen {
            fail("S02", "文節の範囲の合計 \(offset) が preedit_len_utf16 = \(r.preeditLen) と一致しない")
        }
        if joined != r.preeditBytes {
            fail("U15", "preedit \(show(r.preedit)) が文節の表記の連結 \(show(decodeUTF8(joined))) と違う")
        }
        let f = Int(r.focusedSegment)
        guard f < segs.count else { return }
        if r.focusStart != segs[f].start || r.focusLen != segs[f].len {
            fail("U20", "focus = \(r.focusStart)+\(r.focusLen) が注目文節 \(f) の範囲 \(segs[f].start)+\(segs[f].len) と違う")
        }
        if Int(r.selected) < list.count {
            let c = list[Int(r.selected)]
            if c.textBytes != segs[f].textBytes {
                fail("U15", "注目文節の表記 \(show(segs[f].text)) が選択中の候補 \(show(c.text)) と違う")
            }
        }
    }

    private func fetchCandidates(_ s: Sess, count: UInt32) -> [Cand] {
        var list: [Cand] = []
        if count > maxCandidates {
            fail("C01", "candidate_count = \(count) が大きすぎるため取得を打ち切った")
            return list
        }
        for i in 0..<count {
            var c = sentinelCandidate()
            let st = soh_session_candidate(s.ptr, i, &c)
            if st != kStatusOK {
                fail("C01", "soh_session_candidate(index = \(i)) が \(statusName(st))（candidate_count = \(count)）")
                continue
            }
            var problem: String? = nil
            let cand = Cand(id: c.id, textBytes: copyBorrowed(c.text, problem: &problem),
                            readingBytes: copyBorrowed(c.reading, problem: &problem),
                            source: c.source, reserved: c.reserved)
            if let p = problem { fail("C03", "候補 \(i) の借用文字列の記述子が不正: \(p)") }
            list.append(cand)
        }
        var c = sentinelCandidate()
        let st = soh_session_candidate(s.ptr, count, &c)
        if st != kStatusInvalidArgument {
            if count == 0 {
                fail("C09", "候補一覧がないのに soh_session_candidate(0) が \(statusName(st))（INVALID_ARGUMENT のはず）")
            } else {
                fail("C01", "範囲外の soh_session_candidate(index = \(count)) が \(statusName(st))（INVALID_ARGUMENT のはず）")
            }
        }
        if st != kStatusOK { checkZeroed("soh_session_candidate(index = \(count)) → \(statusName(st))", c) }
        return list
    }

    private func checkNewList(_ list: [Cand], segmentReading: String?, allowEphemeral: Bool) {
        var ids = Set<UInt64>()
        var knownSources: [UInt32] = [
            kSourceBaseVocabulary, kSourceComposed,
            kSourceKanaFallback, kSourceKatakanaFallback,
            kSourceCharacterForm,
        ]
        if allowEphemeral {
            knownSources.append(kSourceEphemeralVocabulary)
        }
        var texts = Set<[UInt8]>()
        for (i, c) in list.enumerated() {
            if !ids.insert(c.id).inserted { fail("C02", "候補 \(i) の id = \(c.id) が一覧内で重複している") }
            if c.text == nil || c.textBytes.isEmpty { fail("C03", "候補 \(i) の text が空、または UTF-8 として不正") }
            if c.reading == nil || c.readingBytes.isEmpty { fail("C03", "候補 \(i) の reading が空、または UTF-8 として不正") }
            if !knownSources.contains(c.source) {
                fail("C04", "候補 \(i)（\(show(c.text))）の source = \(c.source) は\(allowEphemeral ? "未知の" : " WORK_CONTEXT 無効時に出力しない")値")
            }
            if c.reserved != 0 { fail("C04", "候補 \(i) の reserved = \(c.reserved)（0 のはず）") }
            if c.source == UInt32(SOH_CANDIDATE_SOURCE_KANA_FALLBACK), c.textBytes != c.readingBytes {
                fail("C07", "KANA_FALLBACK の候補 \(i) の text \(show(c.text)) が reading \(show(c.reading)) と違う")
            }
            if let reading = segmentReading, let actual = c.reading, !same(actual, reading) {
                fail("C08", "候補 \(i)（\(show(c.text))）の reading: 期待（注目文節の読み）\(show(reading)) 実際 \(show(actual))")
            }
            texts.insert(c.textBytes)
        }
        // 4.2: a segment whose reading contains kana always offers the reading
        // itself; a reading made only of kana also offers katakana and, up to 256
        // units (4.5), half-width katakana. The alphanumeric forms depend on the
        // keys that were typed and are checked by explicit cases.
        guard let reading = segmentReading else { return }
        if containsHiragana(reading) && !texts.contains(Array(reading.utf8)) {
            fail("C10", "かなを含む読み \(show(reading)) の一覧に、ひらがなの形（読みそのもの）がない。一覧 \(describeList(list))")
        }
        if isPureKana(reading) {
            let kata = toKatakana(reading)
            if !texts.contains(Array(kata.utf8)) {
                fail("C10", "読み \(show(reading)) の一覧にカタカナの形 \(show(kata)) がない。一覧 \(describeList(list))")
            }
            if reading.unicodeScalars.count <= 256, let half = toHalfKatakana(reading), !texts.contains(Array(half.utf8)) {
                fail("C10", "読み \(show(reading)) の一覧に半角カタカナの形 \(show(half)) がない。一覧 \(describeList(list))")
            }
        }
    }

    func describeList(_ list: [Cand]) -> String {
        let shown = list.prefix(14).map { "\($0.id):\(show($0.text))" }.joined(separator: ", ")
        return "[\(shown)\(list.count > 14 ? ", …" : "")]（\(list.count) 件）"
    }

    // MARK: Transitions (contract 4.1)

    private func removingScalar(_ text: String, at index: Int) -> String {
        var view = String.UnicodeScalarView()
        for (k, u) in text.unicodeScalars.enumerated() where k != index { view.append(u) }
        return String(view)
    }

    /// What a "change the script" key must leave selected in a segment.
    private enum FormExpectation {
        /// The candidate with this text.
        case text(String)
        /// The form is not in the segment's list, so the selection stays.
        case unchanged
        /// Not decided by the contract in general (depends on the typed keys,
        /// or on how a mixed reading is written); explicit cases check it.
        case unknown
    }

    /// Contract 4.2: a reading with kana has the five forms (up to 256 units,
    /// 4.5); a segment without kana (`123`, `Mac`, `.`, lone `ー`) has no
    /// hiragana, katakana, or half-width katakana form; a form that is not in
    /// the list leaves the selection unchanged.
    private func formExpectation(_ form: ScriptForm, reading: String) -> FormExpectation {
        let long = reading.unicodeScalars.count > 256
        let noKana = !containsKana(reading)
        switch form {
        case .hiragana:
            if noKana { return .unchanged }
            return containsHiragana(reading) ? .text(reading) : .unknown
        case .katakana:
            if noKana { return .unchanged }
            return isPureKana(reading) ? .text(toKatakana(reading)) : .unknown
        case .halfKatakana:
            if long || noKana { return .unchanged }
            if isPureKana(reading), let half = toHalfKatakana(reading) { return .text(half) }
            return .unknown
        case .fullAlnum, .halfAlnum:
            // Over 256 units the list holds the reading and its katakana only.
            return long ? .unchanged : .unknown
        }
    }

    /// Contract 4.1, hiragana mode. Returns true when the host hands the event
    /// to the client after applying the response (contract 4, step 4).
    private func checkKey(
        _ s: Sess, _ p: Resp, _ pSegs: [Seg], _ pList: [Cand], _ original: SohKeyEvent,
        _ r: Resp, _ segs: [Seg], _ list: [Cand]
    ) -> Bool {
        let key = classify(original)
        let name = describe(original)
        let from = stateName(p.state)

        func sameView(_ id: String, _ why: String) {
            if !p.sameView(as: r) {
                fail(id, "\(from) で \(name) は\(why)。前: \(p.viewDescription) / 後: \(r.viewDescription)")
            }
        }
        func noCommit(_ id: String) {
            if !r.commitBytes.isEmpty { fail(id, "\(from) で \(name) は確定を伴わないはずなのに commit = \(show(r.commit))") }
        }
        func handled(_ want: UInt32, _ id: String) {
            if r.handled != want { fail(id, "\(from) で \(name) の handled: 期待 \(want) 実際 \(r.handled)") }
        }

        // 4.6: in direct mode the core composes nothing.
        if s.mode == kModeDirect {
            handled(0, "T25")
            noCommit("T25")
            sameView("T25", "英数モードなので何も変えないはず")
            return true
        }

        switch p.state {
        case kStateIdle:
            if case .char(let cp) = key.op, startsComposition(cp) {
                handled(1, "T00")
                noCommit("T00")
                if r.state != kStateComposing {
                    fail("T00", "IDLE で入力を開始できる文字 \(name) の後の状態が COMPOSING でない: \(r.viewDescription)")
                } else if Int(r.caret) != Int(r.preeditLen) {
                    fail("T00", "入力を開始した直後のキャレットが末尾にない: \(r.viewDescription)")
                }
                return false
            }
            // Everything else, including modified events and the Control table keys.
            if r.handled != 0 {
                var special = key.fromControlTable
                if case .modified = key.op { special = true }
                fail(special ? "T14" : "T00", "IDLE で \(name) を消費した（4.1 では handled = 0）")
            }
            if !r.commitBytes.isEmpty { fail("U16", "IDLE で handled = 0 のはずの \(name) が commit = \(show(r.commit)) を返した") }
            if !p.sameView(as: r) {
                fail("U16", "IDLE で \(name) は状態を変えないはず。前: \(p.viewDescription) / 後: \(r.viewDescription)")
            }
            return r.handled == 0

        case kStateComposing:
            guard let shown = p.preedit else { return r.handled == 0 }
            let caret = Int(p.caret)
            let variants = fixVariants(shown, caretUTF16: caret)
            let scalars = Array(shown.unicodeScalars)
            let index = scalarIndex(of: shown, utf16Offset: caret) ?? scalars.count

            func caretMove(_ target: Int, _ id: String) {
                handled(1, id)
                noCommit(id)
                if r.state != kStateComposing || r.preedit == nil || !variants.contains(where: { same($0, r.preedit) }) {
                    fail(id, "COMPOSING で \(name) の後: 期待 COMPOSING preedit = \(show(variants)) 実際 \(r.viewDescription)")
                } else if Int(r.caret) != target {
                    fail(id, "COMPOSING で \(name) の後の caret_utf16: 期待 \(target) 実際 \(r.caret)（前は \(p.caret)、preedit = \(show(shown))）")
                }
            }

            switch key.op {
            case .modified:
                handled(0, "T13")
                if r.state != kStateIdle {
                    fail("T13", "COMPOSING で修飾付きの \(name) の後の状態が IDLE でない: \(r.viewDescription)")
                }
                if r.commit == nil || !variants.contains(where: { same($0, r.commit) }) {
                    fail("T13", "COMPOSING で修飾付きの \(name) の commit: 期待 \(show(variants)) 実際 \(show(r.commit))")
                }
                return r.handled == 0
            case .char(let cp):
                guard isPrintable(cp) else { return r.handled == 0 }
                handled(1, "T01")
                noCommit("T01")
                if r.state != kStateComposing {
                    fail("T01", "COMPOSING で文字 \(name) の後の状態が COMPOSING でない: \(r.viewDescription)")
                } else if r.preeditBytes == p.preeditBytes {
                    fail("T01", "COMPOSING で文字 \(name) を打ったのに未確定文字列が変わらない（打鍵を捨てない）: \(r.viewDescription)")
                } else if r.caret == 0 {
                    fail("T01", "COMPOSING で文字 \(name) を入れた後のキャレットが先頭にある: \(r.viewDescription)")
                }
            case .backspace:
                handled(1, "T02")
                noCommit("T02")
                if index == 0 {
                    sameView("T02", "キャレットの前に何もないので何も変えないはず")
                } else {
                    let expected = removingScalar(shown, at: index - 1)
                    let newCaret = caret - utf16Length(scalars[index - 1])
                    if expected.isEmpty {
                        if r.state != kStateIdle { fail("T02", "最後の 1 単位を消した後は IDLE のはず: \(r.viewDescription)") }
                    } else if r.state != kStateComposing || !same(r.preedit, expected) || Int(r.caret) != newCaret {
                        fail("T02", "Backspace 後: 期待 COMPOSING preedit = \(show(expected)) caret = \(newCaret) 実際 \(r.viewDescription)")
                    }
                }
            case .deleteForward:
                handled(1, "T15")
                noCommit("T15")
                if index >= scalars.count {
                    sameView("T15", "キャレットの後ろに何もないので何も変えないはず")
                } else {
                    let expected = removingScalar(shown, at: index)
                    if expected.isEmpty {
                        if r.state != kStateIdle { fail("T15", "最後の 1 単位を消した後は IDLE のはず: \(r.viewDescription)") }
                    } else if r.state != kStateComposing || !same(r.preedit, expected) || Int(r.caret) != caret {
                        fail("T15", "前方削除の後: 期待 COMPOSING preedit = \(show(expected)) caret = \(caret) 実際 \(r.viewDescription)")
                    }
                }
            case .left, .right:
                var goLeft = false
                if case .left = key.op { goLeft = true }
                var target = caret
                if goLeft {
                    if index > 0 { target = caret - utf16Length(scalars[index - 1]) }
                } else if index < scalars.count {
                    target = caret + utf16Length(scalars[index])
                }
                if key.controlResize {
                    // Control+I / Control+O mean "shrink / extend the segment": while
                    // composing they are consumed and ignored (4.1). Shift+← / Shift+→
                    // typed as such move the caret like ← / →.
                    handled(1, "T06")
                    noCommit("T06")
                    sameView("T06", "文節を縮める・伸ばす操作で、消費して無視するはず")
                    break
                }
                caretMove(target, "T16")
            case .home:
                caretMove(0, "T17")
            case .end:
                caretMove(shown.utf16.count, "T17")
            case .space:
                handled(1, "T03")
                noCommit("T03")
                if r.state != kStateConverting {
                    fail("T03", "COMPOSING + \(name) の後の状態が CONVERTING でない: \(r.viewDescription)")
                } else {
                    if r.focusedSegment != 0 { fail("T03", "変換を始めた直後の注目が先頭の文節でない（focused_segment = \(r.focusedSegment)）") }
                    if r.selected != 0 { fail("T03", "変換を始めた直後に先頭の候補が選ばれていない（selected_index = \(r.selected)）") }
                    if r.showsCandidates { fail("T03", "変換を始めた直後に SOH_RESPONSE_SHOW_CANDIDATES が立っている（4.2: 最初の Space では一覧を出さない）") }
                    if r.reconverting { fail("U23", "Space で始めた変換に SOH_RESPONSE_RECONVERTING が立っている") }
                    let reading = segs.compactMap { $0.reading }.joined()
                    if segs.count == Int(r.segmentCount), !variants.contains(where: { same($0, reading) }) {
                        fail("T03", "変換した読み（文節の読みの連結）: 期待 \(show(variants)) 実際 \(show(reading))")
                    }
                }
            case .enter:
                handled(1, "T04")
                if r.state != kStateIdle {
                    fail("T04", "COMPOSING + Enter の後の状態が IDLE でない: \(r.viewDescription)")
                }
                if r.commit == nil || !variants.contains(where: { same($0, r.commit) }) {
                    fail("T04", "COMPOSING + Enter の commit: 期待 \(show(variants)) 実際 \(show(r.commit))")
                }
            case .escape:
                handled(1, "T05")
                noCommit("T05")
                if r.state != kStateIdle {
                    fail("T05", "COMPOSING + Escape の後の状態が IDLE でない: \(r.viewDescription)")
                }
            case .script(let form):
                handled(1, "T18")
                noCommit("T18")
                if r.state != kStateConverting {
                    fail("T18", "COMPOSING で文字種を変える \(name) の後の状態が CONVERTING でない: \(r.viewDescription)")
                } else {
                    if r.segmentCount != 1 { fail("T18", "COMPOSING で文字種を変えた後の文節が 1 個でない（segment_count = \(r.segmentCount)）") }
                    if r.showsCandidates { fail("T18", "文字種の切替で変換を始めた直後に SOH_RESPONSE_SHOW_CANDIDATES が立っている") }
                    if r.reconverting { fail("U23", "文字種の切替で始めた変換に SOH_RESPONSE_RECONVERTING が立っている") }
                    if let g = segs.first, let reading = g.reading {
                        if !variants.contains(where: { same($0, reading) }) {
                            fail("T18", "文字種を変えたときの読み: 期待 \(show(variants)) 実際 \(show(reading))")
                        }
                        switch formExpectation(form, reading: reading) {
                        case .text(let want):
                            if !same(g.text, want) {
                                fail("T18", "文字種 \(form.rawValue) を指定した後の表記: 期待 \(show(want)) 実際 \(show(g.text))")
                            }
                        case .unchanged:
                            // The conversion starts on the first candidate and the form
                            // is not in the list, so the first candidate stays selected.
                            if r.selected != 0 {
                                fail("T18", "読み \(show(reading)) の一覧にない文字種 \(form.rawValue) を指定したのに、先頭の候補が選ばれていない（selected_index = \(r.selected)、表記 \(show(g.text))）")
                            }
                        case .unknown:
                            break
                        }
                    }
                }
            case .tab, .up, .down, .other:
                handled(1, "T06")
                noCommit("T06")
                sameView("T06", "消費して無視するはず")
            }
            return false

        case kStateConverting:
            let n = Int(p.count)
            let f = Int(p.focusedSegment)
            let pReading = pSegs.compactMap { $0.reading }.joined()
            func othersUnchanged(_ id: String, except: Int?) {
                guard segs.count == pSegs.count else {
                    fail(id, "\(name) で文節の数が変わった: \(describeSegments(pSegs)) → \(describeSegments(segs))")
                    return
                }
                for (i, g) in segs.enumerated() where i != except && !g.sameContent(as: pSegs[i]) {
                    fail(id, "\(name) で、関係のない文節 \(i) が変わった: \(describeSegments(pSegs)) → \(describeSegments(segs))")
                    return
                }
                if let e = except, e < segs.count, segs[e].readingBytes != pSegs[e].readingBytes {
                    fail(id, "\(name) で文節 \(e) の読みが変わった: \(show(pSegs[e].reading)) → \(show(segs[e].reading))")
                }
            }
            func stillConverting(_ id: String) -> Bool {
                if r.state != kStateConverting {
                    fail(id, "CONVERTING で \(name) の後の状態が CONVERTING でない: \(r.viewDescription)")
                    return false
                }
                return true
            }
            func step(_ delta: Int, _ id: String) {
                handled(1, id)
                noCommit(id)
                guard stillConverting(id), n > 0 else { return }
                let expected = UInt32((Int(p.selected) + delta + n) % n)
                if r.listID != p.listID || r.count != p.count || r.selected != expected {
                    fail(id, "\(name): 期待 list = \(p.listID) selected = \(expected)（\(n) 件中、前は \(p.selected)） 実際 \(r.viewDescription)")
                }
                if Int(r.focusedSegment) != f { fail(id, "\(name) で注目が動いた（\(f) → \(r.focusedSegment)）") }
                if !r.showsCandidates { fail(id, "\(name) で候補を進めたのに SOH_RESPONSE_SHOW_CANDIDATES が立っていない") }
                othersUnchanged(id, except: f)
            }
            func focusMove(_ target: Int, _ id: String) {
                handled(1, id)
                noCommit(id)
                guard stillConverting(id) else { return }
                if Int(r.focusedSegment) != target {
                    fail(id, "\(name) の後の注目: 期待 文節 \(target) 実際 \(r.focusedSegment)（前は \(f)、\(pSegs.count) 個中）")
                }
                if r.showsCandidates {
                    fail(id, "\(name) の後に SOH_RESPONSE_SHOW_CANDIDATES が立っている（注目が動かなかった場合も含めて下ろす）")
                }
                othersUnchanged(id, except: nil)
            }
            func resize(_ grow: Bool) {
                let id = grow ? "T22" : "T21"
                handled(1, id)
                noCommit(id)
                guard f < pSegs.count, let reading = pSegs[f].reading else { return }
                let units = Array(reading.unicodeScalars)
                if (!grow && units.count <= 1) || (grow && f == pSegs.count - 1) {
                    sameView(id, grow ? "注目文節が最後なので何も変えないはず" : "読みが 1 単位なので何も変えないはず")
                    return
                }
                guard stillConverting(id) else { return }
                var want = String.UnicodeScalarView()
                if grow {
                    want.append(contentsOf: units)
                    if let nextReading = pSegs[f + 1].reading, let first = nextReading.unicodeScalars.first { want.append(first) }
                } else {
                    want.append(contentsOf: units.dropLast())
                }
                if Int(r.focusedSegment) != f { fail(id, "\(name) で注目が動いた（\(f) → \(r.focusedSegment)）") }
                if f < segs.count, !same(segs[f].reading, String(want)) {
                    fail(id, "\(name) の後の注目文節の読み: 期待 \(show(String(want))) 実際 \(show(segs[f].reading))")
                }
                for i in 0..<min(f, segs.count) where !segs[i].sameContent(as: pSegs[i]) {
                    fail(id, "\(name) で、注目より前の文節 \(i) が変わった: \(describeSegments(pSegs)) → \(describeSegments(segs))")
                    break
                }
                let reading2 = segs.compactMap { $0.reading }.joined()
                if !same(reading2, pReading) {
                    fail(id, "\(name) で読み全体が変わった: \(show(pReading)) → \(show(reading2))")
                }
                if r.listID == p.listID || s.lists[r.listID] != nil {
                    fail(id, "\(name) の後、注目文節の candidate_list_id = \(r.listID) が新しい値でない（前は \(p.listID)）")
                }
                if r.selected != 0 { fail(id, "\(name) の後、注目文節で先頭の候補が選ばれていない（selected_index = \(r.selected)）") }
                if r.showsCandidates { fail(id, "\(name) で文節を伸縮した直後に SOH_RESPONSE_SHOW_CANDIDATES が立っている") }
            }
            func commitsAll(_ id: String) {
                if !same(r.commit, p.preedit) {
                    fail(id, "CONVERTING + \(name) の commit: 期待（全文節の選択中の候補）\(show(p.preedit)) 実際 \(show(r.commit))")
                }
            }

            switch key.op {
            case .modified:
                handled(0, "T13")
                if r.state != kStateIdle {
                    fail("T13", "CONVERTING で修飾付きの \(name) の後の状態が IDLE でない: \(r.viewDescription)")
                }
                commitsAll("T13")
                return r.handled == 0
            case .space:
                step(key.shift ? -1 : 1, key.shift ? "T08" : "T07")
            case .down:
                step(1, "T07")
            case .up:
                step(-1, "T08")
            case .left:
                if key.shift { resize(false) } else { focusMove(max(f - 1, 0), "T19") }
            case .right:
                if key.shift { resize(true) } else { focusMove(min(f + 1, max(pSegs.count - 1, 0)), "T19") }
            case .home:
                focusMove(0, "T20")
            case .end:
                focusMove(max(pSegs.count - 1, 0), "T20")
            case .script(let form):
                handled(1, "T23")
                noCommit("T23")
                guard stillConverting("T23") else { break }
                if r.listID != p.listID || r.count != p.count {
                    fail("T23", "\(name) で注目文節の候補一覧が変わった。前: \(p.viewDescription) / 後: \(r.viewDescription)")
                }
                if Int(r.focusedSegment) != f { fail("T23", "\(name) で注目が動いた（\(f) → \(r.focusedSegment)）") }
                if r.showsCandidates { fail("T23", "\(name) で文字種を変えた後に SOH_RESPONSE_SHOW_CANDIDATES が立っている") }
                othersUnchanged("T23", except: f)
                if f < segs.count, let reading = segs[f].reading {
                    switch formExpectation(form, reading: reading) {
                    case .text(let want):
                        if !same(segs[f].text, want) {
                            fail("T23", "文字種 \(form.rawValue) を指定した後の注目文節の表記: 期待 \(show(want)) 実際 \(show(segs[f].text))")
                        }
                    case .unchanged:
                        if r.selected != p.selected {
                            fail("T23", "読み \(show(reading)) の一覧にない文字種 \(form.rawValue) を指定したのに選択が変わった（selected_index \(p.selected) → \(r.selected)、表記 \(show(f < pSegs.count ? pSegs[f].text : nil)) → \(show(segs[f].text))）。4.2: 指定した形が一覧にない場合は、選択を変えない")
                        }
                    case .unknown:
                        break
                    }
                }
            case .enter:
                handled(1, "T09")
                if r.state != kStateIdle {
                    fail("T09", "CONVERTING + Enter の後の状態が IDLE でない: \(r.viewDescription)")
                }
                commitsAll("T09")
            case .escape, .backspace:
                handled(1, "T10")
                if let conv = s.conv, conv.byReconvert {
                    // 4.7: a conversion started by reconvert goes back to the original text.
                    if r.state != kStateIdle {
                        fail("T10", "再変換中の \(name) の後の状態が IDLE でない: \(r.viewDescription)")
                    }
                    if let original = conv.originalText, !same(r.commit, original) {
                        fail("T10", "再変換中の \(name) の commit: 期待（元の文字列）\(show(original)) 実際 \(show(r.commit))")
                    }
                } else {
                    noCommit("T10")
                    if r.state != kStateComposing {
                        fail("T10", "CONVERTING + \(name) の後の状態が COMPOSING でない: \(r.viewDescription)")
                    } else {
                        if !same(r.preedit, pReading) {
                            fail("T10", "CONVERTING + \(name) の後の preedit: 期待（かなの読み全体）\(show(pReading)) 実際 \(show(r.preedit))")
                        }
                        if r.caret != r.preeditLen {
                            fail("T10", "CONVERTING + \(name) の後のキャレットが末尾にない: \(r.viewDescription)")
                        }
                    }
                }
            case .char(let cp):
                guard isPrintable(cp) else { return r.handled == 0 }
                if startsComposition(cp) {
                    handled(1, "T11")
                    if r.state != kStateComposing {
                        fail("T11", "CONVERTING + \(name) の後の状態が COMPOSING でない: \(r.viewDescription)")
                    }
                    commitsAll("T11")
                } else {
                    handled(0, "T24")
                    if r.state != kStateIdle {
                        fail("T24", "CONVERTING で入力を開始できない文字 \(name) の後の状態が IDLE でない: \(r.viewDescription)")
                    }
                    commitsAll("T24")
                    return r.handled == 0
                }
            case .tab, .deleteForward, .other:
                handled(1, "T12")
                noCommit("T12")
                sameView("T12", "消費して無視するはず")
            }
            return false

        default:
            return r.handled == 0
        }
    }

    // MARK: Observation

    func observe(_ s: Sess, _ r: Resp, _ origin: Origin) {
        let pre = s.last
        let preSegs = s.segments
        let preList = s.currentList
        checkShape(r)
        if let p = pre {
            if r.generation < p.generation {
                fail("U09", "generation が減った: \(p.generation) → \(r.generation)")
            } else if r.generation == p.generation {
                let changed = p.preeditBytes != r.preeditBytes || p.caret != r.caret || p.listID != r.listID
                    || p.count != r.count || (r.count > 0 && p.selected != r.selected)
                    || p.segmentCount != r.segmentCount
                    || (r.segmentCount > 0 && p.focusedSegment != r.focusedSegment)
                    || p.inputMode != r.inputMode
                if changed {
                    fail("U10", "preedit・キャレット・文節・候補一覧・選択・入力モードのどれかが変わったのに generation が \(r.generation) のまま。前: \(p.viewDescription) / 後: \(r.viewDescription)")
                }
            }
        }

        // Read what the response describes. These calls change nothing.
        let segs = fetchSegments(s, count: r.state == kStateConverting ? r.segmentCount : 0)
        let list = fetchCandidates(s, count: r.count)
        checkSegments(r, segs, list)

        var passedEvent: SohKeyEvent? = nil
        var isQuery = false
        var expectedMode = s.mode
        var chosenIndex: Int? = nil
        var startedByReconvert: String? = nil
        switch origin {
        case .create:
            isQuery = true
            if r.state != kStateIdle { fail("A01", "新しいセッションが IDLE でない: \(r.viewDescription)") }
            if r.inputMode != kModeHiragana { fail("A01", "新しいセッションの input_mode がひらがなでない: \(modeName(r.inputMode))") }
            if r.handled != 0 { fail("U02", "soh_session_snapshot の handled = \(r.handled)（0 のはず）") }
            if !r.commitBytes.isEmpty { fail("A04", "soh_session_snapshot の commit が空でない: \(show(r.commit))") }
        case .snapshot:
            isQuery = true
            if r.handled != 0 { fail("U02", "soh_session_snapshot の handled = \(r.handled)（0 のはず）") }
            if !r.commitBytes.isEmpty { fail("A04", "soh_session_snapshot の commit が空でない: \(show(r.commit))") }
            if let p = pre, !p.sameView(as: r) || p.generation != r.generation {
                fail("A04", "snapshot が現在の状態と一致しない。直前: \(p.viewDescription) / snapshot: \(r.viewDescription)")
            }
        case .commit:
            if r.handled != 1 { fail("U02", "soh_session_commit の handled = \(r.handled)（1 のはず）") }
            if r.state != kStateIdle { fail("A02", "soh_session_commit の後の状態が IDLE でない: \(r.viewDescription)") }
            if let p = pre { checkCommitted(p, r, id: "A02", what: "soh_session_commit") }
        case .cancel:
            if r.handled != 1 { fail("U02", "soh_session_cancel の handled = \(r.handled)（1 のはず）") }
            if !r.commitBytes.isEmpty { fail("A03", "soh_session_cancel が commit を返した: \(show(r.commit))") }
            if r.state != kStateIdle { fail("A03", "soh_session_cancel の後の状態が IDLE でない: \(r.viewDescription)") }
        case .select(let id):
            if r.handled != 1 { fail("U02", "soh_session_select_candidate の handled = \(r.handled)（1 のはず）") }
            if !r.commitBytes.isEmpty { fail("A05", "soh_session_select_candidate が commit を返した: \(show(r.commit))") }
            if r.state != kStateConverting { fail("A05", "選択後の状態が CONVERTING でない: \(r.viewDescription)") }
            if let p = pre {
                if p.listID != r.listID || p.count != r.count {
                    fail("A05", "選択で候補一覧が変わった。前: \(p.viewDescription) / 後: \(r.viewDescription)")
                }
                if p.focusedSegment != r.focusedSegment || p.segmentCount != r.segmentCount {
                    fail("A05", "soh_session_select_candidate で注目か文節の数が変わった。前: \(p.viewDescription) / 後: \(r.viewDescription)")
                }
                let f = Int(p.focusedSegment)
                if segs.count == preSegs.count {
                    for (i, g) in segs.enumerated() where i != f && !g.sameContent(as: preSegs[i]) {
                        fail("A05", "選択で、関係のない文節 \(i) が変わった: \(describeSegments(preSegs)) → \(describeSegments(segs))")
                        break
                    }
                }
            }
            if Int(r.selected) < list.count, list[Int(r.selected)].id != id {
                fail("A05", "選択した id = \(id) ではなく id = \(list[Int(r.selected)].id)（位置 \(r.selected)）が選択されている")
            }
            if r.state == kStateConverting && !r.showsCandidates {
                fail("A05", "soh_session_select_candidate の応答に SOH_RESPONSE_SHOW_CANDIDATES が立っていない（4.2）")
            }
        case .choose(let id):
            if r.handled != 1 { fail("U02", "soh_session_choose_candidate の handled = \(r.handled)（1 のはず）") }
            if let p = pre {
                let f = Int(p.focusedSegment)
                chosenIndex = preList.firstIndex { $0.id == id }
                let chosen = chosenIndex.map { preList[$0] }
                if f == Int(p.segmentCount) - 1 {
                    // The last segment: the whole composition is committed.
                    if r.state != kStateIdle {
                        fail("A07", "最後の文節での soh_session_choose_candidate の後の状態が IDLE でない: \(r.viewDescription)")
                    }
                    if let c = chosen, f < preSegs.count {
                        var bytes: [UInt8] = []
                        for (i, g) in preSegs.enumerated() { bytes += i == f ? c.textBytes : g.textBytes }
                        if r.commitBytes != bytes {
                            fail("A07", "最後の文節での soh_session_choose_candidate の commit: 期待 \(show(decodeUTF8(bytes))) 実際 \(show(r.commit))")
                        }
                    }
                } else {
                    if !r.commitBytes.isEmpty { fail("A07", "最後でない文節での soh_session_choose_candidate が commit を返した: \(show(r.commit))") }
                    if r.state != kStateConverting {
                        fail("A07", "最後でない文節での soh_session_choose_candidate の後の状態が CONVERTING でない: \(r.viewDescription)")
                    } else {
                        if Int(r.focusedSegment) != f + 1 {
                            fail("A07", "soh_session_choose_candidate の後の注目: 期待 文節 \(f + 1) 実際 \(r.focusedSegment)")
                        }
                        if r.showsCandidates {
                            fail("A07", "soh_session_choose_candidate で注目が次の文節へ移ったのに SOH_RESPONSE_SHOW_CANDIDATES が立っている（4.2）")
                        }
                        if segs.count != preSegs.count {
                            fail("A07", "soh_session_choose_candidate で文節の数が変わった: \(describeSegments(preSegs)) → \(describeSegments(segs))")
                        } else {
                            if let c = chosen, f < segs.count, segs[f].textBytes != c.textBytes {
                                fail("A07", "選んだ候補 \(show(c.text)) が文節 \(f) の表記になっていない: \(show(segs[f].text))")
                            }
                            for (i, g) in segs.enumerated() where i != f && !g.sameContent(as: preSegs[i]) {
                                fail("A07", "soh_session_choose_candidate で、関係のない文節 \(i) が変わった: \(describeSegments(preSegs)) → \(describeSegments(segs))")
                                break
                            }
                            if f < segs.count, segs[f].readingBytes != preSegs[f].readingBytes {
                                fail("A07", "soh_session_choose_candidate で文節 \(f) の読みが変わった")
                            }
                        }
                    }
                }
            }
        case .setMode(let mode):
            if r.handled != 1 { fail("U02", "soh_session_set_input_mode の handled = \(r.handled)（1 のはず）") }
            expectedMode = mode
            if let p = pre {
                if p.inputMode == mode {
                    if !p.sameView(as: r) || !r.commitBytes.isEmpty {
                        fail("A08", "同じ入力モードを指定したのに状態が変わった、または commit が返った。前: \(p.viewDescription) / 後: \(r.viewDescription) commit = \(show(r.commit))")
                    }
                } else {
                    if r.state != kStateIdle { fail("A08", "入力モードを切り替えた後の状態が IDLE でない: \(r.viewDescription)") }
                    checkCommitted(p, r, id: "A08", what: "soh_session_set_input_mode")
                }
            }
        case .reconvert(let text):
            if r.handled != 1 { fail("U02", "soh_session_reconvert の handled = \(r.handled)（1 のはず）") }
            if !r.commitBytes.isEmpty { fail("A09", "soh_session_reconvert が commit を返した: \(show(r.commit))") }
            if r.state != kStateConverting {
                fail("A09", "soh_session_reconvert の後の状態が CONVERTING でない: \(r.viewDescription)")
            } else {
                if !r.reconverting { fail("A09", "soh_session_reconvert の応答に SOH_RESPONSE_RECONVERTING が立っていない") }
                if r.showsCandidates { fail("A09", "再変換を始めた直後に SOH_RESPONSE_SHOW_CANDIDATES が立っている") }
                if r.focusedSegment != 0 { fail("A09", "再変換を始めた直後の注目が先頭の文節でない（focused_segment = \(r.focusedSegment)）") }
                if r.selected != 0 { fail("A09", "再変換を始めた直後に先頭の候補が選ばれていない（selected_index = \(r.selected)）") }
            }
            if let p = pre, p.state != kStateIdle || p.inputMode != kModeHiragana {
                fail("A09", "IDLE かつひらがなモードでないセッションへの soh_session_reconvert が OK を返した（UNSUPPORTED のはず）。前: \(p.viewDescription)")
            }
            startedByReconvert = text
        case .key(let ev):
            if let p = pre {
                if checkKey(s, p, preSegs, preList, ev, r, segs, list) { passedEvent = ev }
            }
        case .rawKey(let ev):
            // An event the case did not expect to be accepted. The response is
            // still the state after the call, so it is tracked as returned.
            if r.handled == 0 { passedEvent = ev }
        }

        if r.inputMode != expectedMode && (r.inputMode == kModeHiragana || r.inputMode == kModeDirect) {
            fail("U21", "input_mode: 期待 \(modeName(expectedMode)) 実際 \(modeName(r.inputMode))")
        }
        if r.inputMode == kModeDirect && r.state != kStateIdle {
            fail("U21", "英数モードなのに IDLE でない: \(r.viewDescription)")
        }
        s.mode = r.inputMode == kModeDirect ? kModeDirect : (r.inputMode == kModeHiragana ? kModeHiragana : expectedMode)

        if !isQuery, let c = r.commit, !c.isEmpty {
            s.committed += c
            s.client += c
        }
        track(s, pre: pre, preSegs: preSegs, r, segs, list, origin: origin, chosenIndex: chosenIndex,
              startedByReconvert: startedByReconvert)
        s.segments = segs
        s.currentList = list
        s.last = r

        // Contract 4, step 4: after commit, preedit and candidates were applied,
        // an event with handled = 0 goes to the client application.
        if let ev = passedEvent { passthrough(s, normalized(ev)) }

        if !isQuery {
            var out = SohResponse()
            let st = soh_session_snapshot(s.ptr, &out)
            if st != kStatusOK {
                fail("A06", "呼び出し後の soh_session_snapshot が \(statusName(st)) を返した")
            } else {
                let snap = Resp(out)
                if snap.handled != 0 || !snap.commitBytes.isEmpty {
                    fail("A04", "soh_session_snapshot の handled = \(snap.handled)、commit = \(show(snap.commit))（0 と空のはず）")
                }
                if !r.sameView(as: snap) || r.generation != snap.generation {
                    fail("A06", "呼び出し後の snapshot が、返された状態と違う。応答: \(r.viewDescription) / snapshot: \(snap.viewDescription)")
                }
            }
        }
    }

    /// What soh_session_commit commits (contract 3, 4.3): while composing, the
    /// displayed text with the unfinished spelling fixed; while converting, the
    /// selected candidate of every segment.
    private func checkCommitted(_ p: Resp, _ r: Resp, id: String, what: String) {
        switch p.state {
        case kStateIdle:
            if !r.commitBytes.isEmpty {
                fail(id, "IDLE のセッションへの \(what) が空でない commit を返した: \(show(r.commit))")
            }
        case kStateComposing:
            if let shown = p.preedit {
                let variants = fixVariants(shown, caretUTF16: Int(p.caret))
                if r.commit == nil || !variants.contains(where: { same($0, r.commit) }) {
                    fail(id, "\(what) の commit: 期待 \(show(variants)) 実際 \(show(r.commit))")
                }
            }
        default:
            if !same(r.commit, p.preedit) {
                fail(id, "\(what) の commit が、全文節の選択中の候補（表示していた文字列）と違う: 表示 \(show(p.preedit)) commit \(show(r.commit))")
            }
        }
    }

    private func close(_ s: Sess, _ id: UInt64) {
        if id != 0 && s.closedSet.insert(id).inserted { s.closedOrder.append(id) }
    }

    /// Contract 4.2 and 4.5: lists belong to segments, keep their id, content,
    /// order and selection while the segment exists, and are never reused.
    private func track(
        _ s: Sess, pre: Resp?, preSegs: [Seg], _ r: Resp, _ segs: [Seg], _ list: [Cand], origin: Origin,
        chosenIndex: Int?, startedByReconvert: String?
    ) {
        let wasConverting = pre?.state == kStateConverting
        if r.state != kStateConverting && r.reconverting {
            fail("U23", "変換中でない応答に SOH_RESPONSE_RECONVERTING が立っている: \(r.viewDescription)")
        }
        guard r.state == kStateConverting else {
            if let conv = s.conv {
                for (_, id) in conv.listByIndex { close(s, id) }
            }
            if let p = pre { close(s, p.listID) }
            s.conv = nil
            return
        }
        let reading = segs.compactMap { $0.reading }.joined()
        let f = Int(r.focusedSegment)
        var conv: Conversion
        if wasConverting, let c = s.conv {
            conv = c
            if segs.count == Int(r.segmentCount), let known = conv.reading, !same(known, reading) {
                fail("S04", "変換の途中で読み全体が変わった: \(show(known)) → \(show(reading))（\(describeSegments(segs))）")
            }
            if let p = pre, case .choose = origin, let i = chosenIndex {
                conv.selectedByList[p.listID] = UInt32(i)
            }
            // A resize replaces the lists of the focused segment and of every
            // segment after it. Find where the segmentation starts to differ.
            let oldReadings = preSegs.map { $0.readingBytes }
            let newReadings = segs.map { $0.readingBytes }
            if oldReadings != newReadings {
                var d = 0
                while d < oldReadings.count && d < newReadings.count && oldReadings[d] == newReadings[d] { d += 1 }
                for (index, id) in conv.listByIndex where index >= d {
                    close(s, id)
                    conv.listByIndex[index] = nil
                }
                for key in Array(conv.allowEphemeralByIndex.keys) where key >= d {
                    conv.allowEphemeralByIndex[key] = nil
                }
                let ephNow = (s.features & kFeatureWorkContext) != 0
                for idx in d..<segs.count {
                    conv.allowEphemeralByIndex[idx] = ephNow
                }
            }
        } else {
            if let c = s.conv { for (_, id) in c.listByIndex { close(s, id) } }
            conv = Conversion()
            conv.reading = segs.count == Int(r.segmentCount) ? reading : nil
            conv.defaultAllowEphemeral = (s.features & kFeatureWorkContext) != 0
            if let text = startedByReconvert {
                conv.byReconvert = true
                conv.originalText = text
            }
            s.conv = conv
        }
        if !conv.byReconvert && r.reconverting {
            fail("U23", "soh_session_reconvert で始めていない変換に SOH_RESPONSE_RECONVERTING が立っている")
        }
        if conv.byReconvert && !r.reconverting {
            fail("U23", "soh_session_reconvert で始めた変換の途中の応答に SOH_RESPONSE_RECONVERTING が立っていない（4.7: その変換が終わるまで、すべての応答に立つ）: \(r.viewDescription)")
        }

        guard r.listID != 0 else { return }
        if s.closedSet.contains(r.listID) {
            fail("C06", "閉じた候補一覧の candidate_list_id = \(r.listID) が再び使われた")
        }
        if let known = conv.listByIndex[f] {
            if known != r.listID {
                fail("C11", "文節 \(f) へ戻ったのに candidate_list_id が違う: 前 \(known) 今 \(r.listID)（文節の区切りは変わっていない）")
                close(s, known)
                conv.listByIndex[f] = r.listID
            }
        } else {
            if s.lists[r.listID] != nil {
                fail("C06", "文節 \(f) の candidate_list_id = \(r.listID) は、このセッションの別の一覧で既に使われた値")
            }
            conv.listByIndex[f] = r.listID
        }
        if let known = s.lists[r.listID] {
            if known != list {
                fail("C05", "同じ candidate_list_id = \(r.listID) の一覧が変わった。最初: \(describeList(known)) / 今: \(describeList(list))")
            }
        } else {
            s.lists[r.listID] = list
            let allowEph = conv.allowEphemeralByIndex[f] ?? conv.defaultAllowEphemeral
            checkNewList(list, segmentReading: f < segs.count ? segs[f].reading : nil, allowEphemeral: allowEph)
        }
        // The selection of a list changes only by an operation on its segment.
        let focusMoved = pre.map { Int($0.focusedSegment) != f || $0.state != kStateConverting } ?? true
        if focusMoved, wasConverting, let stored = conv.selectedByList[r.listID], stored != r.selected {
            fail("C11", "文節 \(f) へ戻ったのに選択位置が違う: 前 \(stored) 今 \(r.selected)（candidate_list_id = \(r.listID)）")
        }
        conv.selectedByList[r.listID] = r.selected
    }

    /// Contract 6: with any status other than OK, a non-NULL output is zero-filled.
    func checkZeroed(_ what: String, _ out: SohResponse) {
        if !isZeroed(out) {
            fail("E03", "\(what): OK 以外なのに出力（SohResponse）がゼロで埋められていない")
        }
    }

    func checkZeroed(_ what: String, _ out: SohCandidate) {
        if !isZeroed(out) {
            fail("E03", "\(what): OK 以外なのに出力（SohCandidate）がゼロで埋められていない")
        }
    }

    func checkZeroed(_ what: String, _ out: SohSegment) {
        if !isZeroed(out) {
            fail("E03", "\(what): OK 以外なのに出力（SohSegment）がゼロで埋められていない")
        }
    }

    /// Contract 6: a call that returns anything other than OK changes nothing.
    func checkUnchangedAfterError(_ s: Sess, _ what: String) {
        var out = SohResponse()
        let st = soh_session_snapshot(s.ptr, &out)
        guard st == kStatusOK else {
            fail("E02", "\(what) の後の soh_session_snapshot が \(statusName(st)) を返した")
            return
        }
        let snap = Resp(out)
        if let cur = s.last, !cur.sameView(as: snap) || snap.generation < cur.generation {
            fail("E02", "\(what) が状態を変えた。前: \(cur.viewDescription) / 後: \(snap.viewDescription)")
        }
    }

    /// Contract 4.9 / 4.10: feature/context/adaptation calls never change an open conversion's view or candidate list.
    func checkViewFrozen(_ s: Sess, _ what: String) {
        var out = SohResponse()
        let st = soh_session_snapshot(s.ptr, &out)
        guard st == kStatusOK else {
            fail("E02", "\(what) の後の soh_session_snapshot が \(statusName(st)) を返した")
            return
        }
        let snap = Resp(out)
        if let cur = s.last {
            if !cur.sameView(as: snap) || snap.generation < cur.generation {
                fail("C05", "\(what) が変換中または未確定の表示状態を変えた。前: \(cur.viewDescription) / 後: \(snap.viewDescription)")
            }
            if cur.state == kStateConverting {
                let segs = fetchSegments(s, count: snap.segmentCount)
                if segs != s.segments {
                    fail("C05", "\(what) が開いている文節構成を変えた")
                }
                let list = fetchCandidates(s, count: snap.count)
                if list != s.currentList {
                    fail("C05", "\(what) が開いている候補一覧を変えた。前: \(describeList(s.currentList)) / 後: \(describeList(list))")
                }
            }
        }
    }

    // MARK: Calls

    private func finish(_ s: Sess, _ what: String, _ st: Int32, _ out: SohResponse, _ expected: Set<Int32>,
                        _ origin: Origin) -> (Int32, Resp?) {
        if !expected.contains(st) {
            fail("E01", "\(what): 期待 \(names(expected)) 実際 \(statusName(st))")
        }
        if st == kStatusOK {
            let r = Resp(out)
            observe(s, r, origin)
            return (st, r)
        }
        checkZeroed("\(what) → \(statusName(st))", out)
        checkUnchangedAfterError(s, "\(what) → \(statusName(st))")
        return (st, nil)
    }

    @discardableResult
    func doKey(_ s: Sess, _ ev: SohKeyEvent, raw: Bool = false, expected: Set<Int32> = [kStatusOK]) -> (Int32, Resp?) {
        var e = ev
        var out = sentinelResponse()
        let st = soh_session_handle_key(s.ptr, &e, &out)
        return finish(s, "soh_session_handle_key(\(describe(ev)))", st, out, expected, raw ? .rawKey(ev) : .key(ev))
    }

    @discardableResult
    func doCommit(_ s: Sess, expected: Set<Int32> = [kStatusOK]) -> (Int32, Resp?) {
        var out = sentinelResponse()
        let st = soh_session_commit(s.ptr, &out)
        return finish(s, "soh_session_commit", st, out, expected, .commit)
    }

    @discardableResult
    func doCancel(_ s: Sess, expected: Set<Int32> = [kStatusOK]) -> (Int32, Resp?) {
        var out = sentinelResponse()
        let st = soh_session_cancel(s.ptr, &out)
        return finish(s, "soh_session_cancel", st, out, expected, .cancel)
    }

    @discardableResult
    func doSnapshot(_ s: Sess, expected: Set<Int32> = [kStatusOK]) -> (Int32, Resp?) {
        var out = sentinelResponse()
        let st = soh_session_snapshot(s.ptr, &out)
        if !expected.contains(st) {
            fail("E01", "soh_session_snapshot: 期待 \(names(expected)) 実際 \(statusName(st))")
        }
        if st == kStatusOK {
            let r = Resp(out)
            observe(s, r, .snapshot)
            return (st, r)
        }
        checkZeroed("soh_session_snapshot → \(statusName(st))", out)
        return (st, nil)
    }

    @discardableResult
    func doSelect(_ s: Sess, listID: UInt64, candidateID: UInt64, choose: Bool = false,
                  expected: Set<Int32> = [kStatusOK]) -> (Int32, Resp?) {
        var out = sentinelResponse()
        if choose {
            let st = soh_session_choose_candidate(s.ptr, listID, candidateID, &out)
            return finish(s, "soh_session_choose_candidate(list = \(listID), id = \(candidateID))", st, out, expected,
                          .choose(candidateID: candidateID))
        }
        let st = soh_session_select_candidate(s.ptr, listID, candidateID, &out)
        return finish(s, "soh_session_select_candidate(list = \(listID), id = \(candidateID))", st, out, expected,
                      .select(candidateID: candidateID))
    }

    @discardableResult
    func doSetMode(_ s: Sess, _ mode: UInt32, expected: Set<Int32> = [kStatusOK]) -> (Int32, Resp?) {
        var out = sentinelResponse()
        let st = soh_session_set_input_mode(s.ptr, mode, &out)
        return finish(s, "soh_session_set_input_mode(\(modeName(mode)))", st, out, expected, .setMode(mode))
    }

    @discardableResult
    func doReconvert(_ s: Sess, bytes: [UInt8], expected: Set<Int32> = [kStatusOK]) -> (Int32, Resp?) {
        var out = sentinelResponse()
        let text = decodeUTF8(bytes)
        // A non-NULL pointer is passed even for an empty text, so that the
        // empty case is told apart from a NULL pointer.
        var buffer = bytes.isEmpty ? [UInt8(0)] : bytes
        let st = buffer.withUnsafeMutableBufferPointer { p in
            soh_session_reconvert(s.ptr, p.baseAddress, bytes.count, &out)
        }
        return finish(s, "soh_session_reconvert(\(show(text))、\(bytes.count) バイト)", st, out, expected,
                      .reconvert(text ?? ""))
    }

    func names(_ statuses: Set<Int32>) -> String {
        return statuses.sorted().map(statusName).joined(separator: " または ")
    }

    func expectedStatuses(_ expect: JSONObject?) -> Set<Int32> {
        if let s = expect?["status"] as? String, let v = statusByName[s] { return [v] }
        if let a = expect?["status_any_of"] as? [String] {
            return Set(a.compactMap { statusByName[$0] })
        }
        return [kStatusOK]
    }

    func keyEvent(from args: JSONObject) -> SohKeyEvent {
        let kind = keyKindByName[(args["kind"] as? String) ?? "other"] ?? kKeyOther
        var cp: UInt32 = 0
        if let c = args["char"] as? String, let u = c.unicodeScalars.first {
            cp = u.value
        } else if let n = args["codepoint"] as? NSNumber {
            cp = n.uint32Value
        }
        return makeKey(kind: kind, codepoint: cp, modifiers: modifiers(from: args))
    }

    func modifiers(from args: JSONObject) -> UInt32 {
        var m: UInt32 = 0
        for name in (args["mods"] as? [String]) ?? [] { m |= modByName[name] ?? 0 }
        return m
    }

    func viaKey(_ via: String) -> SohKeyEvent {
        switch via {
        case "space": return makeKey(kind: kKeySpace)
        case "shift_space": return makeKey(kind: kKeySpace, modifiers: kModShift)
        case "down": return makeKey(kind: kKeyDown)
        default: return makeKey(kind: kKeyUp)
        }
    }

    // MARK: Case expectations

    func checkExpect(_ expect: JSONObject?, resp: Resp?, pre: Resp?, s: Sess, seenLists: Set<UInt64>) {
        guard let e = expect else { return }
        guard let r = resp else { return }  // non-OK status: fields are unspecified; E01/E02 already ran
        func eq<T: Equatable>(_ key: String, _ expected: T, _ actual: T) {
            if expected != actual { fail("X:\(key)", "\(key): 期待 \(expected) 実際 \(actual)") }
        }
        let texts = r.count > 0 ? s.currentList.compactMap { $0.text } : []
        for key in e.keys.sorted() {
            let v = e[key]!
            switch key {
            case "handled":
                eq(key, (v as! NSNumber).uint32Value, r.handled)
            case "state":
                let want = v as! String
                if stateByName[want] != r.state { fail("X:state", "state: 期待 \(want) 実際 \(stateName(r.state))") }
            case "state_any_of":
                let want = v as! [String]
                if !want.contains(where: { stateByName[$0] == r.state }) {
                    fail("X:state", "state: 期待 \(want.joined(separator: " または ")) 実際 \(stateName(r.state))")
                }
            case "commit":
                let want = v as! String
                if !same(r.commit, want) { fail("X:commit", "commit: 期待 \(show(want)) 実際 \(show(r.commit))") }
            case "commit_any_of":
                let want = v as! [String]
                if r.commit == nil || !want.contains(where: { same($0, r.commit) }) {
                    fail("X:commit", "commit: 期待 \(show(want)) 実際 \(show(r.commit))")
                }
            case "preedit":
                let want = v as! String
                if !same(r.preedit, want) { fail("X:preedit", "preedit: 期待 \(show(want)) 実際 \(show(r.preedit))") }
            case "preedit_any_of":
                let want = v as! [String]
                if r.preedit == nil || !want.contains(where: { same($0, r.preedit) }) {
                    fail("X:preedit", "preedit: 期待 \(show(want)) 実際 \(show(r.preedit))")
                }
            case "preedit_len_utf16":
                eq(key, (v as! NSNumber).uint32Value, r.preeditLen)
            case "caret_utf16":
                eq(key, (v as! NSNumber).uint32Value, r.caret)
            case "focus_start_utf16":
                eq(key, (v as! NSNumber).uint32Value, r.focusStart)
            case "focus_len_utf16":
                eq(key, (v as! NSNumber).uint32Value, r.focusLen)
            case "candidate_count":
                eq(key, (v as! NSNumber).uint32Value, r.count)
            case "candidate_count_min":
                let want = (v as! NSNumber).uint32Value
                if r.count < want { fail("X:candidate_count", "candidate_count: 期待 \(want) 以上 実際 \(r.count)") }
            case "selected_index":
                if r.count == 0 {
                    fail("X:selected_index", "selected_index: 候補一覧がない（\(r.viewDescription)）")
                } else {
                    let want = (v as? String) == "last" ? r.count - 1 : (v as! NSNumber).uint32Value
                    eq(key, want, r.selected)
                }
            case "selected_text":
                let want = v as! String
                let actual = Int(r.selected) < s.currentList.count && r.count > 0 ? s.currentList[Int(r.selected)].text : nil
                if !same(actual, want) {
                    fail("X:selected_text", "選択中の候補: 期待 \(show(want)) 実際 \(actual == nil ? "なし" : show(actual))")
                }
            case "selected_source":
                let want = sourceByName[v as! String]
                let actual = Int(r.selected) < s.currentList.count && r.count > 0 ? s.currentList[Int(r.selected)].source : nil
                if actual != want {
                    fail("X:selected_source", "選択中の候補の由来: 期待 \(v as! String) 実際 \(actual.map(sourceName) ?? "なし")")
                }
            case "first_candidate":
                let want = v as! String
                let actual = r.count > 0 ? s.currentList.first?.text : nil
                if !same(actual, want) {
                    fail("X:first_candidate", "先頭候補: 期待 \(show(want)) 実際 \(actual == nil ? "なし" : show(actual))。一覧 \(describeList(s.currentList))")
                }
            case "first_candidate_source":
                let want = sourceByName[v as! String]
                let actual = r.count > 0 ? s.currentList.first?.source : nil
                if actual != want {
                    fail("X:first_candidate_source", "先頭候補の由来: 期待 \(v as! String) 実際 \(actual.map(sourceName) ?? "なし")")
                }
            case "candidates_include":
                for want in v as! [String] where !texts.contains(where: { same($0, want) }) {
                    fail("X:candidates_include", "候補一覧に \(show(want)) がない。一覧 \(describeList(r.count > 0 ? s.currentList : []))")
                }
            case "candidates_exclude":
                for want in v as! [String] where texts.contains(where: { same($0, want) }) {
                    fail("X:candidates_exclude", "候補一覧に \(show(want)) がある（ないはず）。一覧 \(describeList(s.currentList))")
                }
            case "candidates_groups":
                // Every text of a group is in the list, before every text of the next group.
                var previousMax = -1
                var previousGroup: [String] = []
                for group in v as! [[String]] {
                    var positions: [Int] = []
                    for want in group {
                        guard let i = texts.firstIndex(where: { same($0, want) }) else {
                            fail("X:candidates_groups", "候補一覧に \(show(want)) がない。一覧 \(describeList(s.currentList))")
                            continue
                        }
                        positions.append(i)
                        if i < previousMax {
                            fail("X:candidates_groups", "候補 \(show(want))（位置 \(i)）が、\(previousGroup.map { show($0) }.joined(separator: "、")) のどれかより前にある。一覧 \(describeList(s.currentList))")
                        }
                    }
                    previousMax = max(previousMax, positions.max() ?? previousMax)
                    previousGroup = group
                }
            case "candidates_exact":
                let want = v as! [String]
                if texts.count != want.count || !zip(texts, want).allSatisfy({ same($0, $1) }) {
                    fail("X:candidates_exact", "候補一覧: 期待 \(want.map { show($0) }.joined(separator: ", ")) 実際 \(describeList(s.currentList))")
                }
            case "candidates_reading":
                let want = v as! String
                if r.count == 0 { fail("X:candidates_reading", "候補一覧がない（\(r.viewDescription)）") }
                for (i, c) in s.currentList.enumerated() where r.count > 0 && !same(c.reading, want) {
                    fail("X:candidates_reading", "候補 \(i)（\(show(c.text))）の reading: 期待 \(show(want)) 実際 \(show(c.reading))")
                }
            case "list_id":
                switch v as! String {
                case "zero":
                    if r.listID != 0 { fail("X:list_id", "candidate_list_id: 期待 0 実際 \(r.listID)") }
                case "nonzero":
                    if r.listID == 0 { fail("X:list_id", "candidate_list_id: 期待 0 以外 実際 0") }
                case "same":
                    if r.listID == 0 || r.listID != (pre?.listID ?? 0) {
                        fail("X:list_id", "candidate_list_id: 期待 直前と同じ（\(pre?.listID ?? 0)） 実際 \(r.listID)")
                    }
                default:
                    if r.listID == 0 || seenLists.contains(r.listID) {
                        fail("X:list_id", "candidate_list_id: 期待 このセッションで未使用の新しい値 実際 \(r.listID)（既出: \(seenLists.sorted())）")
                    }
                }
            case "same_list_as", "different_list_from", "same_selection_as":
                let name = v as! String
                guard let saved = s.remembered[name] else {
                    fail("R01", "ケースの誤り: \"\(name)\" という名前で覚えた一覧がない")
                    continue
                }
                if key == "same_list_as", r.listID != saved.list {
                    fail("X:same_list_as", "candidate_list_id: 期待 \"\(name)\" と同じ（\(saved.list)） 実際 \(r.listID)")
                }
                if key == "different_list_from", r.listID == saved.list || r.listID == 0 {
                    fail("X:different_list_from", "candidate_list_id: 期待 \"\(name)\"（\(saved.list)）と違う 0 以外の値 実際 \(r.listID)")
                }
                if key == "same_selection_as", r.selected != saved.selected {
                    fail("X:same_selection_as", "selected_index: 期待 \"\(name)\" と同じ（\(saved.selected)） 実際 \(r.selected)")
                }
            case "unchanged":
                if let p = pre {
                    if !p.sameView(as: r) {
                        fail("X:unchanged", "状態が変わった。前: \(p.viewDescription) / 後: \(r.viewDescription)")
                    }
                    if !r.commitBytes.isEmpty {
                        fail("X:unchanged", "変化しないはずの呼び出しが commit = \(show(r.commit)) を返した")
                    }
                }
            case "segment_count":
                eq(key, (v as! NSNumber).uint32Value, r.segmentCount)
            case "focused_segment":
                if r.segmentCount == 0 {
                    fail("X:focused_segment", "focused_segment: 文節がない（\(r.viewDescription)）")
                } else {
                    eq(key, (v as! NSNumber).uint32Value, r.focusedSegment)
                }
            case "segments":
                let want = v as! [String]
                let actual = s.segments.map { $0.text ?? "?" }
                if actual.count != want.count || !zip(actual, want).allSatisfy({ same($0, $1) }) {
                    fail("X:segments", "文節の表記: 期待 \(want.joined(separator: "｜")) 実際 \(actual.joined(separator: "｜"))")
                }
            case "segment_readings":
                let want = v as! [String]
                let actual = s.segments.map { $0.reading ?? "?" }
                if actual.count != want.count || !zip(actual, want).allSatisfy({ same($0, $1) }) {
                    fail("X:segment_readings", "文節の読み: 期待 \(want.joined(separator: "｜")) 実際 \(actual.joined(separator: "｜"))")
                }
            case "focused_text", "focused_reading":
                let want = v as! String
                let f = Int(r.focusedSegment)
                let actual: String? = r.segmentCount > 0 && f < s.segments.count
                    ? (key == "focused_text" ? s.segments[f].text : s.segments[f].reading) : nil
                if !same(actual, want) {
                    fail("X:\(key)", "\(key): 期待 \(show(want)) 実際 \(actual == nil ? "なし" : show(actual))（\(describeSegments(s.segments))）")
                }
            case "input_mode":
                let want = v as! String
                if modeByName[want] != r.inputMode { fail("X:input_mode", "input_mode: 期待 \(want) 実際 \(modeName(r.inputMode))") }
            case "flags":
                var want: UInt32 = 0
                for name in v as! [String] { want |= flagByName[name] ?? 0 }
                if want != r.flags { fail("X:flags", "flags: 期待 \(flagsName(want)) 実際 \(flagsName(r.flags))") }
            default:
                break
            }
        }
    }

    private func checkFinal(_ final: [String: JSONObject]) {
        for name in final.keys.sorted() {
            guard let s = sessions[name] else {
                fail("R01", "ケースの誤り: final が存在しないセッション \(name) を参照している")
                continue
            }
            let f = final[name]!
            if let want = f["committed"] as? String, !same(s.committed, want) {
                fail("F:committed", "セッション \(name) が確定した文字列の連結: 期待 \(show(want)) 実際 \(show(s.committed))")
            }
            if let want = f["committed_any_of"] as? [String], !want.contains(where: { same($0, s.committed) }) {
                fail("F:committed", "セッション \(name) が確定した文字列の連結: 期待 \(show(want)) 実際 \(show(s.committed))")
            }
            if let want = f["client"] as? String, !same(s.client, want) {
                fail("F:client", "セッション \(name) のクライアント側の文字列: 期待 \(show(want)) 実際 \(show(s.client))")
            }
            if let want = f["state"] as? String, let l = s.last, stateByName[want] != l.state {
                fail("F:state", "セッション \(name) の最終状態: 期待 \(want) 実際 \(stateName(l.state))")
            }
            if let want = f["preedit"] as? String, let l = s.last, !same(l.preedit, want) {
                fail("F:preedit", "セッション \(name) の最終 preedit: 期待 \(show(want)) 実際 \(show(l.preedit))")
            }
            if let want = f["input_mode"] as? String, let l = s.last, modeByName[want] != l.inputMode {
                fail("F:input_mode", "セッション \(name) の最終 input_mode: 期待 \(want) 実際 \(modeName(l.inputMode))")
            }
        }
    }

    // MARK: Steps

    func run(_ tc: TestCase) {
        guard setUp() else { return }
        for step in tc.steps {
            stepLabel = step.label
            execute(step)
            if fatal { break }
        }
        if !fatal {
            stepLabel = "final"
            checkFinal(tc.final)
        }
        stepLabel = "teardown"
        tearDown()
    }

    private func execute(_ step: Step) {
        let args = step.args
        switch step.op {
        case "new_session":
            if sessions[step.session] != nil {
                fail("R01", "ケースの誤り: セッション \(step.session) は既にある")
                return
            }
            createSession(step.session)
        case "free_session":
            guard let s = sessions[step.session] else {
                fail("R01", "ケースの誤り: セッション \(step.session) がない")
                return
            }
            soh_session_free(s.ptr)
            s.ptr = nil
            sessions[step.session] = nil
        case "free_engine":
            guard let e = engine else {
                fail("R01", "ケースの誤り: エンジンは既に解放済み")
                return
            }
            soh_engine_free(e)
            engine = nil
        case "learner_new", "learner_free", "learner_save", "learner_open", "learner_delete",
             "learner_forget_last", "learner_forget_reading", "learner_clear", "learner_stats":
            executeLearnerOp(step, args)
        case "ffi":
            runFFI(step)
        case "fuzz":
            runFuzz(step)
        default:
            guard let s = session(step.session) else { return }
            executeOnSession(step, s, args)
            if let name = args["remember"] as? String, let l = s.last {
                s.remembered[name] = (l.listID, l.selected)
            }
        }
    }

    private func target(_ s: Sess, _ args: JSONObject, _ what: String) -> Cand? {
        guard let cur = s.last, cur.count > 0, !s.currentList.isEmpty else {
            fail("X:\(what)", "候補一覧がないため選べない（\(s.last?.viewDescription ?? "状態不明")）")
            return nil
        }
        if let text = args["text"] as? String {
            if let c = s.currentList.first(where: { same($0.text, text) }) { return c }
            fail("X:\(what)", "候補一覧に \(show(text)) がない。一覧 \(describeList(s.currentList))")
            return nil
        }
        if (args["index"] as? String) == "last" { return s.currentList.last }
        if let n = args["index"] as? NSNumber {
            guard n.intValue >= 0, n.intValue < s.currentList.count else {
                fail("X:\(what)", "位置 \(n.intValue) の候補がない（\(s.currentList.count) 件）")
                return nil
            }
            return s.currentList[n.intValue]
        }
        return nil
    }

    private func executeOnSession(_ step: Step, _ s: Sess, _ args: JSONObject) {
        let expected = expectedStatuses(step.expect)
        switch step.op {
        case "key":
            let times = (args["repeat"] as? NSNumber)?.intValue ?? 1
            let ev = keyEvent(from: args)
            var pre = s.last
            var seen = Set(s.lists.keys)
            var last: Resp? = nil
            for _ in 0..<max(times, 1) {
                pre = s.last
                seen = Set(s.lists.keys)
                let (_, r) = doKey(s, ev, expected: expected)
                last = r
            }
            checkExpect(step.expect, resp: last, pre: pre, s: s, seenLists: seen)
        case "type":
            let text = args["text"] as! String
            let times = (args["repeat"] as? NSNumber)?.intValue ?? 1
            let mods = modifiers(from: args)
            var pre = s.last
            var seen = Set(s.lists.keys)
            var last: Resp? = nil
            for _ in 0..<max(times, 1) {
                for u in text.unicodeScalars {
                    pre = s.last
                    seen = Set(s.lists.keys)
                    let (_, r) = doKey(s, charKey(u, modifiers: mods), expected: expected)
                    last = r
                }
            }
            checkExpect(step.expect, resp: last, pre: pre, s: s, seenLists: seen)
        case "commit":
            let pre = s.last
            let seen = Set(s.lists.keys)
            let (_, r) = doCommit(s, expected: expected)
            checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
        case "cancel":
            let pre = s.last
            let seen = Set(s.lists.keys)
            let (_, r) = doCancel(s, expected: expected)
            checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
        case "snapshot":
            let pre = s.last
            let seen = Set(s.lists.keys)
            let (_, r) = doSnapshot(s, expected: expected)
            checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
        case "set_mode":
            let pre = s.last
            let seen = Set(s.lists.keys)
            let mode = modeByName[args["mode"] as! String] ?? kModeHiragana
            let (_, r) = doSetMode(s, mode, expected: expected)
            checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
        case "set_features":
            var bits: UInt32 = 0
            if let names = args["features"] as? [String] {
                for name in names { bits |= featureByName[name] ?? 0 }
            } else if let n = args["bits"] as? NSNumber {
                bits = n.uint32Value
            }
            let st = soh_session_set_features(s.ptr, bits)
            if !expected.contains(st) {
                fail("E01", "soh_session_set_features(0x\(String(bits, radix: 16))): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            if st == kStatusOK {
                s.features = bits
            }
            checkViewFrozen(s, "soh_session_set_features(0x\(String(bits, radix: 16)))")
        case "set_context":
            let scope = (args["scope"] as? NSNumber)?.uint64Value ?? 1
            var bytes: [UInt8] = []
            if let t = args["text"] as? String {
                let times = max((args["repeat"] as? NSNumber)?.intValue ?? 1, 1)
                let prefixBytes = (args["prefix"] as? String).map { Array($0.utf8) } ?? []
                let unit = Array(t.utf8)
                let suffixBytes = (args["suffix"] as? String).map { Array($0.utf8) } ?? []
                bytes.reserveCapacity(prefixBytes.count + unit.count * times + suffixBytes.count)
                bytes.append(contentsOf: prefixBytes)
                for _ in 0..<times { bytes.append(contentsOf: unit) }
                bytes.append(contentsOf: suffixBytes)
            } else if let a = args["bytes"] as? [NSNumber] {
                bytes = a.map { $0.uint8Value }
            }
            let st = bytes.withUnsafeBufferPointer { p in
                soh_session_set_context(s.ptr, scope, p.baseAddress, p.count)
            }
            if !expected.contains(st) {
                fail("E01", "soh_session_set_context(scope = \(scope), len = \(bytes.count)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            checkViewFrozen(s, "soh_session_set_context(scope = \(scope))")
        case "clear_context":
            let st = soh_session_clear_context(s.ptr)
            if !expected.contains(st) {
                fail("E01", "soh_session_clear_context: 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            checkViewFrozen(s, "soh_session_clear_context")
        case "clear_adaptation":
            let st = soh_session_clear_adaptation(s.ptr)
            if !expected.contains(st) {
                fail("E01", "soh_session_clear_adaptation: 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            checkViewFrozen(s, "soh_session_clear_adaptation")
        case "set_learner":
            let lName = (args["learner"] as? String) ?? "L1"
            let lPtr: OpaquePointer?
            if lName == "none" {
                lPtr = nil
            } else {
                guard let found = learners[lName] else {
                    fail("R01", "ケースの誤り: 個人学習ストア \(lName) がない")
                    return
                }
                lPtr = found
            }
            let st = soh_session_set_learner(s.ptr, lPtr)
            if !expected.contains(st) {
                fail("E01", "soh_session_set_learner(\(lName)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            checkViewFrozen(s, "soh_session_set_learner(\(lName))")
        case "reconvert":
            let pre = s.last
            let seen = Set(s.lists.keys)
            var bytes: [UInt8] = []
            if let t = args["text"] as? String {
                bytes = Array(t.utf8)
            } else if let a = args["bytes"] as? [NSNumber] {
                bytes = a.map { $0.uint8Value }
            }
            let (_, r) = doReconvert(s, bytes: bytes, expected: expected)
            checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
        case "select", "choose":
            guard let cur = s.last, let t = target(s, args, step.op) else { return }
            let seen = Set(s.lists.keys)
            let (_, r) = doSelect(s, listID: cur.listID, candidateID: t.id, choose: step.op == "choose", expected: expected)
            checkExpect(step.expect, resp: r, pre: cur, s: s, seenLists: seen)
        case "select_all":
            guard let cur = s.last, cur.count > 0, !s.currentList.isEmpty else {
                fail("X:select", "候補一覧がないため選択できない（\(s.last?.viewDescription ?? "状態不明")）")
                return
            }
            let list = s.currentList
            for (i, c) in list.enumerated().reversed() {
                let (_, r) = doSelect(s, listID: cur.listID, candidateID: c.id)
                if let r = r, r.selected != UInt32(i) {
                    fail("X:select", "id = \(c.id)（位置 \(i)、\(show(c.text))）を選んだのに selected_index = \(r.selected)")
                }
            }
            checkExpect(step.expect, resp: s.last, pre: cur, s: s, seenLists: Set(s.lists.keys))
        case "select_raw":
            runSelectRaw(step, s, expected)
        case "move_to":
            let text = args["text"] as! String
            let ev = viaKey(args["via"] as! String)
            guard let start = s.last, start.count > 0 else {
                fail("X:move_to", "候補一覧がないため移動できない（\(s.last?.viewDescription ?? "状態不明")）")
                return
            }
            var found = same(s.selectedText, text)
            var presses = 0
            while !found && presses < Int(start.count) {
                doKey(s, ev)
                presses += 1
                found = same(s.selectedText, text)
            }
            if !found {
                fail("X:move_to", "\(presses) 回移動しても \(show(text)) に到達しない。一覧 \(describeList(s.currentList))")
            }
            checkExpect(step.expect, resp: s.last, pre: start, s: s, seenLists: Set(s.lists.keys))
        case "walk":
            let ev = viaKey(args["via"] as! String)
            guard let start = s.last, start.count > 0 else {
                fail("X:walk", "候補一覧がないため移動できない（\(s.last?.viewDescription ?? "状態不明")）")
                return
            }
            let full = args["presses"] == nil || (args["presses"] as? String) == "full"
            let presses = full ? Int(start.count) : (args["presses"] as! NSNumber).intValue
            var visited = Set<UInt32>()
            for _ in 0..<presses {
                let (_, r) = doKey(s, ev)
                if let r = r { visited.insert(r.selected) }
            }
            if full, let end = s.last {
                if end.selected != start.selected || end.listID != start.listID {
                    fail("X:walk", "候補数ぶん移動した後に元の位置へ戻らない。開始: \(start.viewDescription) / 終了: \(end.viewDescription)")
                }
                if visited.count != Int(start.count) {
                    fail("X:walk", "一巡で通った位置が \(visited.count) 種類（候補は \(start.count) 件）")
                }
            }
            checkExpect(step.expect, resp: s.last, pre: start, s: s, seenLists: Set(s.lists.keys))
        case "candidate":
            let count = s.last?.count ?? 0
            let index = rawIndex(args["index"], count: count)
            var c = sentinelCandidate()
            let st = soh_session_candidate(s.ptr, index, &c)
            if !expected.contains(st) {
                fail("E01", "soh_session_candidate(index = \(index)): 期待 \(names(expected)) 実際 \(statusName(st))（candidate_count = \(count)）")
            }
            if st != kStatusOK {
                checkZeroed("soh_session_candidate(index = \(index)) → \(statusName(st))", c)
                checkUnchangedAfterError(s, "soh_session_candidate(index = \(index)) → \(statusName(st))")
            }
        case "resize_to":
            // Presses Shift+← / Shift+→ until the focused segment covers exactly
            // this reading (contract 4.5). The target must start where the
            // focused segment starts.
            let want = args["reading"] as! String
            let wantUnits = want.unicodeScalars.count
            guard let start = s.last, start.state == kStateConverting else {
                fail("X:resize_to", "変換中でないため文節を伸縮できない（\(s.last?.viewDescription ?? "状態不明")）")
                return
            }
            var presses = 0
            while presses < 600 {
                guard let cur = s.last, cur.state == kStateConverting, Int(cur.focusedSegment) < s.segments.count,
                      let reading = s.segments[Int(cur.focusedSegment)].reading else { break }
                let units = reading.unicodeScalars.count
                if units == wantUnits { break }
                let before = cur
                doKey(s, makeKey(kind: units > wantUnits ? kKeyLeft : kKeyRight, modifiers: kModShift))
                presses += 1
                if let after = s.last, after.sameView(as: before) { break }
            }
            let f = Int(s.last?.focusedSegment ?? 0)
            let actual = f < s.segments.count ? s.segments[f].reading : nil
            if !same(actual, want) {
                fail("X:resize_to", "\(presses) 回伸縮しても注目文節の読みが \(show(want)) にならない: \(describeSegments(s.segments))")
            }
            checkExpect(step.expect, resp: s.last, pre: start, s: s, seenLists: Set(s.lists.keys))
        case "focus_to":
            let want = (args["index"] as! NSNumber).intValue
            guard let start = s.last, start.state == kStateConverting else {
                fail("X:focus_to", "変換中でないため注目を移せない（\(s.last?.viewDescription ?? "状態不明")）")
                return
            }
            var presses = 0
            while let cur = s.last, cur.state == kStateConverting, Int(cur.focusedSegment) != want, presses < 600 {
                let before = cur
                doKey(s, makeKey(kind: Int(cur.focusedSegment) > want ? kKeyLeft : kKeyRight))
                presses += 1
                if let after = s.last, after.sameView(as: before) { break }
            }
            if Int(s.last?.focusedSegment ?? UInt32.max) != want || s.last?.state != kStateConverting {
                fail("X:focus_to", "\(presses) 回移動しても注目が文節 \(want) にならない: \(s.last?.viewDescription ?? "状態不明")")
            }
            checkExpect(step.expect, resp: s.last, pre: start, s: s, seenLists: Set(s.lists.keys))
        case "segment":
            let count = s.last?.segmentCount ?? 0
            let index = rawIndex(args["index"], count: count)
            var g = sentinelSegment()
            let st = soh_session_segment(s.ptr, index, &g)
            if !expected.contains(st) {
                fail("E01", "soh_session_segment(index = \(index)): 期待 \(names(expected)) 実際 \(statusName(st))（segment_count = \(count)）")
            }
            if st != kStatusOK {
                checkZeroed("soh_session_segment(index = \(index)) → \(statusName(st))", g)
                checkUnchangedAfterError(s, "soh_session_segment(index = \(index)) → \(statusName(st))")
            }
        default:
            fail("R01", "実行器の誤り: 未対応の op \(step.op)")
        }
    }

    private func rawIndex(_ v: Any?, count: UInt32) -> UInt32 {
        if let name = v as? String {
            switch name {
            case "count": return count
            case "last": return count == 0 ? 0 : count - 1
            default: return UInt32.max
            }
        }
        return (v as? NSNumber)?.uint32Value ?? 0
    }

    private func runSelectRaw(_ step: Step, _ s: Sess, _ expected: Set<Int32>) {
        let args = step.args
        let current = s.last?.listID ?? 0
        var listID: UInt64 = 0
        var sourceList = s.currentList
        switch args["list"] as! String {
        case "current":
            listID = current
        case "previous":
            guard let prev = s.closedOrder.last else {
                fail("R01", "ケースの誤り: 閉じた候補一覧がまだない")
                return
            }
            listID = prev
            if sourceList.isEmpty { sourceList = s.lists[prev] ?? [] }
        case "remembered":
            guard let saved = s.remembered[(args["name"] as? String) ?? ""] else {
                fail("R01", "ケースの誤り: \"\(args["name"] ?? "")\" という名前で覚えた一覧がない")
                return
            }
            listID = saved.list
            sourceList = s.lists[saved.list] ?? []
        case "bogus":
            var v: UInt64 = 0x7EDC_BA98_7654_3210
            while v == 0 || v == current || s.lists[v] != nil { v &+= 1 }
            listID = v
            if sourceList.isEmpty, let prev = s.closedOrder.last { sourceList = s.lists[prev] ?? [] }
        default:
            listID = 0
            if sourceList.isEmpty, let prev = s.closedOrder.last { sourceList = s.lists[prev] ?? [] }
        }
        var candidateID: UInt64 = 0
        let idSpec = args["id"] as! String
        if idSpec == "bogus" {
            var known = Set(s.currentList.map { $0.id })
            for (_, l) in s.lists { for c in l { known.insert(c.id) } }
            var v: UInt64 = 0x6A09_E667_F3BC_C908
            while known.contains(v) { v &+= 1 }
            candidateID = v
        } else {
            let i = Int(idSpec.dropFirst(6)) ?? 0
            if i < sourceList.count {
                candidateID = sourceList[i].id
            } else if sourceList.isEmpty {
                candidateID = UInt64(i) + 1
            } else {
                fail("R01", "ケースの誤り: 位置 \(i) の候補がない（\(sourceList.count) 件）")
                return
            }
        }
        let pre = s.last
        let seen = Set(s.lists.keys)
        let choose = (args["fn"] as? String) == "choose"
        let (_, r) = doSelect(s, listID: listID, candidateID: candidateID, choose: choose, expected: expected)
        checkExpect(step.expect, resp: r, pre: pre, s: s, seenLists: seen)
    }

    private func executeLearnerOp(_ step: Step, _ args: JSONObject) {
        let expected = expectedStatuses(step.expect)
        let lName = (args["learner"] as? String) ?? "L1"
        func checkAllSessionsFrozen(_ what: String) {
            for (_, s) in sessions.sorted(by: { $0.key < $1.key }) {
                checkViewFrozen(s, what)
            }
        }
        switch step.op {
        case "learner_new":
            let abi = (args["abi"] as? NSNumber)?.uint32Value ?? UInt32(SOH_ABI_VERSION)
            var ptr: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
            let st = soh_learner_new(abi, &ptr)
            if !expected.contains(st) {
                fail("E01", "soh_learner_new(abi = \(abi)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            if st == kStatusOK {
                if let p = ptr {
                    if let old = learners[lName] { soh_learner_free(old) }
                    learners[lName] = p
                } else {
                    fail("A00", "soh_learner_new が OK を返したのに *out_learner が NULL")
                }
            } else if ptr != nil {
                fail("E03", "soh_learner_new(abi = \(abi)) → \(statusName(st)): OK 以外なのに *out_learner が NULL になっていない")
            }
        case "learner_free":
            guard let l = learners.removeValue(forKey: lName) else {
                fail("R01", "ケースの誤り: 個人学習ストア \(lName) がない")
                return
            }
            soh_learner_free(l)
        case "learner_save":
            guard let l = learners[lName] else {
                fail("R01", "ケースの誤り: 個人学習ストア \(lName) がない")
                return
            }
            guard let dir = ensureLearnerDir() else { return }
            let rel = args["file"] as! String
            let full = (dir as NSString).appendingPathComponent(rel)
            var bytes = Array(full.utf8)
            let st = bytes.withUnsafeMutableBufferPointer { p in
                soh_learner_save_file(l, p.baseAddress, p.count)
            }
            if !expected.contains(st) {
                fail("E01", "soh_learner_save_file(\(rel)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            if st == kStatusOK, let cp = args["check_perms"] as? NSNumber, cp.boolValue {
                let fm = FileManager.default
                if let attrs = try? fm.attributesOfItem(atPath: full),
                   let perm = (attrs[.posixPermissions] as? NSNumber)?.uint16Value {
                    if (perm & 0o777) != 0o600 {
                        fail("X:perms", "soh_learner_save_file(\(rel)) のファイル権限: 期待 0600 実際 \(String(format: "0%03o", perm & 0o777))")
                    }
                } else {
                    fail("X:perms", "soh_learner_save_file(\(rel)) 後に保存ファイル属性を取得できない")
                }
                if rel.contains("/") {
                    let parent = (full as NSString).deletingLastPathComponent
                    if let attrs = try? fm.attributesOfItem(atPath: parent),
                       let perm = (attrs[.posixPermissions] as? NSNumber)?.uint16Value {
                        if (perm & 0o777) != 0o700 {
                            fail("X:perms", "soh_learner_save_file(\(rel)) が作成した親ディレクトリ権限: 期待 0700 実際 \(String(format: "0%03o", perm & 0o777))")
                        }
                    } else {
                        fail("X:perms", "soh_learner_save_file(\(rel)) 後に親ディレクトリ属性を取得できない")
                    }
                }
            }
        case "learner_open":
            guard let dir = ensureLearnerDir() else { return }
            let rel = args["file"] as! String
            let full = (dir as NSString).appendingPathComponent(rel)
            let abi = (args["abi"] as? NSNumber)?.uint32Value ?? UInt32(SOH_ABI_VERSION)
            var bytes = Array(full.utf8)
            var ptr: OpaquePointer? = OpaquePointer(bitPattern: 0x10)
            let st = bytes.withUnsafeMutableBufferPointer { p in
                soh_learner_open_file(abi, p.baseAddress, p.count, &ptr)
            }
            if !expected.contains(st) {
                fail("E01", "soh_learner_open_file(\(rel), abi = \(abi)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            if st == kStatusOK {
                if let p = ptr {
                    if let old = learners[lName] { soh_learner_free(old) }
                    learners[lName] = p
                } else {
                    fail("A00", "soh_learner_open_file が OK を返したのに *out_learner が NULL")
                }
            } else if ptr != nil {
                fail("E03", "soh_learner_open_file(\(rel)) → \(statusName(st)): OK 以外なのに *out_learner が NULL になっていない")
            }
        case "learner_delete":
            guard let dir = ensureLearnerDir() else { return }
            let rel = args["file"] as! String
            let full = (dir as NSString).appendingPathComponent(rel)
            var bytes = Array(full.utf8)
            let st = bytes.withUnsafeMutableBufferPointer { p in
                soh_learner_delete_file(p.baseAddress, p.count)
            }
            if !expected.contains(st) {
                fail("E01", "soh_learner_delete_file(\(rel)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
        case "learner_forget_last":
            guard let l = learners[lName] else {
                fail("R01", "ケースの誤り: 個人学習ストア \(lName) がない")
                return
            }
            var removed: UInt32 = 0xA5A5_A5A5
            let st = soh_learner_forget_last(l, &removed)
            if !expected.contains(st) {
                fail("E01", "soh_learner_forget_last(\(lName)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            if st != kStatusOK {
                if removed != 0 {
                    fail("E03", "soh_learner_forget_last → \(statusName(st)): OK 以外なのに *out_removed が 0 でない（\(removed)）")
                }
            } else if let e = step.expect {
                if let want = (e["value"] as? NSNumber)?.uint32Value, removed != want {
                    fail("X:value", "soh_learner_forget_last(\(lName)) removed: 期待 \(want) 実際 \(removed)")
                }
                if let wantMin = (e["value_min"] as? NSNumber)?.uint32Value, removed < wantMin {
                    fail("X:value_min", "soh_learner_forget_last(\(lName)) removed: 期待 \(wantMin) 以上 実際 \(removed)")
                }
            }
            checkAllSessionsFrozen("soh_learner_forget_last(\(lName))")
        case "learner_forget_reading":
            guard let l = learners[lName] else {
                fail("R01", "ケースの誤り: 個人学習ストア \(lName) がない")
                return
            }
            var bytes: [UInt8] = []
            if let r = args["reading"] as? String {
                bytes = Array(r.utf8)
            } else if let a = args["bytes"] as? [NSNumber] {
                bytes = a.map { $0.uint8Value }
            }
            var buffer = bytes.isEmpty ? [UInt8(0)] : bytes
            var removed: UInt32 = 0xA5A5_A5A5
            let st = buffer.withUnsafeMutableBufferPointer { p in
                soh_learner_forget_reading(l, p.baseAddress, bytes.count, &removed)
            }
            if !expected.contains(st) {
                fail("E01", "soh_learner_forget_reading(\(lName)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            if st != kStatusOK {
                if removed != 0 {
                    fail("E03", "soh_learner_forget_reading → \(statusName(st)): OK 以外なのに *out_removed が 0 でない（\(removed)）")
                }
            } else if let e = step.expect {
                if let want = (e["value"] as? NSNumber)?.uint32Value, removed != want {
                    fail("X:value", "soh_learner_forget_reading(\(lName)) removed: 期待 \(want) 実際 \(removed)")
                }
                if let wantMin = (e["value_min"] as? NSNumber)?.uint32Value, removed < wantMin {
                    fail("X:value_min", "soh_learner_forget_reading(\(lName)) removed: 期待 \(wantMin) 以上 実際 \(removed)")
                }
            }
            checkAllSessionsFrozen("soh_learner_forget_reading(\(lName))")
        case "learner_clear":
            guard let l = learners[lName] else {
                fail("R01", "ケースの誤り: 個人学習ストア \(lName) がない")
                return
            }
            let st = soh_learner_clear(l)
            if !expected.contains(st) {
                fail("E01", "soh_learner_clear(\(lName)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            checkAllSessionsFrozen("soh_learner_clear(\(lName))")
        case "learner_stats":
            guard let l = learners[lName] else {
                fail("R01", "ケースの誤り: 個人学習ストア \(lName) がない")
                return
            }
            var stats = sentinelLearnerStats()
            let st = soh_learner_stats(l, &stats)
            if !expected.contains(st) {
                fail("E01", "soh_learner_stats(\(lName)): 期待 \(names(expected)) 実際 \(statusName(st))")
            }
            if st != kStatusOK {
                if !isZeroed(stats) {
                    fail("E03", "soh_learner_stats → \(statusName(st)): OK 以外なのに SohLearnerStats がゼロで埋められていない")
                }
                return
            }
            if let rem = args["remember"] as? String {
                rememberedRevisions[rem] = stats.revision
            }
            guard let e = step.expect else { return }
            if let want = (e["unigram_count"] as? NSNumber)?.uint32Value, stats.unigram_count != want {
                fail("X:unigram_count", "unigram_count: 期待 \(want) 実際 \(stats.unigram_count)")
            }
            if let wantMin = (e["unigram_count_min"] as? NSNumber)?.uint32Value, stats.unigram_count < wantMin {
                fail("X:unigram_count_min", "unigram_count: 期待 \(wantMin) 以上 実際 \(stats.unigram_count)")
            }
            if let want = (e["pair_count"] as? NSNumber)?.uint32Value, stats.pair_count != want {
                fail("X:pair_count", "pair_count: 期待 \(want) 実際 \(stats.pair_count)")
            }
            if let wantMin = (e["pair_count_min"] as? NSNumber)?.uint32Value, stats.pair_count < wantMin {
                fail("X:pair_count_min", "pair_count: 期待 \(wantMin) 以上 実際 \(stats.pair_count)")
            }
            if let want = (e["revision"] as? NSNumber)?.uint64Value, stats.revision != want {
                fail("X:revision", "revision: 期待 \(want) 実際 \(stats.revision)")
            }
            if let gt = e["revision_gt"] {
                let threshold: UInt64
                if let n = gt as? NSNumber {
                    threshold = n.uint64Value
                } else if let name = gt as? String, let saved = rememberedRevisions[name] {
                    threshold = saved
                } else {
                    fail("R01", "ケースの誤り: revision_gt が参照する名前 \(gt) が未記録")
                    return
                }
                if stats.revision <= threshold {
                    fail("X:revision_gt", "revision: 期待 \(threshold) より大きい 実際 \(stats.revision)")
                }
            }
            if let eq = e["revision_eq"] {
                let want: UInt64
                if let n = eq as? NSNumber {
                    want = n.uint64Value
                } else if let name = eq as? String, let saved = rememberedRevisions[name] {
                    want = saved
                } else {
                    fail("R01", "ケースの誤り: revision_eq が参照する名前 \(eq) が未記録")
                    return
                }
                if stats.revision != want {
                    fail("X:revision_eq", "revision: 期待 \(want) 実際 \(stats.revision)")
                }
            }
        default:
            fail("R01", "実行器の誤り: 未対応の learner op \(step.op)")
        }
    }
}
