// Soh basic-sentence runner — drives the product through the C ABI only.
//
// For every case in tests/conversion/cases it types `keys` one key at a time,
// presses Space, records what the product shows (FORMAT.md section 2) and
// classifies the result (FORMAT.md section 3). The classification is written
// from FORMAT.md alone; it shares no code with any other scorer.
//
// Usage:
//   soh-conversion --cases DIR --out DIR [--dictionary PATH] [--name NAME]
//                  [--engine-revision TEXT] [--machine TEXT] [--filter TEXT]
//
// Exit status: 0 when every `required` case passes, 1 when one does not,
// 2 for a usage, case-file or engine error.

import Foundation

setvbuf(stdout, nil, _IOLBF, 0)

func die(_ message: String) -> Never {
    FileHandle.standardError.write(("error: " + message + "\n").data(using: .utf8)!)
    exit(2)
}

// MARK: Thin helpers over include/soh_core.h

let kOK = Int32(SOH_STATUS_OK)

func bytes(_ s: SohStr) -> [UInt8] {
    guard s.len_bytes > 0, let p = s.ptr else { return [] }
    return Array(UnsafeBufferPointer(start: p, count: s.len_bytes))
}

func text(_ s: SohStr) -> String {
    return String(decoding: bytes(s), as: UTF8.self)
}

struct View {
    var status: Int32
    var handled: UInt32 = 0
    var state: UInt32 = 0
    var preedit = ""
    var commit = ""
    var segmentCount = 0
    var focused = 0
    var candidateCount = 0
}

struct Segment: Equatable {
    var reading: String
    var surface: String
}

final class Session {
    let ptr: OpaquePointer

    init?(engine: OpaquePointer) {
        var p: OpaquePointer? = nil
        guard soh_session_new(engine, &p) == kOK, let s = p else { return nil }
        ptr = s
    }

    deinit { soh_session_free(ptr) }

    private func view(_ st: Int32, _ r: SohResponse) -> View {
        guard st == kOK else { return View(status: st) }
        return View(status: st, handled: r.handled, state: r.state, preedit: text(r.preedit), commit: text(r.commit),
                    segmentCount: Int(r.segment_count), focused: Int(r.focused_segment), candidateCount: Int(r.candidate_count))
    }

    func key(kind: UInt32, codepoint: UInt32 = 0, modifiers: UInt32 = 0) -> View {
        var ev = SohKeyEvent(kind: kind, codepoint: codepoint, modifiers: modifiers)
        var out = SohResponse()
        let st = soh_session_handle_key(ptr, &ev, &out)
        return view(st, out)
    }

    func snapshot() -> View {
        var out = SohResponse()
        let st = soh_session_snapshot(ptr, &out)
        return view(st, out)
    }

    func cancel() {
        var out = SohResponse()
        _ = soh_session_cancel(ptr, &out)
    }

    func segments(_ count: Int) -> [Segment]? {
        var out: [Segment] = []
        for i in 0..<count {
            var g = SohSegment()
            guard soh_session_segment(ptr, UInt32(i), &g) == kOK else { return nil }
            out.append(Segment(reading: text(g.reading), surface: text(g.text)))
        }
        return out
    }

    func candidates(_ count: Int, limit: Int) -> [String]? {
        var out: [String] = []
        for i in 0..<min(count, limit) {
            var c = SohCandidate()
            guard soh_session_candidate(ptr, UInt32(i), &c) == kOK else { return nil }
            out.append(text(c.text))
        }
        return out
    }
}

// MARK: Cases (FORMAT.md section 1)

struct CaseSegment {
    let reading: String
    let accept: [String]
}

struct Case {
    let file: String
    let id: String
    let tier: String
    let tags: [String]
    let keys: String
    let reading: String
    let segments: [CaseSegment]
    let accept: [String]
    let require: String
}

func loadCases(_ dir: String) -> [Case] {
    let fm = FileManager.default
    guard let names = try? fm.contentsOfDirectory(atPath: dir) else { die("\(dir): cannot list") }
    var out: [Case] = []
    var seen = Set<String>()
    for name in names.filter({ $0.hasSuffix(".json") }).sorted() {
        let path = (dir as NSString).appendingPathComponent(name)
        guard let data = fm.contents(atPath: path),
              let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cases = root["cases"] as? [[String: Any]] else { die("\(path): not a case file") }
        for c in cases {
            guard let id = c["id"] as? String, let tier = c["tier"] as? String, let tags = c["tags"] as? [String],
                  let keys = c["keys"] as? String, let reading = c["reading"] as? String,
                  let segs = c["segments"] as? [[String: Any]], let accept = c["accept"] as? [String],
                  let require = c["require"] as? String else { die("\(path): a case lacks a required field") }
            guard tier == "required" || tier == "measured" else { die("\(path) \(id): unknown tier \(tier)") }
            guard require == "top1" || require == "reachable" else { die("\(path) \(id): unknown require \(require)") }
            guard seen.insert(id).inserted else { die("\(path) \(id): duplicate id") }
            var segments: [CaseSegment] = []
            for s in segs {
                guard let r = s["reading"] as? String, let a = s["accept"] as? [String] else { die("\(path) \(id): bad segment") }
                segments.append(CaseSegment(reading: r, accept: a))
            }
            out.append(Case(file: name, id: id, tier: tier, tags: tags, keys: keys, reading: reading,
                            segments: segments, accept: accept, require: require))
        }
    }
    if out.isEmpty { die("\(dir): no cases") }
    return out
}

// MARK: Running one case

let kMaxCandidates = 50

struct Outcome {
    var top: [String] = []
    var segments: [Segment]? = nil
    var forced: [(reading: String, candidates: [String])]? = nil
    var ms: Double = 0
    var error: String? = nil
    /// `keys` did not produce the case's `reading` (class 入力).
    var inputMismatch = false
    var typedReading = ""
    var convertedReading = ""
    /// Why the segments could not be aligned with the case, when they could not.
    var forcedError: String? = nil
    /// Responses to Shift+← / Shift+→ that contract 4.5 does not allow.
    var resizeAnomalies: [String] = []
    var resizePresses = 0
}

/// Exact comparison by encoded bytes (no canonical equivalence, no width folding).
func same(_ a: String, _ b: String) -> Bool { return a.utf8.elementsEqual(b.utf8) }

func units(_ s: String) -> Int { return s.unicodeScalars.count }

func run(_ c: Case, engine: OpaquePointer) -> Outcome {
    var o = Outcome()
    guard let s = Session(engine: engine) else {
        o.error = "soh_session_new が失敗した"
        return o
    }
    defer { s.cancel() }

    // 1. Type the keys one at a time, as a host would pass them.
    var last = s.snapshot()
    for u in c.keys.unicodeScalars {
        let upper = u.value >= 0x41 && u.value <= 0x5A
        last = s.key(kind: SOH_KEY_CHAR, codepoint: u.value, modifiers: upper ? SOH_MOD_SHIFT : 0)
        if last.status != kOK {
            o.error = "入力: 打鍵 U+\(String(u.value, radix: 16)) で soh_session_handle_key が status \(last.status) を返した"
            o.inputMismatch = true
            return o
        }
        if last.handled == 0 || !last.commit.isEmpty {
            o.typedReading = last.preedit
            o.error = "入力: 打鍵 U+\(String(u.value, radix: 16)) が消費されなかった、または途中で確定された"
            o.inputMismatch = true
            return o
        }
    }
    o.typedReading = last.preedit
    guard last.state == UInt32(SOH_STATE_COMPOSING) else {
        o.error = "入力: 打ち終えた時点で COMPOSING でない"
        o.inputMismatch = true
        return o
    }

    // 2. Space. What is shown now is the first result.
    let t0 = DispatchTime.now().uptimeNanoseconds
    let converted = s.key(kind: SOH_KEY_SPACE)
    o.ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000
    guard converted.status == kOK, converted.state == UInt32(SOH_STATE_CONVERTING) else {
        o.error = "Space の後に CONVERTING にならなかった（status \(converted.status)、state \(converted.state)）"
        return o
    }
    guard let first = s.segments(converted.segmentCount), !first.isEmpty else {
        o.error = "soh_session_segment で文節を読めなかった"
        o.top = [converted.preedit]
        return o
    }
    o.convertedReading = first.map { $0.reading }.joined()
    if !same(o.convertedReading, c.reading) {
        // FORMAT.md section 3: judged before every other class.
        o.inputMismatch = true
        o.error = "入力: keys から得た読みが reading と一致しない"
        o.top = [converted.preedit]
        o.segments = first
        return o
    }
    o.top = [converted.preedit]
    o.segments = first

    // 3. Align the segments with the case from left to right with Shift+← and
    //    Shift+→ (contract 4.5), and read the candidates of each one.
    var forced: [(reading: String, candidates: [String])] = []
    var view = converted
    var current = first
    func fail(_ why: String) {
        o.forcedError = why
    }
    align: for (i, want) in c.segments.enumerated() {
        if view.focused != i {
            fail("文節 \(i) に注目できなかった（注目は \(view.focused)）")
            break align
        }
        var guardCount = 0
        while i < current.count, units(current[i].reading) != units(want.reading) {
            let shrink = units(current[i].reading) > units(want.reading)
            let before = current
            view = s.key(kind: shrink ? SOH_KEY_LEFT : SOH_KEY_RIGHT, modifiers: SOH_MOD_SHIFT)
            o.resizePresses += 1
            guardCount += 1
            guard view.status == kOK, view.state == UInt32(SOH_STATE_CONVERTING),
                  let after = s.segments(view.segmentCount), !after.isEmpty else {
                fail("文節 \(i) の伸縮の後に変換中でなくなった、または文節を読めなかった")
                break align
            }
            // Contract 4.5: the focus stays, earlier segments are untouched, the
            // focused reading changes by exactly one unit, the whole reading is kept.
            if view.focused != i { o.resizeAnomalies.append("文節 \(i) の伸縮で注目が \(view.focused) へ動いた") }
            if Array(after.prefix(i)) != Array(before.prefix(i)) { o.resizeAnomalies.append("文節 \(i) の伸縮で前の文節が変わった") }
            if !same(after.map { $0.reading }.joined(), c.reading) { o.resizeAnomalies.append("文節 \(i) の伸縮で読み全体が変わった") }
            if i < after.count {
                let delta = units(after[i].reading) - units(before[i].reading)
                if delta != (shrink ? -1 : 1) {
                    o.resizeAnomalies.append("文節 \(i) の\(shrink ? "縮める" : "伸ばす")操作で読みが \(delta) 単位変わった")
                    if delta == 0 {
                        fail("文節 \(i) をこれ以上\(shrink ? "縮め" : "伸ばせ")られなかった（読み \(units(before[i].reading)) 単位、目標 \(units(want.reading)) 単位）")
                        break align
                    }
                }
            }
            current = after
            if guardCount > 600 {
                fail("文節 \(i) の伸縮が 600 回を超えた")
                break align
            }
        }
        guard i < current.count, same(current[i].reading, want.reading) else {
            fail("文節 \(i) の読みを合わせられなかった")
            break align
        }
        guard let list = s.candidates(view.candidateCount, limit: kMaxCandidates) else {
            fail("文節 \(i) の候補を読めなかった")
            break align
        }
        forced.append((want.reading, list))
        if i + 1 < c.segments.count {
            view = s.key(kind: SOH_KEY_RIGHT)
            guard view.status == kOK, view.state == UInt32(SOH_STATE_CONVERTING) else {
                fail("文節 \(i) から次の文節へ注目を移せなかった")
                break align
            }
        }
    }
    if o.forcedError == nil && forced.count == c.segments.count {
        if current.count != c.segments.count {
            o.forcedError = "区切りを合わせた後の文節の数が \(current.count) 個で、ケースの \(c.segments.count) 個と違う"
        } else {
            o.forced = forced
        }
    }
    return o
}

// MARK: Classification (FORMAT.md section 3)

enum Verdict: String, CaseIterable {
    case pass = "合格"
    case ranking = "順位"
    case segmentation = "文節"
    case missing = "候補欠落"
    case undecidable = "判定不能"
    case input = "入力"
}

/// Boundaries inside the reading, as offsets in Unicode scalar values.
func boundaries(_ readings: [String]) -> Set<Int> {
    var out = Set<Int>()
    var offset = 0
    for r in readings.dropLast() {
        offset += units(r)
        out.insert(offset)
    }
    return out
}

/// Two segmentations contradict when neither refines the other: each has a
/// boundary that falls inside a segment of the other. A result that is only
/// finer or only coarser than the case is not a contradiction.
func contradicts(_ result: [String], _ expected: [String]) -> Bool {
    let a = boundaries(result)
    let b = boundaries(expected)
    return !a.isSubset(of: b) && !b.isSubset(of: a)
}

func classify(_ c: Case, _ o: Outcome) -> Verdict {
    if o.inputMismatch { return .input }
    let forcedOK: Bool? = o.forced.map { forced in
        zip(forced, c.segments).allSatisfy { got, want in
            got.candidates.contains { cand in want.accept.contains { same($0, cand) } }
        }
    }
    if c.require == "top1" {
        if let top = o.top.first, c.accept.contains(where: { same($0, top) }) { return .pass }
    } else if forcedOK == true {
        return .pass
    }
    guard let ok = forcedOK, let segments = o.segments else { return .undecidable }
    if !ok { return .missing }
    return contradicts(segments.map { $0.reading }, c.segments.map { $0.reading }) ? .segmentation : .ranking
}

// MARK: Command line

var casesDir = "tests/conversion/cases"
var outDir = "artifacts/conversion"
var dictionaryPath: String? = nil
var name = "soh"
var engineRevision = "不明"
var machine = "不明"
var filter: String? = nil

var argv = Array(CommandLine.arguments.dropFirst())
func value(_ flag: String) -> String {
    guard !argv.isEmpty else { die("\(flag) には値が必要") }
    return argv.removeFirst()
}
while !argv.isEmpty {
    let a = argv.removeFirst()
    switch a {
    case "--cases": casesDir = value(a)
    case "--out": outDir = value(a)
    case "--dictionary": dictionaryPath = value(a)
    case "--name": name = value(a)
    case "--engine-revision": engineRevision = value(a)
    case "--machine": machine = value(a)
    case "--filter": filter = value(a)
    default: die("不明な引数: \(a)")
    }
}

var engine: OpaquePointer? = nil
var settings: String
if let path = dictionaryPath {
    var pathBytes = Array(path.utf8)
    let st = pathBytes.withUnsafeMutableBufferPointer { p in
        soh_engine_new_with_dictionary(UInt32(SOH_ABI_VERSION), p.baseAddress, p.count, &engine)
    }
    // No silent fallback: a run with the built-in dictionary must not be
    // recorded as a run with the system dictionary.
    guard st == kOK, engine != nil else { die("soh_engine_new_with_dictionary が status \(st) を返した（\(path)）") }
    settings = "C ABI 版 \(SOH_ABI_VERSION)。soh_engine_new_with_dictionary（辞書ファイル: \((path as NSString).lastPathComponent)）。文脈なし、学習なし。打鍵は 1 キーずつ"
} else {
    let st = soh_engine_new(UInt32(SOH_ABI_VERSION), &engine)
    guard st == kOK, engine != nil else { die("soh_engine_new が status \(st) を返した") }
    settings = "C ABI 版 \(SOH_ABI_VERSION)。soh_engine_new（組み込みの人工辞書）。文脈なし、学習なし。打鍵は 1 キーずつ"
}
var labelStr = SohStr()
let dataRevision = soh_engine_dictionary_label(engine, &labelStr) == kOK ? text(labelStr) : "取得できない"

var cases = loadCases(casesDir)
if let f = filter { cases = cases.filter { $0.id.contains(f) || $0.file.contains(f) || $0.tags.contains(f) } }
if cases.isEmpty { die("条件に合うケースがない") }

var results: [[String: Any]] = []
var diagnostics: [[String: Any]] = []
var verdicts: [(Case, Verdict, Outcome)] = []
for c in cases {
    let o = run(c, engine: engine!)
    let v = classify(c, o)
    verdicts.append((c, v, o))
    var r: [String: Any] = ["id": c.id, "top": o.top, "ms": (o.ms * 1000).rounded() / 1000]
    r["segments"] = o.segments.map { $0.map { ["reading": $0.reading, "surface": $0.surface] } } ?? NSNull()
    r["forced"] = o.forced.map { $0.map { ["reading": $0.reading, "candidates": $0.candidates] as [String: Any] } } ?? NSNull()
    r["error"] = o.error ?? NSNull()
    results.append(r)
    var d: [String: Any] = ["id": c.id, "class": v.rawValue, "typed_reading": o.typedReading,
                            "converted_reading": o.convertedReading, "resize_presses": o.resizePresses,
                            "resize_anomalies": o.resizeAnomalies]
    d["forced_error"] = o.forcedError ?? NSNull()
    diagnostics.append(d)
}
soh_engine_free(engine)

// MARK: Output

func write(_ object: Any, _ file: String) {
    let path = (outDir as NSString).appendingPathComponent(file)
    guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) else {
        die("\(path): JSON にできない")
    }
    guard FileManager.default.createFile(atPath: path, contents: data) else { die("\(path): 書き込めない") }
}

do {
    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
} catch {
    die("\(outDir): 作れない")
}

let engineName = "soh-core"
write(["engine": engineName, "engine_revision": engineRevision, "data_revision": dataRevision, "settings": settings,
       "machine": machine, "results": results] as [String: Any], "\(name).json")
write(["engine_revision": engineRevision, "data_revision": dataRevision, "cases": diagnostics] as [String: Any], "\(name)-diagnostics.json")

let tiers = ["required", "measured"]
let classes = Verdict.allCases
func zero() -> [String: Int] {
    var d: [String: Int] = ["計": 0]
    for v in classes { d[v.rawValue] = 0 }
    return d
}
var byTier: [String: [String: Int]] = [:]
var byRequire: [String: [String: [String: Int]]] = [:]
var byTag: [String: [String: [String: Int]]] = [:]
var tagOrder: [String] = []
for t in tiers { byTier[t] = zero() }
for (c, v, _) in verdicts {
    byTier[c.tier]![v.rawValue]! += 1
    byTier[c.tier]!["計"]! += 1
    if byRequire[c.require] == nil { byRequire[c.require] = [tiers[0]: zero(), tiers[1]: zero()] }
    byRequire[c.require]![c.tier]![v.rawValue]! += 1
    byRequire[c.require]![c.tier]!["計"]! += 1
    for tag in c.tags {
        if byTag[tag] == nil {
            byTag[tag] = [tiers[0]: zero(), tiers[1]: zero()]
            tagOrder.append(tag)
        }
        byTag[tag]![c.tier]![v.rawValue]! += 1
        byTag[tag]![c.tier]!["計"]! += 1
    }
}
let notPassed = verdicts.filter { $0.1 != .pass }
let requiredNotPassed = notPassed.filter { $0.0.tier == "required" }
let unaligned = verdicts.filter { $0.2.forcedError != nil }
let anomalies = verdicts.filter { !$0.2.resizeAnomalies.isEmpty }
let totalPresses = verdicts.reduce(0) { $0 + $1.2.resizePresses }

func entry(_ c: Case, _ v: Verdict, _ o: Outcome) -> [String: Any] {
    var e: [String: Any] = ["id": c.id, "class": v.rawValue, "require": c.require, "tags": c.tags,
                            "top": o.top.first ?? "", "accept": c.accept]
    e["segments"] = o.segments.map { $0.map { $0.surface }.joined(separator: "｜") } ?? NSNull()
    e["note"] = o.error ?? o.forcedError ?? NSNull()
    return e
}

write([
    "engine": engineName, "engine_revision": engineRevision, "data_revision": dataRevision, "settings": settings,
    "machine": machine, "case_count": verdicts.count, "classes": classes.map { $0.rawValue },
    "by_tier": byTier, "by_require": byRequire, "by_tag": byTag,
    "required_not_passed": requiredNotPassed.map { entry($0.0, $0.1, $0.2) },
    "measured_not_passed": notPassed.filter { $0.0.tier == "measured" }.map { entry($0.0, $0.1, $0.2) },
    "forced_not_aligned": unaligned.map { ["id": $0.0.id, "reason": $0.2.forcedError ?? ""] },
    "resize_presses": totalPresses,
    "resize_anomalies": anomalies.map { ["id": $0.0.id, "anomalies": $0.2.resizeAnomalies] as [String: Any] },
    "verdicts": Dictionary(uniqueKeysWithValues: verdicts.map { ($0.0.id, $0.1.rawValue) }),
] as [String: Any], "\(name)-summary.json")

func rowText(_ label: String, _ d: [String: Int]) -> String {
    return "| \(label) | " + classes.map { String(d[$0.rawValue] ?? 0) }.joined(separator: " | ") + " | \(d["計"] ?? 0) |"
}
var md: [String] = []
md.append("# 基本文章ケースを製品に通した結果（\(name)）")
md.append("")
md.append("| 項目 | 値 |")
md.append("| --- | --- |")
md.append("| エンジン | \(engineName) |")
md.append("| revision | \(engineRevision) |")
md.append("| 辞書の名前 | \(dataRevision) |")
md.append("| 設定 | \(settings) |")
md.append("| 機種 | \(machine) |")
md.append("| ケース | \(verdicts.count) 件（\(casesDir)） |")
md.append("")
md.append("分類は tests/conversion/FORMAT.md の 3 節による。分母は「計」の列。割合は正答率ではない。")
md.append("")
md.append("## tier 別")
md.append("")
md.append("| tier | " + classes.map { $0.rawValue }.joined(separator: " | ") + " | 計 |")
md.append("| --- | " + classes.map { _ in "---:" }.joined(separator: " | ") + " | ---: |")
for t in tiers { md.append(rowText(t, byTier[t]!)) }
md.append("")
md.append("## require 別")
md.append("")
md.append("| require、tier | " + classes.map { $0.rawValue }.joined(separator: " | ") + " | 計 |")
md.append("| --- | " + classes.map { _ in "---:" }.joined(separator: " | ") + " | ---: |")
for r in ["top1", "reachable"] {
    for t in tiers { if let d = byRequire[r]?[t] { md.append(rowText("\(r)、\(t)", d)) } }
}
md.append("")
md.append("## required で合格しなかったケース（\(requiredNotPassed.count) 件）")
md.append("")
if requiredNotPassed.isEmpty {
    md.append("なし。")
} else {
    md.append("| ID | 分類 | require | 最初の表示 | 最初の区切り | 補足 |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    for (c, v, o) in requiredNotPassed {
        let segs = o.segments.map { $0.map { $0.surface }.joined(separator: "｜") } ?? "—"
        md.append("| \(c.id) | \(v.rawValue) | \(c.require) | \(o.top.first ?? "—") | \(segs) | \(o.error ?? o.forcedError ?? "") |")
    }
}
md.append("")
md.append("## タグ別")
md.append("")
md.append("| タグ、tier | " + classes.map { $0.rawValue }.joined(separator: " | ") + " | 計 |")
md.append("| --- | " + classes.map { _ in "---:" }.joined(separator: " | ") + " | ---: |")
for tag in tagOrder {
    for t in tiers {
        let d = byTag[tag]![t]!
        if d["計"]! > 0 { md.append(rowText("\(tag)、\(t)", d)) }
    }
}
md.append("")
md.append("## 文節の伸縮（区切りをケースに合わせる操作）")
md.append("")
md.append("- Shift+← と Shift+→ を押した回数: \(totalPresses)")
md.append("- 区切りを合わせられなかったケース: \(unaligned.count) 件\(unaligned.isEmpty ? "" : "（" + unaligned.prefix(20).map { $0.0.id }.joined(separator: "、") + (unaligned.count > 20 ? " ほか" : "") + "）")")
md.append("- 伸縮の応答が契約 4.5 と違ったケース: \(anomalies.count) 件\(anomalies.isEmpty ? "" : "（" + anomalies.prefix(20).map { $0.0.id }.joined(separator: "、") + (anomalies.count > 20 ? " ほか" : "") + "）")")
md.append("")
let mdPath = (outDir as NSString).appendingPathComponent("\(name)-summary.md")
guard FileManager.default.createFile(atPath: mdPath, contents: (md.joined(separator: "\n") + "\n").data(using: .utf8)) else {
    die("\(mdPath): 書き込めない")
}

print("ケース \(verdicts.count) 件。辞書: \(dataRevision)")
for t in tiers {
    let d = byTier[t]!
    print("\(t): " + classes.map { "\($0.rawValue) \(d[$0.rawValue] ?? 0)" }.joined(separator: "、") + "（計 \(d["計"] ?? 0)）")
}
print("区切りを合わせられなかったケース \(unaligned.count) 件、伸縮の応答が契約と違ったケース \(anomalies.count) 件（Shift+←/→ \(totalPresses) 回）")
if !requiredNotPassed.isEmpty {
    print("required で合格しなかったケース: " + requiredNotPassed.map { "\($0.0.id)(\($0.1.rawValue))" }.joined(separator: " "))
}
print("出力: \(outDir)/\(name).json、\(name)-summary.json、\(name)-summary.md、\(name)-diagnostics.json")
exit(requiredNotPassed.isEmpty ? 0 : 1)
