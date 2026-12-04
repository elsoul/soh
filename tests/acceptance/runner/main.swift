// Soh acceptance runner (ABI 6) — command line.
//
// Usage:
//   soh-acceptance [--cases DIR_OR_FILE]... [--filter TEXT] [--in-process] [--list]
//   soh-acceptance --run-one FILE CASE_ID
//
// By default each case runs in its own child process, so that a crash or a
// hang inside the core is reported for that case and the remaining cases still
// run. Exit status: 0 when every case passes, 1 when any case fails, crashes or
// times out, 2 for a usage or case-file error.

import Foundation

setvbuf(stdout, nil, _IOLBF, 0)

func printError(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

enum Outcome: String {
    case pass = "PASS"
    case fail = "FAIL"
    case crash = "CRASH"
    case timeout = "TIMEOUT"
    case error = "ERROR"
}

struct CaseResult {
    let tc: TestCase
    let outcome: Outcome
    let detail: String
    let lines: [String]
    let tally: [String: Int]
}

/// Runs one case in this process and returns the lines to print.
func runInProcess(_ tc: TestCase) -> (passed: Bool, lines: [String], tally: [String: Int]) {
    let h = Harness()
    h.run(tc)
    var lines: [String] = []
    for f in h.failures {
        lines.append("[\(f.step)] \(f.id) \(f.message)")
    }
    if h.failureCount > h.failures.count {
        lines.append("…ほか \(h.failureCount - h.failures.count) 件の検査失敗（表示を省略）")
    }
    for n in h.notes { lines.append("補足: \(n)") }
    return (h.failureCount == 0, lines, h.tally)
}

func runChild(executable: String, tc: TestCase) -> CaseResult {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: executable)
    p.arguments = ["--run-one", tc.file, tc.id]
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = pipe
    let exited = DispatchSemaphore(value: 0)
    p.terminationHandler = { _ in exited.signal() }
    do {
        try p.run()
    } catch {
        return CaseResult(tc: tc, outcome: .error, detail: "子プロセスを起動できない: \(error.localizedDescription)", lines: [], tally: [:])
    }
    var data = Data()
    let readDone = DispatchSemaphore(value: 0)
    DispatchQueue.global().async {
        data = pipe.fileHandleForReading.readDataToEndOfFile()
        readDone.signal()
    }
    var timedOut = false
    if exited.wait(timeout: .now() + tc.timeout) == .timedOut {
        timedOut = true
        kill(p.processIdentifier, SIGKILL)
        exited.wait()
    }
    readDone.wait()
    let text = String(decoding: data, as: UTF8.self)
    var lines: [String] = []
    var tally: [String: Int] = [:]
    for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
        if line.hasPrefix("@@TALLY ") {
            let parts = line.split(separator: " ")
            if parts.count == 3, let n = Int(parts[2]) { tally[String(parts[1])] = n }
        } else {
            lines.append(String(line))
        }
    }
    if timedOut {
        return CaseResult(tc: tc, outcome: .timeout, detail: "\(Int(tc.timeout)) 秒以内に終わらなかった", lines: lines, tally: tally)
    }
    if p.terminationReason == .uncaughtSignal {
        return CaseResult(tc: tc, outcome: .crash, detail: "シグナル \(p.terminationStatus) で異常終了", lines: lines, tally: tally)
    }
    switch p.terminationStatus {
    case 0:
        return CaseResult(tc: tc, outcome: .pass, detail: "", lines: lines, tally: tally)
    case 1:
        return CaseResult(tc: tc, outcome: .fail, detail: "", lines: lines, tally: tally)
    default:
        return CaseResult(tc: tc, outcome: .error, detail: "子プロセスの終了コード \(p.terminationStatus)", lines: lines, tally: tally)
    }
}

func loadAll(_ roots: [String]) -> [CaseFile] {
    var files: [CaseFile] = []
    var seenIDs: [String: String] = [:]
    do {
        for root in roots {
            for path in try listCaseFiles(in: root) {
                let f = try loadCaseFile(path: path)
                for c in f.cases {
                    if let other = seenIDs[c.id] {
                        throw CaseFileError(description: "ケース ID \(c.id) が重複している（\(other) と \(path)）")
                    }
                    seenIDs[c.id] = path
                }
                files.append(f)
            }
        }
    } catch {
        printError("ケースファイルの誤り: \(error)")
        exit(2)
    }
    if files.isEmpty {
        printError("ケースファイルが見つからない: \(roots.joined(separator: ", "))")
        exit(2)
    }
    return files
}

var roots: [String] = []
var filter: String? = nil
var inProcess = false
var listOnly = false
var runOne: (file: String, id: String)? = nil

var argv = Array(CommandLine.arguments.dropFirst())
while !argv.isEmpty {
    let a = argv.removeFirst()
    switch a {
    case "--cases":
        guard !argv.isEmpty else { printError("--cases には場所が必要"); exit(2) }
        roots.append(argv.removeFirst())
    case "--filter":
        guard !argv.isEmpty else { printError("--filter には文字列が必要"); exit(2) }
        filter = argv.removeFirst()
    case "--in-process":
        inProcess = true
    case "--list":
        listOnly = true
    case "--run-one":
        guard argv.count >= 2 else { printError("--run-one にはファイルとケース ID が必要"); exit(2) }
        runOne = (argv.removeFirst(), argv.removeFirst())
    default:
        printError("不明な引数: \(a)")
        exit(2)
    }
}

if let one = runOne {
    let file: CaseFile
    do {
        file = try loadCaseFile(path: one.file)
    } catch {
        printError("ケースファイルの誤り: \(error)")
        exit(2)
    }
    guard let tc = file.cases.first(where: { $0.id == one.id }) else {
        printError("ケース \(one.id) が \(one.file) にない")
        exit(2)
    }
    let result = runInProcess(tc)
    for l in result.lines { print(l) }
    for (id, n) in result.tally.sorted(by: { $0.key < $1.key }) { print("@@TALLY \(id) \(n)") }
    exit(result.passed ? 0 : 1)
}

if roots.isEmpty { roots = ["tests/acceptance/cases"] }
let files = loadAll(roots)
var cases = files.flatMap { $0.cases }
if let f = filter {
    cases = cases.filter { $0.id.contains(f) || $0.suite.contains(f) }
}

if listOnly {
    var byBasis: [String: Int] = [:]
    for f in files {
        let selected = f.cases.filter { c in cases.contains { $0.id == c.id } }
        if selected.isEmpty { continue }
        print("\(f.suite)（\(selected.count) 件）: \(f.title)")
        for c in selected {
            byBasis[c.basis, default: 0] += 1
            print("  \(c.id) [\(c.basis)] \(c.purpose) — 契約 \(c.contract.joined(separator: " / "))")
        }
    }
    print("合計 \(cases.count) 件。根拠の区分: " + byBasis.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: "、"))
    exit(0)
}

let headerVersion = UInt32(SOH_ABI_VERSION)
let linkedVersion = soh_abi_version()
print("Soh M2 受入ケースの実行（境界: include/soh_core.h、ヘッダーの SOH_ABI_VERSION = \(headerVersion)、リンクしたコアの soh_abi_version() = \(linkedVersion)）")
print("ケース \(cases.count) 件、\(inProcess ? "同一プロセスで実行" : "ケースごとに子プロセスで実行")")
print("")

let executable = Bundle.main.executablePath ?? CommandLine.arguments[0]
var results: [CaseResult] = []
for tc in cases {
    let result: CaseResult
    if inProcess {
        let r = runInProcess(tc)
        result = CaseResult(tc: tc, outcome: r.passed ? .pass : .fail, detail: "", lines: r.lines, tally: r.tally)
    } else {
        result = runChild(executable: executable, tc: tc)
    }
    results.append(result)
    if result.outcome == .pass {
        print("PASS    \(tc.id)")
    } else {
        let tag = result.outcome.rawValue.padding(toLength: 7, withPad: " ", startingAt: 0)
        print("\(tag) \(tc.id) — \(tc.purpose)")
        print("        契約: \(tc.contract.joined(separator: " / "))（根拠の区分: \(tc.basis)）")
        if !result.detail.isEmpty { print("        \(result.detail)") }
        for l in result.lines { print("        \(l)") }
    }
}

print("")
print("==== 集計 ====")
var suiteOrder: [String] = []
var suiteTotals: [String: (total: Int, passed: Int)] = [:]
for r in results {
    if suiteTotals[r.tc.suite] == nil { suiteOrder.append(r.tc.suite) }
    var t = suiteTotals[r.tc.suite] ?? (0, 0)
    t.total += 1
    if r.outcome == .pass { t.passed += 1 }
    suiteTotals[r.tc.suite] = t
}
for suite in suiteOrder {
    let t = suiteTotals[suite]!
    print("\(suite): \(t.passed)/\(t.total) 合格")
}
func countOf(_ o: Outcome) -> Int { return results.filter { $0.outcome == o }.count }
print("合計 \(results.count) 件: 合格 \(countOf(.pass))、失敗 \(countOf(.fail))、異常終了 \(countOf(.crash))、時間切れ \(countOf(.timeout))、実行器エラー \(countOf(.error))")

let notPassed = results.filter { $0.outcome != .pass }
if !notPassed.isEmpty {
    print("合格しなかったケース: " + notPassed.map { "\($0.tc.id)(\($0.outcome.rawValue))" }.joined(separator: " "))
    var idCases: [String: Int] = [:]
    for r in notPassed { for id in r.tally.keys { idCases[id, default: 0] += 1 } }
    if !idCases.isEmpty {
        print("破られた検査 ID（該当ケース数）: " + idCases.sorted { $0.key < $1.key }.map { "\($0.key)×\($0.value)" }.joined(separator: " "))
    }
}
exit(notPassed.isEmpty ? 0 : 1)
