import Carbon
import Foundation

// sohimctl: a small command-line front end to the Text Input Sources (TIS)
// API, used by the install and uninstall scripts of the Soh development
// input method. It reads and changes the current user's input source
// settings and nothing else. It prints input source identifiers and names
// only.

let usage = """
    usage: sohimctl [--dry-run] <command> [arguments]

    Read-only:
      list [--all]        Enabled input sources (--all: every installed one).
                          Columns: selected(*), enabled, selectable, type, id, name
      current             Identifier of the selected keyboard input source.
      status <id>         Sources whose id is <id> or starts with "<id>.".
                          Exit status 1 when there is none.

    Changing the user's input source settings:
      register <bundle>   Register an input method bundle (TISRegisterInputSource).
      enable <id>         Ask the system to enable an installed input source,
                          then report whether it is in the enabled list.
      select <id>         Make an enabled input source the current one.
      disable <id>        Ask the system to disable an input source, then
                          report whether it left the enabled list.

    --dry-run prints what a changing command would do and changes nothing.
    """

struct Failure: Error {
    let message: String
}

func stringProperty(_ source: TISInputSource, _ key: CFString) -> String? {
    guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
    return Unmanaged<CFString>.fromOpaque(raw).takeUnretainedValue() as String
}

func boolProperty(_ source: TISInputSource, _ key: CFString) -> Bool {
    guard let raw = TISGetInputSourceProperty(source, key) else { return false }
    return CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(raw).takeUnretainedValue())
}

func identifier(_ source: TISInputSource) -> String {
    stringProperty(source, kTISPropertyInputSourceID) ?? "?"
}

/// Keyboard input sources: layouts, input methods and their input modes.
func keyboardSources(includeAllInstalled: Bool) -> [TISInputSource] {
    let filter = [kTISPropertyInputSourceCategory as String: kTISCategoryKeyboardInputSource as String]
    guard
        let list = TISCreateInputSourceList(filter as CFDictionary, includeAllInstalled)?
            .takeRetainedValue() as? [TISInputSource]
    else { return [] }
    return list
}

func describe(_ source: TISInputSource) -> String {
    let type = (stringProperty(source, kTISPropertyInputSourceType) ?? "?")
        .replacingOccurrences(of: "TISType", with: "")
    return [
        boolProperty(source, kTISPropertyInputSourceIsSelected) ? "*" : "-",
        boolProperty(source, kTISPropertyInputSourceIsEnabled) ? "enabled" : "disabled",
        boolProperty(source, kTISPropertyInputSourceIsSelectCapable) ? "selectable" : "not-selectable",
        type,
        identifier(source),
        stringProperty(source, kTISPropertyLocalizedName) ?? "",
    ].joined(separator: "\t")
}

/// The installed source with exactly this identifier.
func find(_ id: String) throws -> TISInputSource {
    guard let source = keyboardSources(includeAllInstalled: true).first(where: { identifier($0) == id })
    else {
        throw Failure(message: "no installed input source with id \(id)")
    }
    return source
}

func check(_ status: OSStatus, _ action: String) throws {
    guard status == noErr else {
        throw Failure(message: "\(action) failed: OSStatus \(status)")
    }
    print("\(action): the call returned success")
}

/// A successful status from the enable and disable calls does not prove that
/// the user's list changed (seen on macOS 27.2 for enabling), so the list
/// itself is read back and reported.
func reportEnabledList(_ id: String) {
    let listed = keyboardSources(includeAllInstalled: false).contains { identifier($0) == id }
    print("\(id) is \(listed ? "in" : "not in") the list of enabled input sources")
}

func run(_ arguments: [String]) throws {
    var arguments = arguments
    var dryRun = false
    if arguments.first == "--dry-run" {
        dryRun = true
        arguments.removeFirst()
    }
    guard let command = arguments.first else { throw Failure(message: usage) }
    let operands = Array(arguments.dropFirst())

    func operand() throws -> String {
        guard operands.count == 1 else { throw Failure(message: usage) }
        return operands[0]
    }

    switch command {
    case "list":
        let all = operands == ["--all"]
        guard all || operands.isEmpty else { throw Failure(message: usage) }
        for source in keyboardSources(includeAllInstalled: all) { print(describe(source)) }

    case "current":
        guard operands.isEmpty else { throw Failure(message: usage) }
        guard let current = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue() else {
            throw Failure(message: "no current keyboard input source")
        }
        print(identifier(current))

    case "status":
        let id = try operand()
        let matches = keyboardSources(includeAllInstalled: true).filter {
            identifier($0) == id || identifier($0).hasPrefix(id + ".")
        }
        guard !matches.isEmpty else { throw Failure(message: "not registered: \(id)") }
        for source in matches { print(describe(source)) }

    case "register":
        let path = try operand()
        let url = URL(fileURLWithPath: path).standardizedFileURL
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else { throw Failure(message: "not a bundle directory: \(url.path)") }
        if dryRun {
            print("dry-run: would register \(url.path)")
            return
        }
        try check(TISRegisterInputSource(url as CFURL), "register \(url.path)")

    case "enable", "select", "disable":
        let id = try operand()
        let source = try find(id)
        if dryRun {
            print("dry-run: would \(command) \(id)")
            print(describe(source))
            return
        }
        switch command {
        case "enable":
            try check(TISEnableInputSource(source), "enable \(id)")
            reportEnabledList(id)
        case "select":
            try check(TISSelectInputSource(source), "select \(id)")
        default:
            try check(TISDisableInputSource(source), "disable \(id)")
            reportEnabledList(id)
        }

    case "help", "--help", "-h":
        print(usage)

    default:
        throw Failure(message: usage)
    }
}

do {
    try run(Array(CommandLine.arguments.dropFirst()))
} catch let failure as Failure {
    FileHandle.standardError.write(Data((failure.message + "\n").utf8))
    exit(EXIT_FAILURE)
}
