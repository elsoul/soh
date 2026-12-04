import AppKit
import Foundation

// Build tool: applies a PNG or ICNS image as the Finder custom icon of a file,
// directory, or mounted DMG volume using AppKit's NSWorkspace API.
// Modifies only Finder metadata/resource fork (never alters the target file's
// data fork bytes).

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("set-file-icon: \(message)\n".utf8))
    exit(1)
}

guard CommandLine.arguments.count == 3 else {
    FileHandle.standardError.write(Data("usage: set-file-icon <icon.png|icns> <target-path>\n".utf8))
    exit(2)
}

let iconPath = CommandLine.arguments[1]
let targetPath = CommandLine.arguments[2]

guard FileManager.default.fileExists(atPath: iconPath) else {
    fail("icon file not found: \(iconPath)")
}
guard FileManager.default.fileExists(atPath: targetPath) else {
    fail("target path not found: \(targetPath)")
}
guard let image = NSImage(contentsOfFile: iconPath) else {
    fail("failed to load image from \(iconPath)")
}

if !NSWorkspace.shared.setIcon(image, forFile: targetPath, options: []) {
    fail("NSWorkspace.setIcon failed for \(targetPath)")
}
