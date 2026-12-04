import AppKit

// Build tool: draws an input menu icon of the development input method as a
// 16 x 16 pt vector PDF. Run by macos/scripts/build.sh, once per input mode,
// so that no binary image has to be kept in the repository.
//
// The icon follows the look of the system's Japanese input icons: a filled
// rounded square with one character cut out of it, the hiragana "あ" for the
// hiragana mode and "A" for the alphanumeric mode. It is a template image
// (TISIconIsTemplate in Info.plist), so only its shape matters; the system
// tints it for a light or a dark menu bar, and the cut-out lets the bar show
// through. It is the fallback for systems that do not draw the TISIconLabels
// text, which carries the same character.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("make-icon: \(message)\n".utf8))
    exit(1)
}

guard (2...3).contains(CommandLine.arguments.count) else {
    FileHandle.standardError.write(Data("usage: make-icon <output.pdf> [character]\n".utf8))
    exit(2)
}
let output = URL(fileURLWithPath: CommandLine.arguments[1])
let character = CommandLine.arguments.count == 3 ? CommandLine.arguments[2] : "あ"
guard character.utf16.count == 1 else { fail("the character must be one UTF-16 code unit") }

/// Outline of the character in the first available font that has the glyph.
func glyphOutline(pointSize: CGFloat) -> CGPath? {
    var characters = Array(character.utf16)
    for name in ["HiraginoSans-W4", "HiraginoSans-W3", "HiraKakuProN-W3"] {
        let font = CTFontCreateWithName(name as CFString, pointSize, nil)
        var glyphs = [CGGlyph](repeating: 0, count: characters.count)
        // CTFontCreateWithName substitutes another font for an unknown name,
        // so the glyph lookup decides whether this one is usable.
        if CTFontGetGlyphsForCharacters(font, &characters, &glyphs, characters.count),
            let outline = CTFontCreatePathForGlyph(font, glyphs[0], nil)
        {
            return outline
        }
    }
    return nil
}

var box = CGRect(x: 0, y: 0, width: 16, height: 16)
guard let outline = glyphOutline(pointSize: 11.5) else { fail("no font with the glyph") }
guard let context = CGContext(output as CFURL, mediaBox: &box, nil) else {
    fail("cannot create \(output.path)")
}

// One path, filled with the even-odd rule: the square is painted, the glyph
// inside it is not, and the glyph's own counters are painted again.
let shape = CGMutablePath()
shape.addRoundedRect(in: box, cornerWidth: 2.5, cornerHeight: 2.5)
let bounds = outline.boundingBoxOfPath
shape.addPath(
    outline,
    transform: CGAffineTransform(
        translationX: box.midX - bounds.midX, y: box.midY - bounds.midY))

context.beginPDFPage(nil)
context.setFillColor(CGColor(gray: 0, alpha: 1))
context.addPath(shape)
context.fillPath(using: .evenOdd)
context.endPDFPage()
context.closePDF()
