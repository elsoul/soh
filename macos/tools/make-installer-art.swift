import AppKit
import CoreGraphics
import Foundation

// Build tool for macOS installer visual assets (144.0 DPI / 2x Retina) and
// Finder background bookmark generation.
//
// Subcommands:
//   make-installer-art render <soh-icon-1024.png> <version> <out-dir>
//     Writes:
//       <out-dir>/pkg-bg-light.png    (344x168 px @ 144 DPI = 172x84 pt)
//       <out-dir>/pkg-bg-dark.png     (344x168 px @ 144 DPI = 172x84 pt)
//       <out-dir>/dmg-background.png  (1320x840 px @ 144 DPI = 660x420 pt)
//       <out-dir>/readme-icon.png     (512x512 px @ 144 DPI = 256x256 pt)
//
//   make-installer-art bookmark <target-file> <out-bookmark.bin>
//     Writes macOS Foundation bookmarkData for Finder .DS_Store `pBBk`.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("make-installer-art: \(message)\n".utf8))
    exit(1)
}

func makeRetinaCanvas(pointWidth: Int, pointHeight: Int, draw: (CGContext, CGFloat, CGFloat) -> Void) -> Data {
    let scale = 2
    let pxW = pointWidth * scale
    let pxH = pointHeight * scale
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: pxW,
        pixelsHigh: pxH,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: pxW * 4,
        bitsPerPixel: 32
    ) else {
        fail("failed to allocate NSBitmapImageRep (\(pxW)x\(pxH))")
    }
    // Setting point size to half the pixel dimensions embeds exact 144.0 DPI metadata.
    rep.size = NSSize(width: pointWidth, height: pointHeight)

    NSGraphicsContext.saveGraphicsState()
    guard let nsCtx = NSGraphicsContext(bitmapImageRep: rep) else {
        fail("failed to create NSGraphicsContext")
    }
    NSGraphicsContext.current = nsCtx
    let cg = nsCtx.cgContext
    cg.saveGState()
    cg.interpolationQuality = .high
    draw(cg, CGFloat(pointWidth), CGFloat(pointHeight))
    cg.restoreGState()
    nsCtx.flushGraphics()
    NSGraphicsContext.restoreGraphicsState()

    guard let png = rep.representation(using: .png, properties: [:]) else {
        fail("failed to encode PNG")
    }
    return png
}

func rgba(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1.0) -> NSColor {
    NSColor(deviceRed: r / 255.0, green: g / 255.0, blue: b / 255.0, alpha: a)
}

func drawRoundedIcon(_ icon: CGImage, in rect: CGRect, radius: CGFloat, in cg: CGContext, darkShadow: Bool) {
    cg.saveGState()
    let shadowColor = darkShadow ? rgba(0, 0, 0, 0.48).cgColor : rgba(15, 18, 28, 0.18).cgColor
    cg.setShadow(offset: CGSize(width: 0, height: -2.5), blur: 7.0, color: shadowColor)
    let shadowPath = CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)
    cg.setFillColor(rgba(255, 255, 255, 1.0).cgColor)
    cg.addPath(shadowPath)
    cg.fillPath()
    cg.restoreGState()

    cg.saveGState()
    let clipPath = CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)
    cg.addPath(clipPath)
    cg.clip()
    cg.draw(icon, in: rect)
    cg.restoreGState()

    cg.saveGState()
    let borderPath = CGPath(roundedRect: rect.insetBy(dx: 0.5, dy: 0.5), cornerWidth: radius, cornerHeight: radius, transform: nil)
    cg.setStrokeColor((darkShadow ? rgba(255, 255, 255, 0.18) : rgba(0, 0, 0, 0.10)).cgColor)
    cg.setLineWidth(1.0)
    cg.addPath(borderPath)
    cg.strokePath()
    cg.restoreGState()
}

func drawText(_ text: String, at point: CGPoint, font: NSFont, color: NSColor, kern: CGFloat = 0.0) {
    let attrs: [NSAttributedString.Key: Any] = [
        .font: font,
        .foregroundColor: color,
        .kern: kern,
    ]
    (text as NSString).draw(at: point, withAttributes: attrs)
}

func textSize(_ text: String, font: NSFont, kern: CGFloat = 0.0) -> CGSize {
    let attrs: [NSAttributedString.Key: Any] = [
        .font: font,
        .kern: kern,
    ]
    return (text as NSString).size(withAttributes: attrs)
}

func renderPkgLockup(icon: CGImage, version: String, dark: Bool) -> Data {
    // 172x84 pt sits in the lower-left sidebar of macOS Installer.app (620x418 pt),
    // well below the 6 step bullets (Introduction..Summary) and clear of the right pane.
    makeRetinaCanvas(pointWidth: 172, pointHeight: 84) { cg, w, h in
        cg.clear(CGRect(x: 0, y: 0, width: w, height: h))

        let iconRect = CGRect(x: 20, y: 20, width: 44, height: 44)
        drawRoundedIcon(icon, in: iconRect, radius: 10.5, in: cg, darkShadow: dark)

        let titleColor = dark ? rgba(244, 245, 248) : rgba(24, 25, 30)
        let kanaColor = dark ? rgba(235, 92, 104) : rgba(196, 45, 58)
        let verColor = dark ? rgba(164, 169, 182) : rgba(90, 95, 108)
        let subColor = dark ? rgba(124, 130, 145) : rgba(126, 132, 146)

        let titleFont = NSFont.systemFont(ofSize: 14.5, weight: .bold)
        let kanaFont = NSFont.systemFont(ofSize: 10.5, weight: .semibold)
        let verFont = NSFont.monospacedDigitSystemFont(ofSize: 11.0, weight: .medium)
        let subFont = NSFont.systemFont(ofSize: 9.5, weight: .medium)

        drawText("Soh", at: CGPoint(x: 73, y: 46), font: titleFont, color: titleColor)
        let sohW = textSize("Soh", font: titleFont).width
        drawText("ソウ", at: CGPoint(x: 73 + sohW + 5, y: 48), font: kanaFont, color: kanaColor)
        drawText("v\(version)", at: CGPoint(x: 73, y: 31), font: verFont, color: verColor)
        drawText("100% On-Device", at: CGPoint(x: 73, y: 18), font: subFont, color: subColor)
    }
}

func renderDmgBackground(icon: CGImage, version: String) -> Data {
    // 660x420 pt content canvas (1320x840 px @ 144 DPI).
    // Coordinates in CoreGraphics have y=0 at bottom, y=420 at top.
    // Finder .DS_Store `Iloc` has y=0 at top, y=420 at bottom:
    //   Left card center:  x = 205, top-y = 196 (cg-y = 224)
    //   Right card center: x = 455, top-y = 196 (cg-y = 224)
    makeRetinaCanvas(pointWidth: 660, pointHeight: 420) { cg, w, h in
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        // Base deep obsidian gradient
        let bgColors = [
            rgba(17, 18, 24).cgColor,
            rgba(23, 25, 34).cgColor,
        ] as CFArray
        if let grad = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 1.0]) {
            cg.drawLinearGradient(
                grad,
                start: CGPoint(x: 0, y: h),
                end: CGPoint(x: 0, y: 0),
                options: []
            )
        }

        // Subtle warm Hinomaru ruby ambient glow behind Step 1 card
        let glowColors = [
            rgba(210, 52, 66, 0.16).cgColor,
            rgba(210, 52, 66, 0.0).cgColor,
        ] as CFArray
        if let glow = CGGradient(colorsSpace: colorSpace, colors: glowColors, locations: [0.0, 1.0]) {
            cg.drawRadialGradient(
                glow,
                startCenter: CGPoint(x: 205, y: 245),
                startRadius: 0,
                endCenter: CGPoint(x: 205, y: 245),
                endRadius: 220,
                options: [.drawsBeforeStartLocation]
            )
        }

        // Top header bar (top-y 0..80 -> cg-y 340..420)
        let iconRect = CGRect(x: 34, y: h - 61, width: 38, height: 38)
        drawRoundedIcon(icon, in: iconRect, radius: 9.0, in: cg, darkShadow: true)

        let titleFont = NSFont.systemFont(ofSize: 18.0, weight: .bold)
        let subtitleFont = NSFont.systemFont(ofSize: 11.5, weight: .regular)
        let pillFont = NSFont.systemFont(ofSize: 10.0, weight: .semibold)

        let titleStr = "Soh \(version)"
        drawText(titleStr, at: CGPoint(x: 84, y: h - 41), font: titleFont, color: rgba(245, 246, 250))

        // Ruby badge next to title
        let titleW = textSize(titleStr, font: titleFont).width
        let badgeText = "100% ON-DEVICE"
        let badgeSize = textSize(badgeText, font: pillFont, kern: 0.5)
        let badgeRect = CGRect(x: 84 + titleW + 10, y: h - 39, width: badgeSize.width + 14, height: 18)
        let badgePath = CGPath(roundedRect: badgeRect, cornerWidth: 5, cornerHeight: 5, transform: nil)
        cg.setFillColor(rgba(214, 56, 70, 0.20).cgColor)
        cg.addPath(badgePath)
        cg.fillPath()
        cg.setStrokeColor(rgba(232, 82, 95, 0.45).cgColor)
        cg.setLineWidth(1.0)
        cg.addPath(badgePath)
        cg.strokePath()
        drawText(badgeText, at: CGPoint(x: badgeRect.minX + 7, y: badgeRect.minY + 3.0), font: pillFont, color: rgba(246, 130, 140), kern: 0.5)

        drawText(
            "意図を読む、日本語入力。  ·  Local-First Japanese IME for macOS (Apple Silicon)",
            at: CGPoint(x: 84, y: h - 60),
            font: subtitleFont,
            color: rgba(162, 168, 184)
        )

        // Header divider at top-y = 80 (cg-y = 340)
        cg.setStrokeColor(rgba(255, 255, 255, 0.08).cgColor)
        cg.setLineWidth(1.0)
        cg.move(to: CGPoint(x: 34, y: h - 80))
        cg.addLine(to: CGPoint(x: w - 34, y: h - 80))
        cg.strokePath()

        // Helper for stage drop-zone cards (top-y 98..318 -> cg-y 102..322, height 220)
        func drawStageCard(centerX: CGFloat, stepLabel: String, caption: String, primary: Bool) {
            let cardW: CGFloat = 208
            let cardH: CGFloat = 220
            let cardRect = CGRect(x: centerX - cardW / 2, y: h - 318, width: cardW, height: cardH)
            let path = CGPath(roundedRect: cardRect, cornerWidth: 16, cornerHeight: 16, transform: nil)

            cg.setFillColor((primary ? rgba(255, 255, 255, 0.055) : rgba(255, 255, 255, 0.032)).cgColor)
            cg.addPath(path)
            cg.fillPath()

            cg.setStrokeColor((primary ? rgba(226, 76, 90, 0.42) : rgba(255, 255, 255, 0.11)).cgColor)
            cg.setLineWidth(primary ? 1.25 : 1.0)
            cg.addPath(path)
            cg.strokePath()

            let stepFont = NSFont.systemFont(ofSize: 10.0, weight: .bold)
            let stepColor = primary ? rgba(244, 122, 132) : rgba(154, 161, 178)
            let stepSz = textSize(stepLabel, font: stepFont, kern: 0.7)
            drawText(
                stepLabel,
                at: CGPoint(x: centerX - stepSz.width / 2, y: cardRect.maxY - 24),
                font: stepFont,
                color: stepColor,
                kern: 0.7
            )

            let capFont = NSFont.systemFont(ofSize: 10.5, weight: .medium)
            let capColor = primary ? rgba(214, 218, 228) : rgba(152, 158, 174)
            let capSz = textSize(caption, font: capFont)
            drawText(
                caption,
                at: CGPoint(x: centerX - capSz.width / 2, y: cardRect.minY + 12),
                font: capFont,
                color: capColor
            )
        }

        drawStageCard(
            centerX: 205,
            stepLabel: "STEP 1  ·  INSTALLER",
            caption: "ダブルクリックしてインストール",
            primary: true
        )
        drawStageCard(
            centerX: 455,
            stepLabel: "STEP 2  ·  QUICK GUIDE",
            caption: "入力ソースの有効化ガイド",
            primary: false
        )

        // Subtle arrow chevron between Step 1 and Step 2 (center x=330, top-y=198 -> cg-y=222)
        cg.saveGState()
        cg.setStrokeColor(rgba(255, 255, 255, 0.26).cgColor)
        cg.setLineWidth(2.0)
        cg.setLineCap(.round)
        cg.setLineJoin(.round)
        let cy: CGFloat = h - 198
        cg.move(to: CGPoint(x: 321, y: cy))
        cg.addLine(to: CGPoint(x: 339, y: cy))
        cg.move(to: CGPoint(x: 333, y: cy + 6))
        cg.addLine(to: CGPoint(x: 339, y: cy))
        cg.addLine(to: CGPoint(x: 333, y: cy - 6))
        cg.strokePath()
        cg.restoreGState()

        // Bottom setup instruction strip (top-y 336..400 -> cg-y 20..84)
        let footRect = CGRect(x: 34, y: 18, width: w - 68, height: 62)
        let footPath = CGPath(roundedRect: footRect, cornerWidth: 12, cornerHeight: 12, transform: nil)
        cg.setFillColor(rgba(255, 255, 255, 0.042).cgColor)
        cg.addPath(footPath)
        cg.fillPath()
        cg.setStrokeColor(rgba(255, 255, 255, 0.09).cgColor)
        cg.setLineWidth(1.0)
        cg.addPath(footPath)
        cg.strokePath()

        let footJaFont = NSFont.systemFont(ofSize: 10.5, weight: .medium)
        let footEnFont = NSFont.systemFont(ofSize: 10.0, weight: .regular)
        drawText(
            "導入後：システム設定 → キーボード → 入力ソース「編集…」→「＋」→ 日本語 から「Soh」と「Soh 英数」を追加",
            at: CGPoint(x: 48, y: 52),
            font: footJaFont,
            color: rgba(232, 235, 243)
        )
        drawText(
            "After install: System Settings → Keyboard → Input Sources → Edit… → + → Japanese → Add \"Soh\" and \"Soh 英数\"",
            at: CGPoint(x: 48, y: 31),
            font: footEnFont,
            color: rgba(152, 158, 175)
        )
    }
}

func renderReadmeIcon(icon: CGImage) -> Data {
    // 256x256 pt @ 144 DPI (512x512 px) bespoke dark-slate guide card icon for README.txt
    makeRetinaCanvas(pointWidth: 256, pointHeight: 256) { cg, w, h in
        cg.clear(CGRect(x: 0, y: 0, width: w, height: h))

        let docRect = CGRect(x: 36, y: 22, width: 184, height: 212)
        cg.saveGState()
        cg.setShadow(offset: CGSize(width: 0, height: -6), blur: 16, color: rgba(0, 0, 0, 0.42).cgColor)
        let shadowPath = CGPath(roundedRect: docRect, cornerWidth: 28, cornerHeight: 28, transform: nil)
        cg.setFillColor(rgba(28, 31, 42).cgColor)
        cg.addPath(shadowPath)
        cg.fillPath()
        cg.restoreGState()

        cg.saveGState()
        let clipPath = CGPath(roundedRect: docRect, cornerWidth: 28, cornerHeight: 28, transform: nil)
        cg.addPath(clipPath)
        cg.clip()
        let colors = [rgba(38, 42, 56).cgColor, rgba(24, 27, 37).cgColor] as CFArray
        if let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0.0, 1.0]) {
            cg.drawLinearGradient(grad, start: CGPoint(x: 0, y: docRect.maxY), end: CGPoint(x: 0, y: docRect.minY), options: [])
        }
        // Top ruby accent stripe
        cg.setFillColor(rgba(216, 56, 70).cgColor)
        cg.fill(CGRect(x: docRect.minX, y: docRect.maxY - 10, width: docRect.width, height: 10))
        cg.restoreGState()

        let borderPath = CGPath(roundedRect: docRect.insetBy(dx: 1.0, dy: 1.0), cornerWidth: 28, cornerHeight: 28, transform: nil)
        cg.setStrokeColor(rgba(255, 255, 255, 0.18).cgColor)
        cg.setLineWidth(2.0)
        cg.addPath(borderPath)
        cg.strokePath()

        let miniIconRect = CGRect(x: 60, y: 158, width: 44, height: 44)
        drawRoundedIcon(icon, in: miniIconRect, radius: 10, in: cg, darkShadow: true)

        let badgeFont = NSFont.systemFont(ofSize: 17, weight: .bold)
        drawText("GUIDE", at: CGPoint(x: 114, y: 170), font: badgeFont, color: rgba(240, 242, 248), kern: 1.2)

        // Stylized text lines
        let lineYs: [(CGFloat, CGFloat, Bool)] = [
            (126, 136, true),
            (102, 118, false),
            (78, 130, false),
            (54, 92, false),
        ]
        for (ly, lw, accent) in lineYs {
            let r = CGRect(x: 60, y: ly, width: lw, height: 9)
            let p = CGPath(roundedRect: r, cornerWidth: 4.5, cornerHeight: 4.5, transform: nil)
            cg.setFillColor((accent ? rgba(232, 88, 100, 0.85) : rgba(255, 255, 255, 0.24)).cgColor)
            cg.addPath(p)
            cg.fillPath()
        }
    }
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    fail("usage: make-installer-art <render|bookmark> ...")
}

switch args[1] {
case "render":
    guard args.count == 5 else {
        fail("usage: make-installer-art render <soh-icon-1024.png> <version> <out-dir>")
    }
    let iconPath = args[2]
    let version = args[3]
    let outDir = URL(fileURLWithPath: args[4], isDirectory: true)

    guard let nsImage = NSImage(contentsOfFile: iconPath),
          let cgIcon = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        fail("failed to load icon PNG from \(iconPath)")
    }

    try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
    try renderPkgLockup(icon: cgIcon, version: version, dark: false)
        .write(to: outDir.appendingPathComponent("pkg-bg-light.png"), options: .atomic)
    try renderPkgLockup(icon: cgIcon, version: version, dark: true)
        .write(to: outDir.appendingPathComponent("pkg-bg-dark.png"), options: .atomic)
    try renderDmgBackground(icon: cgIcon, version: version)
        .write(to: outDir.appendingPathComponent("dmg-background.png"), options: .atomic)
    try renderReadmeIcon(icon: cgIcon)
        .write(to: outDir.appendingPathComponent("readme-icon.png"), options: .atomic)

case "bookmark":
    guard args.count == 4 else {
        fail("usage: make-installer-art bookmark <target-file> <out-bookmark.bin>")
    }
    let targetURL = URL(fileURLWithPath: args[2])
    let outURL = URL(fileURLWithPath: args[3])
    guard FileManager.default.fileExists(atPath: targetURL.path) else {
        fail("bookmark target does not exist: \(targetURL.path)")
    }
    let bm = try targetURL.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil)
    try bm.write(to: outURL, options: .atomic)

default:
    fail("unknown subcommand: \(args[1])")
}
