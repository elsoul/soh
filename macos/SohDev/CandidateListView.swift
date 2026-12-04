import Cocoa

/// Draws one page of candidates in the manner of the system's candidate
/// window: one column, a small number in front of each candidate, hairlines
/// between the rows, and a translucent rounded band behind the selected row
/// whose text keeps its color. For the empty model it draws nothing at all,
/// which is how the panel wipes the image of the last list when it hides.
///
/// Every color is a dynamic system color resolved while drawing, so the list
/// follows whatever appearance its surface is in, light or dark. Text is
/// drawn with the label colors and without vibrancy: vibrancy would also wash
/// out candidates that are in color, such as emoji.
///
/// In its own file so that the host harness can render it off screen.
final class CandidateListView: NSView {
    /// What is behind the rows.
    enum Surface {
        /// Nothing: the view fills and outlines a rounded rectangle itself.
        case opaque
        /// A glass effect view that has this view as its content. The view
        /// then draws only numbers, text, hairlines and the selection band.
        case glass
    }

    var model = CandidateListModel.empty {
        didSet { needsDisplay = true }
    }

    var surface = Surface.opaque {
        didSet { needsDisplay = true }
    }

    // MARK: Metrics (points)

    private let textFont = NSFont.systemFont(ofSize: 15, weight: .medium)
    private let numberFont = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
    private let footerFont = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
    /// Margin between the edge of the surface and the selection band.
    private let inset: CGFloat = 5
    private let rowHeight: CGFloat = 28
    private let numberLeading: CGFloat = 9
    private let numberWidth: CGFloat = 10
    private let numberToText: CGFloat = 8
    private let textTrailing: CGFloat = 12
    private let footerHeight: CGFloat = 16
    private let scrollerWidth: CGFloat = 3
    /// Extra room at the right edge when the position indicator is shown.
    private let scrollerReserve: CGFloat = 7
    private let minimumWidth: CGFloat = 128
    private let maximumTextWidth: CGFloat = 480

    override var isFlipped: Bool { true }

    private var textLeading: CGFloat { inset + numberLeading + numberWidth + numberToText }

    /// True when the list has more candidates than the page shows.
    private var showsScroller: Bool { model.total > model.rows.count }

    private var trailingEdge: CGFloat {
        bounds.width - inset - (showsScroller ? scrollerReserve : 0)
    }

    /// Position of the selection in the whole list, e.g. "2/5".
    private var footerText: String {
        "\(model.selectedIndex + 1)/\(model.total)"
    }

    // MARK: Layout
    //
    // Not private: the host harness looks at the same rectangles to check
    // what was drawn where.

    /// The whole row at a position on the page, edge to edge.
    func rowRect(_ row: Int) -> NSRect {
        NSRect(x: 0, y: inset + CGFloat(row) * rowHeight, width: bounds.width, height: rowHeight)
    }

    func numberRect(_ row: Int) -> NSRect {
        let rect = rowRect(row)
        return NSRect(
            x: inset + numberLeading, y: rect.minY, width: numberWidth, height: rect.height)
    }

    /// The band behind the selected row: nearly the full width, with the
    /// surface's margin left and right, and rounded to sit inside the
    /// surface's corners.
    func selectionRect(_ row: Int) -> NSRect {
        let rect = rowRect(row)
        return NSRect(
            x: inset, y: rect.minY + 1, width: trailingEdge - inset, height: rect.height - 2)
    }

    /// Where a candidate's text goes: from after the number to a margin
    /// inside the band's right end.
    func textRect(_ row: Int) -> NSRect {
        let rect = rowRect(row)
        return NSRect(
            x: textLeading, y: rect.minY,
            width: max(trailingEdge - textTrailing - textLeading, 0), height: rect.height)
    }

    /// The hairline under a row. It spans the text, not the whole width.
    func separatorRect(below row: Int) -> NSRect {
        let scale = window?.backingScaleFactor ?? 2
        let thickness = 1 / max(scale, 1)
        let text = textRect(row)
        return NSRect(
            x: text.minX, y: rowRect(row).maxY - thickness / 2, width: text.width,
            height: thickness)
    }

    /// The track of the position indicator at the right edge.
    func scrollerTrackRect() -> NSRect {
        let top = rowRect(0).minY + 4
        let bottom = rowRect(max(model.rows.count - 1, 0)).maxY - 4
        return NSRect(
            x: bounds.width - inset - scrollerWidth, y: top, width: scrollerWidth,
            height: max(bottom - top, 0))
    }

    func preferredSize() -> NSSize {
        let textWidth = model.rows
            .map { ceil(attributed($0, font: textFont, color: .labelColor).size().width) }
            .max() ?? 0
        let footerWidth = ceil(
            NSAttributedString(string: footerText, attributes: [.font: footerFont]).size().width)
        let rowsWidth =
            textLeading + min(textWidth, maximumTextWidth) + textTrailing + inset
            + (showsScroller ? scrollerReserve : 0)
        let width = max(minimumWidth, rowsWidth, footerWidth + 2 * (inset + textTrailing))
        let height = CGFloat(model.rows.count) * rowHeight + footerHeight + 2 * inset
        return NSSize(width: ceil(width), height: height)
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        guard !model.rows.isEmpty else { return }
        let surfaceRadius = CandidateBackdrop.cornerRadius

        if surface == .opaque {
            let background = NSBezierPath(
                roundedRect: bounds.insetBy(dx: 0.5, dy: 0.5), xRadius: surfaceRadius,
                yRadius: surfaceRadius)
            NSColor.windowBackgroundColor.setFill()
            background.fill()
            NSColor.separatorColor.setStroke()
            background.stroke()
        }

        let selectedRow = model.selectedIndex - model.firstIndex
        for (row, text) in model.rows.enumerated() {
            if row == selectedRow {
                let band = selectionRect(row)
                let radius = min(surfaceRadius - inset, band.height / 2)
                selectionColor.setFill()
                NSBezierPath(roundedRect: band, xRadius: radius, yRadius: radius).fill()
            }
            // Hairline between this row and the next one.
            if row < model.rows.count - 1 {
                NSColor.separatorColor.setFill()
                separatorRect(below: row).fill(using: .sourceOver)
            }

            drawCentered(
                attributed("\(row + 1)", font: numberFont, color: .secondaryLabelColor),
                in: numberRect(row), alignRight: true)
            // The same color in every row: the band marks the selection,
            // the text does not change.
            drawCentered(
                attributed(text, font: textFont, color: .labelColor), in: textRect(row),
                alignRight: false)
        }

        if showsScroller { drawScroller() }

        let footer = NSAttributedString(
            string: footerText,
            attributes: [.font: footerFont, .foregroundColor: NSColor.secondaryLabelColor])
        let footerSize = footer.size()
        footer.draw(
            at: NSPoint(
                x: bounds.width - inset - textTrailing - footerSize.width,
                y: bounds.height - inset - footerHeight + (footerHeight - footerSize.height) / 2))
    }

    /// A translucent band on glass, so the glass still shows through it; the
    /// system's unemphasized selection color on the opaque surface.
    private var selectionColor: NSColor {
        switch surface {
        case .glass: return NSColor.labelColor.withAlphaComponent(0.16)
        case .opaque: return .unemphasizedSelectedContentBackgroundColor
        }
    }

    /// Where the visible page lies in the whole list.
    private func drawScroller() {
        let track = scrollerTrackRect()
        guard track.height > 0, model.total > 0 else { return }
        let visible = CGFloat(model.rows.count) / CGFloat(model.total)
        let knobHeight = max(track.height * visible, 12)
        let hidden = CGFloat(model.total - model.rows.count)
        let progress = hidden > 0 ? CGFloat(model.firstIndex) / hidden : 0
        let knob = NSRect(
            x: track.minX, y: track.minY + (track.height - knobHeight) * min(max(progress, 0), 1),
            width: track.width, height: min(knobHeight, track.height))
        NSColor.tertiaryLabelColor.setFill()
        NSBezierPath(roundedRect: knob, xRadius: track.width / 2, yRadius: track.width / 2).fill()
    }

    /// Draws one line of text vertically centered in `rect`, cut with an
    /// ellipsis if it is too long.
    private func drawCentered(_ text: NSAttributedString, in rect: NSRect, alignRight: Bool) {
        let size = text.size()
        let width = alignRight ? min(ceil(size.width), rect.width) : rect.width
        text.draw(
            with: NSRect(
                x: alignRight ? rect.maxX - width : rect.minX,
                y: rect.minY + (rect.height - size.height) / 2, width: width,
                height: size.height),
            options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine])
    }

    private func attributed(_ text: String, font: NSFont, color: NSColor) -> NSAttributedString {
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineBreakMode = .byTruncatingTail
        return NSAttributedString(
            string: text,
            attributes: [.font: font, .foregroundColor: color, .paragraphStyle: paragraph])
    }
}
