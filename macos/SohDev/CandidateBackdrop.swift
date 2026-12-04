import Cocoa

/// Gives the candidate list its surface.
///
/// On macOS 26 and later the list sits on Liquid Glass: an
/// `NSGlassEffectView` draws the shape, the edge and the material, and the
/// list, as its content view, draws only its rows. Earlier systems have no
/// glass; there the list draws an opaque rounded background itself and the
/// same rows on top of it.
///
/// The glass view also decides which appearance its content is drawn in, so
/// the list uses only dynamic system colors and resolves them while drawing.
@MainActor
enum CandidateBackdrop {
    /// Corner radius of the surface, glass or opaque. The selection band
    /// inside it is inset by the list's margin and rounded to match.
    static let cornerRadius: CGFloat = 16

    /// Returns the view to install as the panel's content view.
    ///
    /// `allowGlass: false` forces the opaque surface. Older systems take that
    /// path by themselves; the argument exists so the same path can be
    /// rendered and checked on a system that has glass.
    static func install(_ listView: CandidateListView, allowGlass: Bool = true) -> NSView {
        #if compiler(>=6.2)
        // `NSGlassEffectView` was introduced in the macOS 26 SDK (Xcode 26 / Swift 6.2).
        // Guarding with `#if compiler(>=6.2)` keeps source builds on Xcode 16 (macOS 15 SDK)
        // working via the opaque fallback while Xcode 26+ builds retain Liquid Glass on macOS 26+.
        if allowGlass, #available(macOS 26.0, *) {
            let glass = NSGlassEffectView()
            // Regular, untinted glass: the variant meant to keep content
            // on top of it legible over any background.
            glass.style = .regular
            glass.cornerRadius = cornerRadius
            listView.surface = .glass
            // The glass view sizes its content view to its own bounds.
            glass.contentView = listView
            return glass
        }
        #endif
        listView.surface = .opaque
        return listView
    }
}
