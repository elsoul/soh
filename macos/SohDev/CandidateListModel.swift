/// The slice of the core's candidate list that is on screen.
///
/// It is rebuilt from every core response. The panel keeps the latest one
/// only to repaint, and replaces it with `empty` as soon as the list is
/// hidden. It never moves the selection, so the core stays the single owner
/// of the selected position (contract section 2).
struct CandidateListModel: Sendable {
    /// How many candidates one page shows.
    static let pageSize: UInt32 = 9

    /// Nothing to show. What the panel holds while no list is on screen.
    static let empty = CandidateListModel(rows: [], firstIndex: 0, selectedIndex: 0, total: 0)

    /// Surface text of the visible candidates, in the core's order.
    var rows: [String]
    /// Display index, in the core's list, of `rows[0]`.
    var firstIndex: Int
    /// The selected display index, as returned by `page`.
    var selectedIndex: Int
    /// The core's `candidate_count`.
    var total: Int

    /// The selection to highlight and the display indices of the page that
    /// contains it, for the core's `selected_index` and `candidate_count`.
    ///
    /// The page is derived from the core's selection each time; no scroll
    /// position is stored on the host. A `selectedIndex` outside the list
    /// breaks the contract. It is brought back to the last candidate here,
    /// once, so that the page and the highlighted row always come from the
    /// same value.
    static func page(
        selectedIndex: UInt32, count: UInt32
    ) -> (selectedIndex: UInt32, indices: Range<UInt32>) {
        guard count > 0 else { return (0, 0..<0) }
        let selected = min(selectedIndex, count - 1)
        let first = (selected / pageSize) * pageSize
        return (selected, first..<min(first + pageSize, count))
    }

    /// The display index of the candidate that carries `number` (1 to 9) on
    /// the page shown for the core's selection, or `nil` when that page has
    /// no such row. Derived from the core's numbers each time, like the page
    /// itself, so the number a user reads and the candidate it picks cannot
    /// drift apart.
    static func displayIndex(
        forNumber number: UInt32, selectedIndex: UInt32, count: UInt32
    ) -> UInt32? {
        guard number >= 1, number <= pageSize else { return nil }
        let indices = page(selectedIndex: selectedIndex, count: count).indices
        let index = indices.lowerBound + (number - 1)
        return indices.contains(index) ? index : nil
    }
}
