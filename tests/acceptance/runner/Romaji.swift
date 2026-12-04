// Soh acceptance runner (ABI 4) — what a run of typed keys must show.
//
// Written from contract 4.3 (docs/architecture/core-boundary.md) only, for the
// fuzz profile that types whole syllables at the end of the composition and
// compares the preedit after each one. It covers the spellings the contract
// guarantees and nothing else: for a spelling outside that range it returns
// nil and the caller skips the comparison. It is not used to predict the
// result of editing in the middle of the composition.

import Foundation

struct TypedText {
    /// The preedit right after the last key.
    var display: String
    /// The text after the unfinished spelling at the end is fixed (Space, Enter).
    var fixed: String
}

private let romajiCore: [String: String] = {
    var t: [String: String] = [:]
    let vowels = Array("aiueo")
    let rows: [(String, String)] = [
        ("", "あいうえお"), ("k", "かきくけこ"), ("g", "がぎぐげご"), ("s", "さしすせそ"),
        ("z", "ざじずぜぞ"), ("t", "たちつてと"), ("d", "だぢづでど"), ("n", "なにぬねの"),
        ("h", "はひふへほ"), ("b", "ばびぶべぼ"), ("p", "ぱぴぷぺぽ"), ("m", "まみむめも"),
        ("r", "らりるれろ"),
    ]
    for (c, kana) in rows {
        for (v, k) in zip(vowels, kana) { t[c + String(v)] = String(k) }
    }
    for (k, v) in ["ya": "や", "yu": "ゆ", "yo": "よ", "wa": "わ", "wo": "を",
                   "shi": "し", "chi": "ち", "tsu": "つ", "fu": "ふ", "ji": "じ"] { t[k] = v }
    let youon: [(String, String)] = [
        ("ky", "き"), ("gy", "ぎ"), ("sy", "し"), ("sh", "し"), ("zy", "じ"), ("jy", "じ"), ("j", "じ"),
        ("ty", "ち"), ("ch", "ち"), ("dy", "ぢ"), ("ny", "に"), ("hy", "ひ"), ("by", "び"), ("py", "ぴ"),
        ("my", "み"), ("ry", "り"),
    ]
    for (head, base) in youon {
        for (v, small) in zip(Array("auo"), Array("ゃゅょ")) { t[head + String(v)] = base + String(small) }
    }
    for prefix in ["x", "l"] {
        for (v, small) in zip(vowels, Array("ぁぃぅぇぉ")) { t[prefix + String(v)] = String(small) }
        for (tail, small) in [("ya", "ゃ"), ("yu", "ゅ"), ("yo", "ょ"), ("tu", "っ")] { t[prefix + tail] = small }
    }
    // Loanword spellings (4.3).
    for (k, v) in ["fa": "ふぁ", "fi": "ふぃ", "fe": "ふぇ", "fo": "ふぉ", "she": "しぇ", "che": "ちぇ",
                   "je": "じぇ", "thi": "てぃ", "dhi": "でぃ", "wi": "うぃ", "we": "うぇ",
                   "va": "ゔぁ", "vi": "ゔぃ", "vu": "ゔ", "ve": "ゔぇ", "vo": "ゔぉ"] { t[k] = v }
    return t
}()

private struct Piece {
    var shown: String
    var isDigit = false
    /// The ASCII symbol that produced `shown`, when it is one of . , : / - typed
    /// right after a digit. A digit typed next turns it back into that symbol.
    var separator: Character? = nil
}

/// The preedit after typing `keys` from an empty composition, with the caret
/// never moved and nothing deleted.
func modelTyped(_ keys: String) -> TypedText? {
    let k = Array(keys.unicodeScalars)
    var pieces: [Piece] = []
    var i = 0
    let vowels: Set<Unicode.Scalar> = ["a", "i", "u", "e", "o"]
    func isLower(_ u: Unicode.Scalar) -> Bool { return u.value >= 0x61 && u.value <= 0x7A }
    func isUpper(_ u: Unicode.Scalar) -> Bool { return u.value >= 0x41 && u.value <= 0x5A }

    while i < k.count {
        let c = k[i]
        guard c.value >= 0x21 && c.value <= 0x7E else { return nil }
        let next: Unicode.Scalar? = i + 1 < k.count ? k[i + 1] : nil
        if isUpper(c) {
            // From an uppercase letter on, everything stays as typed.
            pieces.append(Piece(shown: String(String.UnicodeScalarView(k[i...]))))
            i = k.count
            break
        }
        if isASCIIDigit(c.value) {
            if let last = pieces.last, let sep = last.separator {
                pieces[pieces.count - 1] = Piece(shown: String(sep))
            }
            pieces.append(Piece(shown: String(c), isDigit: true))
            i += 1
            continue
        }
        if let wide = symbolTable[c.value] {
            var p = Piece(shown: String(wide))
            if let last = pieces.last, last.isDigit, ".,:/-".unicodeScalars.contains(c) {
                p.separator = Character(c)
            }
            pieces.append(p)
            i += 1
            continue
        }
        if !isLower(c) {
            if c == "'" { return nil }  // only n' is defined as a spelling
            pieces.append(Piece(shown: String(c)))
            i += 1
            continue
        }
        if c == "n" {
            guard let n = next else {
                // A lone n at the end is still unfinished.
                let head = pieces.map { $0.shown }.joined()
                return TypedText(display: head + "n", fixed: head + "ん")
            }
            if n == "n" || n == "'" {
                pieces.append(Piece(shown: "ん"))
                i += 2
                continue
            }
            if !vowels.contains(n) && n != "y" {
                pieces.append(Piece(shown: "ん"))
                i += 1
                continue
            }
        } else if !vowels.contains(c), let n = next {
            if n == c {
                pieces.append(Piece(shown: "っ"))
                i += 1
                continue
            }
            if c == "t", n == "c", i + 2 < k.count, k[i + 2] == "h" {
                pieces.append(Piece(shown: "っ"))
                i += 1
                continue
            }
        }
        var matched = false
        for length in [3, 2, 1] where i + length <= k.count {
            let chunk = String(String.UnicodeScalarView(k[i..<(i + length)]))
            if let kana = romajiCore[chunk] {
                pieces.append(Piece(shown: kana))
                i += length
                matched = true
                break
            }
        }
        if !matched { return nil }
    }
    let text = pieces.map { $0.shown }.joined()
    return TypedText(display: text, fixed: text)
}
