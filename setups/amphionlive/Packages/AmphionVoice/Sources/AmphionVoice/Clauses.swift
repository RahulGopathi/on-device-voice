import Foundation

// Port of talker.py _q3_clean_clause / _q3_extract_clauses. Indices count Unicode scalars, like Python str.

let qwen3MinCommaCJK = 10
let qwen3MinCommaENWords = 6
let qwen3SoftCJKChars = 22
let qwen3SoftENWords = 14

private let markdownChars: Set<Unicode.Scalar> = ["*", "`", "#", "_", "~"]
private let sentenceEnd: Set<Unicode.Scalar> = [".", "!", "?", "\u{3002}", "\u{ff01}", "\u{ff1f}", "\n"]
private let clausePause: Set<Unicode.Scalar> = [",", ";", ":", "\u{ff0c}", "\u{ff1b}", "\u{ff1a}"]

typealias Scalars = [Unicode.Scalar]

extension Array where Element == Unicode.Scalar {
    var string: String { var s = String.UnicodeScalarView(); s.append(contentsOf: self); return String(s) }
}

private func isSpace(_ u: Unicode.Scalar) -> Bool { u.properties.isWhitespace }

func cleanClause(_ text: String) -> String {
    var s = String(String.UnicodeScalarView(text.unicodeScalars.filter { !markdownChars.contains($0) }))
    if hasCJK(s) {
        s = s.replacingOccurrences(of: "\u{2103}", with: "摄氏度").replacingOccurrences(of: "°C", with: "摄氏度")
            .replacingOccurrences(of: "\u{2109}", with: "华氏度")
    }
    var out = Scalars()
    var inSpace = false
    for u in s.unicodeScalars {
        if isSpace(u) {
            if !inSpace { out.append(" ") }
            inSpace = true
        } else {
            out.append(u)
            inSpace = false
        }
    }
    while let f = out.first, isSpace(f) { out.removeFirst() }
    while let l = out.last, isSpace(l) { out.removeLast() }
    return out.string
}

private func wordCount(_ s: String) -> Int {
    s.unicodeScalars.split(whereSeparator: isSpace).count
}

/// Appends ready clauses to `queue`, advancing `consumed` (scalar offset into `text`).
func extractClauses(text: String, finished: Bool, consumed: inout Int, queue: inout [String]) {
    let all = Scalars(text.unicodeScalars)
    while true {
        let rem = Scalars(all[min(consumed, all.count)...])
        if rem.isEmpty { return }
        if let e = rem.firstIndex(where: { sentenceEnd.contains($0) }) {
            let cand = cleanClause(Scalars(rem[...e]).string)
            if cand.unicodeScalars.count >= 2 || finished {
                consumed += e + 1
                if !cand.isEmpty { queue.append(cand) }
                continue
            }
        }
        var searchPos = 0
        var splitComma = false
        while let p = rem[searchPos...].firstIndex(where: { clausePause.contains($0) }) {
            let cand = cleanClause(Scalars(rem[...p]).string)
            let longEnough = hasCJK(cand) ? cand.unicodeScalars.count >= qwen3MinCommaCJK
                : wordCount(cand) >= qwen3MinCommaENWords
            if longEnough {
                consumed += p + 1
                if !cand.isEmpty { queue.append(cand) }
                splitComma = true
                break
            }
            searchPos = p + 1
        }
        if splitComma { continue }
        if finished {
            consumed = all.count
            let cand = cleanClause(rem.string)
            if !cand.isEmpty { queue.append(cand) }
            return
        }
        let cleanedRem = cleanClause(rem.string)
        if hasCJK(cleanedRem) {
            if cleanedRem.unicodeScalars.count >= qwen3SoftCJKChars {
                consumed += rem.count
                queue.append(cleanedRem)
                continue
            }
        } else if rem.filter({ $0 == " " }).count + 1 > qwen3SoftENWords, let lastSp = rem.lastIndex(of: " "), lastSp > 0 {
            let cand = cleanClause(Scalars(rem[..<lastSp]).string)
            consumed += lastSp + 1
            if !cand.isEmpty { queue.append(cand) }
            continue
        }
        return
    }
}

public enum AmphionVoiceTesting {
    /// Streams `text` in `step`-scalar chunks through the clause splitter; returns (scalar offset, clause) events.
    public static func segment(_ text: String, step: Int) -> [(Int, String)] {
        let all = Scalars(text.unicodeScalars)
        var consumed = 0, queue = [String](), events = [(Int, String)]()
        var i = step
        while i < all.count + step {
            let n = min(i, all.count)
            extractClauses(text: Scalars(all[..<n]).string, finished: n >= all.count, consumed: &consumed, queue: &queue)
            events += queue.map { (n, $0) }
            queue.removeAll()
            i += step
        }
        return events
    }
}
