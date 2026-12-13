import Foundation

// Port of talker.py spoken_number_words (English path; the Qwen3 path never calls it on CJK text).

private let enOnes = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
private let enTens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
private let enScales: [(Int, String)] = [(1_000_000_000_000, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")]
private let enOrd = ["one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"]
private let enCur: [String: (String, String, String, String)] = [
    "$": ("dollar", "dollars", "cent", "cents"), "\u{20ac}": ("euro", "euros", "cent", "cents"),
    "\u{00a3}": ("pound", "pounds", "penny", "pence"), "\u{00a5}": ("yuan", "yuan", "fen", "fen"),
]

private let numRE = try! NSRegularExpression(pattern:
    "(?<cur>[$\\u20ac\\u00a3\\u00a5])?(?<num>\\d+(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)"
    + "(?<scale> (?:thousand|million|billion|trillion)\\b)?"
    + "(?:(?<time>:\\d{2})|(?<ord>st|nd|rd|th)\\b|(?<pct>\\s?%)|(?<deg>\\s?\\u00b0\\s?[CF])\\b)?")
private let rangeRE = try! NSRegularExpression(pattern: "\\s?[-\\u2013~]\\s?(?=[$\\u20ac\\u00a3\\u00a5]?\\d)")
let cjkRE = try! NSRegularExpression(pattern: "[\\u3400-\\u9fff]")

func hasCJK(_ s: String) -> Bool {
    cjkRE.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil
}

private func digitValues(_ s: String) -> [Int] {
    s.unicodeScalars.compactMap { $0.properties.numericType == .decimal ? Int($0.properties.numericValue ?? 0) : nil }
}

private func intValue(_ s: String) -> Int { digitValues(s).reduce(0) { $0 * 10 + $1 } }

func enInt(_ n: Int) -> String {
    if n < 20 { return enOnes[n] }
    if n < 100 {
        let r = n % 10
        return r == 0 ? enTens[n / 10] : "\(enTens[n / 10])-\(enOnes[r])"
    }
    if n < 1000 {
        let r = n % 100
        return r == 0 ? "\(enOnes[n / 100]) hundred" : "\(enOnes[n / 100]) hundred \(enInt(r))"
    }
    for (sv, sn) in enScales where n >= sv {
        let r = n % sv
        let pref = "\(enInt(n / sv)) \(sn)"
        return r == 0 ? pref : "\(pref) \(enInt(r))"
    }
    return String(n)
}

private func enYear(_ y: Int) -> String {
    if (2000 ... 2009).contains(y) { return y == 2000 ? "two thousand" : "two thousand \(enOnes[y - 2000])" }
    let hi = y / 100, lo = y % 100
    let hw = enInt(hi)
    if lo == 0 { return "\(hw) hundred" }
    if lo < 10 { return "\(hw) oh \(enOnes[lo])" }
    return "\(hw) \(enInt(lo))"
}

private func rpartition(_ s: String, _ sep: Character) -> (String, Bool, String) {
    guard let i = s.lastIndex(of: sep) else { return ("", false, s) }
    return (String(s[..<i]), true, String(s[s.index(after: i)...]))
}

private func enOrdinal(_ n: Int) -> String {
    let w = enInt(n)
    let (head, _, last) = rpartition(w, " ")
    let (lh, dash, lt) = rpartition(last, "-")
    let base = dash ? lt : last
    let ow = enOrd[base] ?? (base.hasSuffix("y") ? "\(base.dropLast())ieth" : "\(base)th")
    let fl = dash ? "\(lh)-\(ow)" : ow
    return head.isEmpty ? fl : "\(head) \(fl)"
}

private func splitNum(_ raw: String) -> (String, String) {
    let s = raw.replacingOccurrences(of: ",", with: "")
    guard let dot = s.firstIndex(of: ".") else { return (s, "") }
    return (String(s[..<dot]), String(s[s.index(after: dot)...]))
}

private func enNum(_ raw: String, allowYear: Bool) -> String {
    let (whole, frac) = splitNum(raw)
    let wd = digitValues(whole)
    if wd.count > 15 { return wd.map { enOnes[$0] }.joined(separator: " ") }
    let w: String
    if allowYear, frac.isEmpty, !raw.contains(","), wd.count == 4, (1100 ... 2099).contains(intValue(whole)) {
        w = enYear(intValue(whole))
    } else {
        w = enInt(intValue(whole))
    }
    return frac.isEmpty ? w : "\(w) point \(digitValues(frac).map { enOnes[$0] }.joined(separator: " "))"
}

private struct NumMatch {
    let range: NSRange
    let groups: [String: String]
    func g(_ k: String) -> String? { groups[k] }
}

private func fmtMatch(_ m: NumMatch) -> String {
    let cur = m.g("cur"), raw = m.g("num")!
    if let time = m.g("time") {
        let hrs = intValue(splitNum(raw).0)
        let mins = intValue(String(time.dropFirst()))
        let hw = enInt(hrs)
        return mins == 0 ? hw : (mins < 10 ? "\(hw) oh \(enOnes[mins])" : "\(hw) \(enInt(mins))")
    }
    if m.g("ord") != nil { return enOrdinal(intValue(splitNum(raw).0)) }
    let sc = m.g("scale") ?? ""
    if let cur, !sc.isEmpty { return "\(enNum(raw, allowYear: false))\(sc) \(enCur[cur]!.1)" }
    if let cur {
        let (one, many, sone, smany) = enCur[cur]!
        let (whole, frac) = splitNum(raw)
        var w = "\(enInt(intValue(whole))) \(whole == "1" ? one : many)"
        if !frac.isEmpty, frac.unicodeScalars.count == 2, intValue(frac) != 0 {
            w = "\(w) and \(enInt(intValue(frac))) \(frac == "01" ? sone : smany)"
        }
        return w
    }
    let w = enNum(raw, allowYear: m.g("pct") == nil && m.g("deg") == nil && sc.isEmpty) + sc
    if m.g("pct") != nil { return "\(w) percent" }
    if let deg = m.g("deg") {
        return "\(w) degrees \(deg.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("C") ? "Celsius" : "Fahrenheit")"
    }
    return w
}

private func isAlpha(_ u: unichar) -> Bool {
    guard let s = Unicode.Scalar(u) else { return false }
    switch s.properties.generalCategory {
    case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
    default: return false
    }
}

private func isDigitChar(_ c: Character?) -> Bool {
    guard let c, let s = c.unicodeScalars.last else { return false }
    return s.properties.numericType == .decimal || s.properties.numericType == .digit
}

public func spokenNumberWords(_ text: String) -> String {
    let ns = text as NSString
    let len = ns.length
    let names = ["cur", "num", "scale", "time", "ord", "pct", "deg"]
    let matches: [NumMatch] = numRE.matches(in: text, range: NSRange(location: 0, length: len)).map { r in
        var g = [String: String]()
        for n in names {
            let rr = r.range(withName: n)
            if rr.location != NSNotFound { g[n] = ns.substring(with: rr) }
        }
        return NumMatch(range: r.range, groups: g)
    }
    var out = [String]()
    var cur = 0
    for (i, m) in matches.enumerated() {
        let start = m.range.location, end = NSMaxRange(m.range)
        if start < cur { continue }
        let gl = start > 0 && isAlpha(ns.character(at: start - 1))
        let gr = end < len && isAlpha(ns.character(at: end)) && m.g("ord") == nil
        if gl || gr { continue }
        out.append(ns.substring(with: NSRange(location: cur, length: start - cur)))
        var w = fmtMatch(m)
        var se = end
        if i + 1 < matches.count {
            let nm = matches[i + 1]
            if let rg = rangeRE.firstMatch(in: text, options: [.anchored], range: NSRange(location: se, length: len - se)),
               NSMaxRange(rg.range) == nm.range.location {
                w = "\(w) to \(fmtMatch(nm))"
                se = NSMaxRange(nm.range)
            }
        }
        if let last = out.last, !last.isEmpty, isDigitChar(last.last) { w = " " + w }
        out.append(w)
        cur = se
    }
    out.append(ns.substring(from: cur))
    return out.joined()
}
