import Foundation

final class TalkState: ObservableObject {
    struct Line: Identifiable {
        let id = UUID()
        let who: Who
        var text: String
        var note: String = ""
    }
    enum Who { case you, model }

    @Published var youLevel: Float = 0
    @Published var modelLevel: Float = 0
    @Published var lines: [Line] = []
    @Published var status = "Loading model…"
    @Published var event = ""
    @Published var frameMs: Double = 0
    @Published var lagS: Double = 0
    @Published var memoryGB: Double = 0
    @Published var modelName = "AmphionLive 1.7B · 8-bit"
    @Published var running = false
    @Published var intro = true
    @Published var smooth = true { didSet { onSmooth?(smooth) } }
    var onSmooth: ((Bool) -> Void)?

    func say(_ who: Who, _ text: String, note: String = "") {
        lines.append(Line(who: who, text: text, note: note))
        if lines.count > 6 { lines.removeFirst(lines.count - 6) }
    }

    func startModel() { say(.model, "") }

    // A line never starts with stray punctuation (e.g. the "." left over when a reply is cut).
    func appendModel(_ delta: String) {
        if let i = lines.indices.last, lines[i].who == .model, lines[i].note.isEmpty, !lines[i].text.isEmpty {
            lines[i].text += delta
            return
        }
        let d = String(delta.drop { $0.isWhitespace || $0.isPunctuation })
        if d.isEmpty { return }
        if let i = lines.indices.last, lines[i].who == .model, lines[i].note.isEmpty { lines[i].text = d } else { say(.model, d) }
    }

    func markModelCut() {
        if let i = lines.lastIndex(where: { $0.who == .model }) { lines[i].note = "stopped: you cut in" }
    }
}
