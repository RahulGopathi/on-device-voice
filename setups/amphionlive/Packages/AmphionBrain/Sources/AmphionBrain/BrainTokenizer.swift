import Foundation
import Hub
import Tokenizers

/// Encode via swift-transformers; decode reimplemented to match HF `tokenizers` ByteLevel decode byte for byte.
public final class BrainTokenizer {
    let tokenizer: Tokenizer
    private var idToToken: [String?]
    private var addedContent: [Int: (content: String, special: Bool)] = [:]
    private var byteDecoder: [Unicode.Scalar: UInt8] = [:]

    public init(directory: URL) throws {
        let dataURL = directory.appendingPathComponent("tokenizer.json")
        let cfgURL = directory.appendingPathComponent("tokenizer_config.json")
        guard
            let data = try JSONSerialization.jsonObject(with: Data(contentsOf: dataURL)) as? [NSString: Any],
            let cfg = try JSONSerialization.jsonObject(with: Data(contentsOf: cfgURL)) as? [NSString: Any]
        else { throw BrainError.invalid("tokenizer json") }
        tokenizer = try AutoTokenizer.from(tokenizerConfig: Config(cfg), tokenizerData: Config(data))

        guard let model = data["model"] as? [String: Any], let vocab = model["vocab"] as? [String: Int] else {
            throw BrainError.invalid("tokenizer.json model.vocab")
        }
        let added = (data["added_tokens"] as? [[String: Any]]) ?? []
        var maxId = vocab.values.max() ?? 0
        for a in added { maxId = max(maxId, a["id"] as? Int ?? 0) }
        idToToken = Array(repeating: nil, count: maxId + 1)
        for (tok, id) in vocab { idToToken[id] = tok }
        for a in added {
            guard let id = a["id"] as? Int, let c = a["content"] as? String else { continue }
            addedContent[id] = (c, a["special"] as? Bool ?? false)
        }
        byteDecoder = Self.bytesToUnicode()
    }

    static func bytesToUnicode() -> [Unicode.Scalar: UInt8] {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var out: [Unicode.Scalar: UInt8] = [:]
        for (b, c) in zip(bs, cs) { out[UnicodeScalar(c)!] = UInt8(b) }
        return out
    }

    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    public func isSpecial(_ id: Int) -> Bool { addedContent[id]?.special ?? false }

    /// Same as HF `decode(ids, skip_special_tokens=...)` for a ByteLevel BPE tokenizer (lossy UTF-8).
    public func decode(_ ids: [Int], skipSpecial: Bool) -> String {
        var bytes: [UInt8] = []
        for id in ids {
            let tok: String
            if let a = addedContent[id] {
                if skipSpecial && a.special { continue }
                tok = a.content
            } else if id >= 0, id < idToToken.count, let t = idToToken[id] {
                tok = t
            } else {
                continue
            }
            var tb: [UInt8] = []
            var ok = true
            for ch in tok.unicodeScalars {
                guard let b = byteDecoder[ch] else { ok = false; break }
                tb.append(b)
            }
            bytes.append(contentsOf: ok ? tb : Array(tok.utf8))
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}

public enum BrainError: Error, CustomStringConvertible {
    case invalid(String)
    public var description: String {
        switch self { case .invalid(let s): return "AmphionBrain: invalid \(s)" }
    }
}
