import Foundation

/// Minimal .npy reader (C order, little-endian f4/f8/u1/b1).
public struct NpyArray {
    public let shape: [Int]
    public let floats: [Float]

    public init(url: URL) throws {
        let d = try Data(contentsOf: url)
        guard d.count > 10, d.prefix(6) == Data([0x93] + Array("NUMPY".utf8)) else { throw EarError.badFile(url.path) }
        let major = d[6]
        let hlen: Int, hstart: Int
        if major == 1 {
            hlen = Int(d[8]) | Int(d[9]) << 8; hstart = 10
        } else {
            hlen = Int(d[8]) | Int(d[9]) << 8 | Int(d[10]) << 16 | Int(d[11]) << 24; hstart = 12
        }
        let header = String(decoding: d[hstart..<(hstart + hlen)], as: UTF8.self)
        guard !header.contains("'fortran_order': True") else { throw EarError.badFile(url.path) }
        let descr = header.components(separatedBy: "'descr': '")[1].prefix { $0 != "'" }
        let shapeStr = header.components(separatedBy: "'shape': (")[1].prefix { $0 != ")" }
        shape = shapeStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        let n = shape.reduce(1, *)
        let body = d.subdata(in: (hstart + hlen)..<d.count)
        switch descr {
        case "<f4":
            floats = body.withUnsafeBytes { Array($0.bindMemory(to: Float.self).prefix(n)) }
        case "<f8":
            floats = body.withUnsafeBytes { $0.bindMemory(to: Double.self).prefix(n).map { Float($0) } }
        case "|u1", "|b1":
            floats = body.prefix(n).map { Float($0) }
        default:
            throw EarError.badFile("\(url.path): dtype \(descr)")
        }
    }
}

public enum EarError: Error, CustomStringConvertible {
    case badFile(String)
    case badInput(String)
    public var description: String {
        switch self {
        case .badFile(let s): return "bad file: \(s)"
        case .badInput(let s): return "bad input: \(s)"
        }
    }
}
