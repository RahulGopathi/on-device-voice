import AmphionEar
import Foundation

// Usage: QuantizeEar <4-bit bundle dir> <out ear_q8.safetensors>
let a = CommandLine.arguments
guard a.count == 3 else { print("usage: QuantizeEar <4-bit bundle dir> <out.safetensors>"); exit(1) }
let ear = try AmphionEar(bundleDir: URL(fileURLWithPath: a[1]), quantizeBits: 8)
try ear.saveWeights(to: URL(fileURLWithPath: a[2]))
print("saved \(a[2])")
