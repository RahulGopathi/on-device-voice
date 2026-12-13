import MLX
import MLXNN

// Local addition: q/k/v and gate/up quantized projections run as one matmul each (fewer kernels, same per-row math).
final class FusedQProj {
    let w: MLXArray, scales: MLXArray, biases: MLXArray?
    let groupSize: Int, bits: Int, mode: QuantizationMode
    let splits: [Int]

    init?(_ layers: [Linear]) {
        let qs = layers.compactMap { $0 as? QuantizedLinear }
        guard qs.count == layers.count, let f = qs.first,
              qs.allSatisfy({ $0.bias == nil && $0.globalScale == nil && $0.groupSize == f.groupSize && $0.bits == f.bits
                  && $0.mode == f.mode && ($0.biases == nil) == (f.biases == nil) })
        else { return nil }
        (groupSize, bits, mode) = (f.groupSize, f.bits, f.mode)
        w = concatenated(qs.map(\.weight), axis: 0)
        scales = concatenated(qs.map(\.scales), axis: 0)
        biases = f.biases == nil ? nil : concatenated(qs.map { $0.biases! }, axis: 0)
        var acc = 0
        splits = qs.dropLast().map { acc += $0.weight.dim(0); return acc }
        eval([w, scales] + (biases.map { [$0] } ?? []))
    }

    func callAsFunction(_ x: MLXArray) -> [MLXArray] {
        let y = quantizedMM(x, w, scales: scales, biases: biases, transpose: true, groupSize: groupSize, bits: bits, mode: mode)
        return split(y, indices: splits, axis: -1)
    }
}
