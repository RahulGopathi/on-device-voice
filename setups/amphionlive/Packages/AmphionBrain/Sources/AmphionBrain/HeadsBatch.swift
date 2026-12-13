import Foundation
import MLX
import MLXNN

// Duplex heads over N frames at once with, row for row, the values of N one-frame calls (MLX fp32 matmul
// rounds by its kernel choice, so each product is laid out to get the same kernel as the one-frame call).

/// One-row products for n rows: a strided batch against a broadcast weight keeps MLX on its batched gemv.
func rowsLinear(_ l: Linear, _ x: MLXArray) -> MLXArray {
    let n = x.dim(0), k = x.dim(-1), o = l.weight.dim(0)
    let padded = concatenated([x.reshaped(n, 1, k), MLXArray.zeros([n, 1, k], dtype: x.dtype)], axis: 1)
    let xb = padded[0..., 0 ..< 1, 0...]
    let wt = broadcast(l.weight.T, to: [n, k, o])
    let out = l.bias.map { addMM(broadcast($0, to: [n, 1, o]), xb, wt) } ?? matmul(xb, wt)
    return out.reshaped(n, o)
}

/// Linear over n sequences [n, T, K]: one product where the single-sequence call takes the regular gemm,
/// one call per sequence where it may take split-K (its partitions depend on the row count).
func seqLinear(_ l: Linear, _ x: MLXArray) -> MLXArray {
    let n = x.dim(0), t = x.dim(1), k = x.dim(2), o = l.weight.dim(0)
    let maybeSplitK = k / 16 >= 8 && k >= max(t, o) && ((t + 15) / 16) * ((o + 15) / 16) <= 2048
    if n == 1 || !maybeSplitK { return l(x) }
    return concatenated((0 ..< n).map { l(x[$0 ..< $0 + 1]) }, axis: 0)
}

extension BandedWindowLayer {
    func batchedExact(_ x: MLXArray) -> MLXArray {
        let (b, t, d) = (x.dim(0), x.dim(1), x.dim(2))
        let p = seqLinear(qkv, norm1(x)).reshaped(b, t, 3, numHeads, headDim)
        let q = p[0..., 0..., 0].transposed(0, 2, 1, 3)
        let k = p[0..., 0..., 1].transposed(0, 2, 1, 3)
        let v = p[0..., 0..., 2].transposed(0, 2, 1, 3)
        let a = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .array(mask(t, q.dtype)))
        let h = x + seqLinear(outProj, a.transposed(0, 2, 1, 3).reshaped(b, t, d))
        return h + seqLinear(linear2, gelu(seqLinear(linear1, norm2(h))))
    }
}

extension DuplexHeads {
    /// projectUser for n encoder frames [n, E] -> [n, H].
    func projectUserRows(_ encs: MLXArray) -> MLXArray {
        let x = audioProj.norm(encs.asType(dtype))
        return rowsLinear(audioProj.fc2, gelu(rowsLinear(audioProj.fc1, x)))
    }

    /// Fusion of n closed slots (pad text, user audio) after a full history; returns fused [1, n, H] and projected [1, n, D].
    func fuseClosedRows(_ users: MLXArray, padText: MLXArray, history: MLXArray) -> (MLXArray, MLXArray) {
        let f = fusion
        let n = users.dim(0), hd = users.dim(1)
        let proj = rowsLinear(f.carrierProj, users) + rowsLinear(f.userProj, users)
        let hist = history.asType(proj.dtype)
        let full = concatenated([hist, proj.expandedDimensions(axis: 0)], axis: 1)
        let l = hist.dim(1)
        let padLen = f.windowFrames - 1
        let pad = broadcast(f.windowPad.asType(proj.dtype).reshaped(1, 1, f.dim), to: [1, padLen, f.dim])
        var x = concatenated((0 ..< n).map { k in concatenated([pad, full[0..., k ..< k + l + 1, 0...]], axis: 1) }, axis: 0)
        for layer in f.windowTransformer { x = layer.batchedExact(x) }
        let windowOut = x[0..., (x.dim(1) - 1)..., 0...].reshaped(n, f.dim)
        let up = rowsLinear(f.upProj, f.norm(windowOut)).reshaped(n, 1, hd)
        let carrier = MLX.where(MLXArray([true]).reshaped(1, 1, 1), users.reshaped(n, 1, hd), broadcast(padText, to: [n, 1, hd]))
        var openUser = MLX.where(MLXArray([true]).reshaped(1, 1, 1), MLXArray.zeros(like: carrier), carrier)
        if f.openUserNorm, let textRms = f.textRms {
            let u32 = openUser.asType(.float32)
            let rms = sqrt(mean(u32 * u32, axis: -1, keepDims: true) + openUserNormEps)
            openUser = (u32 * (textRms / rms)).asType(carrier.dtype)
        }
        let fused = carrier + f.openUserScale * openUser + f.residualScale * up
        return (fused.reshaped(1, n, hd), proj.expandedDimensions(axis: 0))
    }

    /// "real" yield logits for n frames after a full audio history; returns logits [n] and the audio sequence.
    func yieldRealRows(_ hidden: MLXArray, _ encs: MLXArray, history: MLXArray?) -> (MLXArray, MLXArray?) {
        let n = hidden.dim(0)
        let legacy = rowsLinear(controlHead, hidden.asType(controlHead.weight.dtype))[0..., yieldControlSlot].asType(.float32)
        guard let head = audioYieldHead, let history else { return (legacy, nil) }
        let proj = rowsLinear(head.apLin, head.apNorm(encs.asType(head.apLin.weight.dtype)))
        let full = concatenated([history.asType(proj.dtype), proj.expandedDimensions(axis: 0)], axis: 1)
        let l = history.dim(1)
        var x = concatenated((0 ..< n).map { k in full[0..., k ..< k + l + 1, 0...] }, axis: 0)
        for layer in head.layers { x = layer.batchedExact(x) }
        let ctx = x[0..., (x.dim(1) - 1)..., 0...].reshaped(n, -1)
        let th = rowsLinear(head.tpLin, head.tpNorm(hidden.asType(head.tpLin.weight.dtype)))
        var h = (head.readout[0] as! LayerNorm)(concatenated([th, ctx], axis: -1))
        h = rowsLinear(head.readout[1] as! Linear, h)
        h = gelu(h)
        let res = rowsLinear(head.readout[3] as! Linear, h)[0..., 0]
        return (legacy + res.asType(.float32), full)
    }
}
