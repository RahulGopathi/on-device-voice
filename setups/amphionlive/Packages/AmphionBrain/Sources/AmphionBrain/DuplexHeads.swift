import Foundation
import MLX
import MLXNN

let controlSlots = 5
let yieldControlSlot = 0
let openUserNormEps: Float = 1e-6

final class AudioProjector: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ inputDim: Int, _ hidden: Int) {
        _norm.wrappedValue = LayerNorm(dimensions: inputDim)
        _fc1.wrappedValue = Linear(inputDim, hidden)
        _fc2.wrappedValue = Linear(hidden, hidden)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc1(norm(x)))) }
}

final class BandedWindowLayer: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let lookback: Int
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "linear1") var linear1: Linear
    @ModuleInfo(key: "linear2") var linear2: Linear
    @ParameterInfo(key: "relative_bias") var relativeBias: MLXArray
    private var maskCache: [Int: MLXArray] = [:]

    init(_ dim: Int, _ heads: Int, _ ffn: Int, _ lookback: Int) {
        numHeads = heads
        headDim = dim / heads
        scale = pow(Float(headDim), -0.5)
        self.lookback = lookback
        _norm1.wrappedValue = LayerNorm(dimensions: dim)
        _qkv.wrappedValue = Linear(dim, 3 * dim)
        _outProj.wrappedValue = Linear(dim, dim)
        _norm2.wrappedValue = LayerNorm(dimensions: dim)
        _linear1.wrappedValue = Linear(dim, ffn)
        _linear2.wrappedValue = Linear(ffn, dim)
        _relativeBias.wrappedValue = MLXArray.zeros([heads, lookback + 1])
    }

    func mask(_ t: Int, _ dtype: DType) -> MLXArray {
        if let m = maskCache[t], m.dtype == dtype { return m }
        let pos = MLXArray(Int32(0) ..< Int32(t))
        let dist = pos.expandedDimensions(axis: 1) - pos.expandedDimensions(axis: 0)
        let clamped = clip(dist, min: 0, max: lookback)
        var bias = relativeBias.take(clamped, axis: 1)
        let invalid = (dist .< 0) .|| (dist .> lookback)
        bias = MLX.where(invalid.expandedDimensions(axis: 0), MLXArray(Float(-1e9)).asType(bias.dtype), bias)
        let m = bias.expandedDimensions(axis: 0).asType(dtype)
        eval(m)
        maskCache[t] = m
        return m
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, t, d) = (x.dim(0), x.dim(1), x.dim(2))
        let p = qkv(norm1(x)).reshaped(b, t, 3, numHeads, headDim)
        let q = p[0..., 0..., 0].transposed(0, 2, 1, 3)
        let k = p[0..., 0..., 1].transposed(0, 2, 1, 3)
        let v = p[0..., 0..., 2].transposed(0, 2, 1, 3)
        let a = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .array(mask(t, q.dtype)))
        let h = x + outProj(a.transposed(0, 2, 1, 3).reshaped(b, t, d))
        return h + linear2(gelu(linear1(norm2(h))))
    }
}

final class UserChannelFusion: Module {
    let dim: Int
    let windowFrames: Int
    let openUserNorm: Bool
    @ModuleInfo(key: "carrier_proj") var carrierProj: Linear
    @ModuleInfo(key: "user_proj") var userProj: Linear
    @ParameterInfo(key: "window_pad") var windowPad: MLXArray
    @ModuleInfo(key: "window_transformer") var windowTransformer: [BandedWindowLayer]
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ParameterInfo(key: "residual_scale") var residualScale: MLXArray
    @ParameterInfo(key: "open_user_scale") var openUserScale: MLXArray
    @ParameterInfo(key: "text_rms") var textRms: MLXArray?

    init(hidden: Int, dim: Int, windowFrames: Int, openUserNorm: Bool, layers: Int = 2, heads: Int = 8, ffnMult: Int = 4) {
        self.dim = dim
        self.windowFrames = windowFrames
        self.openUserNorm = openUserNorm
        _carrierProj.wrappedValue = Linear(hidden, dim, bias: false)
        _userProj.wrappedValue = Linear(hidden, dim, bias: false)
        _windowPad.wrappedValue = MLXArray.zeros([dim])
        _windowTransformer.wrappedValue = distributeLookbackFrames(windowFrames - 1, layers).map {
            BandedWindowLayer(dim, heads, ffnMult * dim, $0)
        }
        _norm.wrappedValue = LayerNorm(dimensions: dim)
        _upProj.wrappedValue = Linear(dim, hidden, bias: false)
        _residualScale.wrappedValue = MLXArray.zeros([])
        _openUserScale.wrappedValue = MLXArray.zeros([])
        _textRms.wrappedValue = openUserNorm ? MLXArray.zeros([]) : nil
    }

    func runWindow(_ frames: MLXArray) -> MLXArray {
        let b = frames.dim(0)
        let padLen = windowFrames - 1
        let pad = broadcast(windowPad.asType(frames.dtype).reshaped(1, 1, dim), to: [b, padLen, dim])
        var s = concatenated([pad, frames], axis: 1)
        for l in windowTransformer { s = l(s) }
        return s[0..., padLen..., 0...]
    }

    /// Returns (fused, projected); `closed` is [B, T] bool.
    func callAsFunction(_ text: MLXArray, _ user: MLXArray, _ closed: MLXArray, history: MLXArray?) -> (MLXArray, MLXArray) {
        let cm = closed.expandedDimensions(axis: -1)
        let carrier = MLX.where(cm, user, text)
        let projected = carrierProj(carrier) + userProj(user)
        let windowOut: MLXArray
        if let history {
            let comb = concatenated([history.asType(projected.dtype), projected], axis: 1)
            windowOut = runWindow(comb)[0..., history.dim(1)..., 0...]
        } else {
            windowOut = runWindow(projected)
        }
        var openUser = MLX.where(cm, MLXArray.zeros(like: user), user)
        if openUserNorm, let textRms {
            let u32 = openUser.asType(.float32)
            let rms = sqrt(mean(u32 * u32, axis: -1, keepDims: true) + openUserNormEps)
            openUser = (u32 * (textRms / rms)).asType(user.dtype)
        }
        let fused = carrier + openUserScale * openUser + residualScale * upProj(norm(windowOut))
        return (fused, projected)
    }
}

final class CausalAudioYieldHead: Module {
    let windowFrames: Int
    @ParameterInfo(key: "null_hidden") var nullHidden: MLXArray?
    @ModuleInfo(key: "audio_proj") var audioProj: [Module]
    @ModuleInfo(key: "thinker_proj") var thinkerProj: [Module]
    @ModuleInfo(key: "layers") var layers: [BandedWindowLayer]
    @ModuleInfo(key: "readout") var readout: [Module]

    init(hidden: Int, audioDim: Int, s: YieldAudioSpec) {
        windowFrames = s.windowFrames
        _nullHidden.wrappedValue = s.nullHidden ? MLXArray.zeros([hidden]) : nil
        _audioProj.wrappedValue = [LayerNorm(dimensions: audioDim), Linear(audioDim, s.dim)]
        _thinkerProj.wrappedValue = [LayerNorm(dimensions: hidden), Linear(hidden, s.dim)]
        _layers.wrappedValue = distributeLookbackFrames(s.windowFrames - 1, s.numLayers).map {
            BandedWindowLayer(s.dim, s.numHeads, s.ffnMult * s.dim, $0)
        }
        _readout.wrappedValue = [LayerNorm(dimensions: 2 * s.dim), Linear(2 * s.dim, s.dim), GELU(), Linear(s.dim, 1)]
    }

    var apNorm: LayerNorm { audioProj[0] as! LayerNorm }
    var apLin: Linear { audioProj[1] as! Linear }
    var tpNorm: LayerNorm { thinkerProj[0] as! LayerNorm }
    var tpLin: Linear { thinkerProj[1] as! Linear }

    func encodeAudio(_ frames: MLXArray, history: MLXArray?) -> (MLXArray, MLXArray, MLXArray) {
        let proj = apLin(apNorm(frames.asType(apLin.weight.dtype)))
        let seq = history.map { concatenated([$0.asType(proj.dtype), proj], axis: 1) } ?? proj
        var s = seq
        for l in layers { s = l(s) }
        let n = frames.dim(1)
        let ctx = s[0..., (s.dim(1) - n)..., 0...]
        let keep = windowFrames - 1
        let hist = keep > 0 ? seq[0..., max(0, seq.dim(1) - keep)..., 0...] : seq[0..., ..<0, 0...]
        return (ctx, hist, seq)
    }

    func scoreAudioContext(_ hidden: MLXArray, _ ctx: MLXArray) -> MLXArray {
        let th = tpLin(tpNorm(hidden.asType(tpLin.weight.dtype)))
        var h = (readout[0] as! LayerNorm)(concatenated([th, ctx], axis: -1))
        h = (readout[1] as! Linear)(h)
        h = gelu(h)
        return (readout[3] as! Linear)(h)[.ellipsis, 0]
    }
}

struct YieldReadout {
    let selected: MLXArray
    let audioHistory: MLXArray?
    var audioSeq: MLXArray? = nil
}

final class DuplexHeads: Module {
    @ModuleInfo(key: "audio_proj") var audioProj: AudioProjector
    @ModuleInfo(key: "fusion") var fusion: UserChannelFusion
    @ModuleInfo(key: "control_embedding") var controlEmbedding: Embedding
    @ModuleInfo(key: "control_head") var controlHead: Linear
    @ModuleInfo(key: "audio_yield_head") var audioYieldHead: CausalAudioYieldHead?

    init(spec: AmphionSpec) {
        _audioProj.wrappedValue = AudioProjector(spec.encoderDim, spec.hiddenSize)
        _fusion.wrappedValue = UserChannelFusion(
            hidden: spec.hiddenSize, dim: spec.fusionDim, windowFrames: spec.fusionWindowFrames,
            openUserNorm: spec.openUserNorm)
        _controlEmbedding.wrappedValue = Embedding(embeddingCount: controlSlots, dimensions: spec.hiddenSize)
        _controlHead.wrappedValue = Linear(spec.hiddenSize, controlSlots)
        _audioYieldHead.wrappedValue = spec.yieldAudio.map {
            CausalAudioYieldHead(hidden: spec.hiddenSize, audioDim: spec.encoderDim, s: $0)
        }
    }

    static func load(spec: AmphionSpec) throws -> DuplexHeads {
        let h = DuplexHeads(spec: spec)
        let raw = try loadArrays(url: spec.duplexHeadsURL).mapValues { $0.asType(.float32) }
        try h.update(parameters: ModuleParameters.unflattened(raw), verify: [.all])
        eval(h)
        return h
    }

    var dtype: DType { audioProj.norm.weight!.dtype }

    func projectUser(_ enc: MLXArray) -> MLXArray { audioProj(enc.asType(dtype)) }

    func yieldControlEmbedding(_ dt: DType) -> MLXArray { controlEmbedding.weight[yieldControlSlot].asType(dt) }

    private func legacyAndResidual(_ hidden: MLXArray, _ ctx: MLXArray?, _ squeeze: Int) -> MLXArray {
        let legacy = controlHead(hidden.asType(controlHead.weight.dtype))[.ellipsis, yieldControlSlot]
        guard let head = audioYieldHead, let ctx else { return legacy.asType(.float32) }
        var h = hidden
        for _ in 0..<squeeze { h = h.expandedDimensions(axis: 0) }
        var res = head.scoreAudioContext(h, ctx)
        for _ in 0..<squeeze { res = res[0] }
        return legacy.asType(.float32) + res.asType(.float32)
    }

    func readoutYieldLogits(
        _ hidden: MLXArray, _ enc: MLXArray, history: MLXArray?, isTextFrame: Bool, readout: String,
        nullLogitPenalty: Double
    ) -> YieldReadout {
        guard let head = audioYieldHead else {
            let legacy = controlHead(hidden.asType(controlHead.weight.dtype))[.ellipsis, yieldControlSlot].asType(.float32)
            return YieldReadout(selected: legacy, audioHistory: nil)
        }
        let squeeze = 3 - hidden.ndim
        var a = enc
        for _ in 0..<squeeze { a = a.expandedDimensions(axis: 0) }
        let (ctx, hist, seq) = head.encodeAudio(a, history: history)
        let real = legacyAndResidual(hidden, ctx, squeeze)
        if readout == "real" || !isTextFrame { return YieldReadout(selected: real, audioHistory: hist, audioSeq: seq) }
        let nullVec = head.nullHidden!.asType(hidden.dtype)
        let nullH = broadcast(nullVec, to: hidden.shape)
        let nullLogits = legacyAndResidual(nullH, ctx, squeeze)
        let sel = readout == "null" ? nullLogits : maximum(real, nullLogits - Float(nullLogitPenalty))
        return YieldReadout(selected: sel, audioHistory: hist, audioSeq: seq)
    }
}
