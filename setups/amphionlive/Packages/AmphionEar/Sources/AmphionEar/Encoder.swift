import Foundation
import MLX
import MLXNN

/// perception.py NemotronEncoderConfig.
public struct EncoderConfig {
    public var hiddenSize = 1024
    public var numLayers = 24
    public var numHeads = 8
    public var intermediateSize = 4096
    public var convKernelSize = 9
    public var subsamplingFactor = 8
    public var subsamplingChannels = 256
    public var subsamplingKernel = 3
    public var subsamplingStride = 2
    public var numMelBins = 128
    public var slidingWindow = 57
    public var attentionBias = false
    public var convolutionBias = false
    public var scaleInput = false

    public var headDim: Int { hiddenSize / numHeads }
    public var historyFrames: Int { slidingWindow - 1 }
    public var subsamplingLayers: Int { Int(log2(Double(subsamplingFactor)).rounded()) }
    public var subsamplingOutHidden: Int {
        let k = subsamplingKernel, s = subsamplingStride
        var f = numMelBins
        for _ in 0..<subsamplingLayers { f = (f + (k - 1) + (s - 1) - k) / s + 1 }
        return subsamplingChannels * f
    }

    public init() {}

    public init(encoderDir: URL) throws {
        let d = try Data(contentsOf: encoderDir.appendingPathComponent("config.json"))
        let raw = try JSONSerialization.jsonObject(with: d) as? [String: Any] ?? [:]
        let ec = (raw["encoder_config"] as? [String: Any]) ?? raw
        func i(_ k: String, _ d: Int) -> Int { (ec[k] as? NSNumber)?.intValue ?? d }
        func b(_ k: String, _ d: Bool) -> Bool { (ec[k] as? NSNumber)?.boolValue ?? d }
        hiddenSize = i("hidden_size", 1024)
        numLayers = i("num_hidden_layers", 24)
        numHeads = i("num_attention_heads", 8)
        intermediateSize = i("intermediate_size", 4096)
        convKernelSize = i("conv_kernel_size", 9)
        subsamplingFactor = i("subsampling_factor", 8)
        subsamplingChannels = i("subsampling_conv_channels", 256)
        subsamplingKernel = i("subsampling_conv_kernel_size", 3)
        subsamplingStride = i("subsampling_conv_stride", 2)
        numMelBins = i("num_mel_bins", 128)
        slidingWindow = i("sliding_window", 57)
        attentionBias = b("attention_bias", false)
        convolutionBias = b("convolution_bias", false)
        scaleInput = b("scale_input", false)
    }
}

/// Per-session FastConformer streaming KV and convolution cache (StreamingEncoderCache).
public final class EncoderCache {
    var keys: [MLXArray]
    var values: [MLXArray]
    var conv: [String: MLXArray]
    var seenFrames: Int

    init(keys: [MLXArray], values: [MLXArray], conv: [String: MLXArray], seenFrames: Int) {
        self.keys = keys; self.values = values; self.conv = conv; self.seenFrames = seenFrames
    }

    func clone() -> EncoderCache { EncoderCache(keys: keys, values: values, conv: conv, seenFrames: seenFrames) }

    var allArrays: [MLXArray] { keys + values + Array(conv.values) }

    func maxDifference(_ o: EncoderCache) -> Float? {
        guard seenFrames == o.seenFrames, keys.count == o.keys.count, Set(conv.keys) == Set(o.conv.keys) else { return nil }
        var pairs = Array(zip(keys, o.keys)) + Array(zip(values, o.values))
        for k in conv.keys.sorted() { pairs.append((conv[k]!, o.conv[k]!)) }
        var worst: Float = 0
        for (a, b) in pairs {
            guard a.shape == b.shape else { return nil }
            worst = max(worst, abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self))
        }
        return worst
    }
}

private func lastRows(_ x: MLXArray, axis: Int, count: Int) -> MLXArray {
    let n = x.dim(axis)
    switch axis {
    case 1: return x[0..., (n - count)..<n]
    case 2: return x[0..., 0..., (n - count)..<n]
    default: fatalError("lastRows axis \(axis)")
    }
}

final class CausalConv2d: Module {
    let weight: MLXArray
    let bias: MLXArray
    let inChannels: Int, kernel: Int, stride: Int, groups: Int
    let cacheKey: String
    var leftPad: Int { kernel - stride }
    var leftPadInit: Int { kernel - 1 }
    var freqPad: (Int, Int) { (kernel - 1, stride - 1) }

    init(_ inC: Int, _ outC: Int, kernel: Int, stride: Int, groups: Int, cacheKey: String) {
        self.inChannels = inC; self.kernel = kernel; self.stride = stride; self.groups = groups; self.cacheKey = cacheKey
        weight = MLXArray.zeros([outC, kernel, kernel, inC / groups])
        bias = MLXArray.zeros([outC])
    }

    func callAsFunction(_ xIn: MLXArray, _ cache: EncoderCache, isFirst: Bool) -> MLXArray {
        let x = padded(xIn, widths: [0, 0, .init((freqPad.0, freqPad.1)), 0])
        var p = concatenated([cache.conv[cacheKey]!, x], axis: 1)
        if leftPad > 0 { cache.conv[cacheKey] = lastRows(p, axis: 1, count: leftPad) }
        if isFirst && leftPadInit > leftPad {
            p = padded(p, widths: [0, .init((leftPadInit - leftPad, 0)), 0, 0])
        }
        return conv2d(p, weight, stride: .init((stride, stride)), groups: groups) + bias
    }
}

final class PointwiseConv2d: Module {
    let weight: MLXArray
    let bias: MLXArray
    init(_ inC: Int, _ outC: Int) {
        weight = MLXArray.zeros([outC, 1, 1, inC]); bias = MLXArray.zeros([outC])
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        matmul(x, weight[0..., 0, 0, 0...].T) + bias
    }
}

final class SubsamplingLayer: Module {
    @ModuleInfo(key: "depthwise_conv") var depthwise: CausalConv2d
    @ModuleInfo(key: "pointwise_conv") var pointwise: PointwiseConv2d
    init(_ cfg: EncoderConfig, _ idx: Int) {
        let c = cfg.subsamplingChannels
        _depthwise.wrappedValue = CausalConv2d(
            c, c, kernel: cfg.subsamplingKernel, stride: cfg.subsamplingStride, groups: c, cacheKey: "subsampling.\(idx)")
        _pointwise.wrappedValue = PointwiseConv2d(c, c)
    }
    func callAsFunction(_ x: MLXArray, _ cache: EncoderCache, isFirst: Bool) -> MLXArray {
        pointwise(depthwise(x, cache, isFirst: isFirst))
    }
}

final class Subsampling: Module {
    @ModuleInfo(key: "conv_in") var convIn: CausalConv2d
    let layers: [SubsamplingLayer]
    @ModuleInfo var linear: Linear

    init(_ cfg: EncoderConfig) {
        _convIn.wrappedValue = CausalConv2d(
            1, cfg.subsamplingChannels, kernel: cfg.subsamplingKernel, stride: cfg.subsamplingStride, groups: 1,
            cacheKey: "subsampling.0")
        layers = (1..<cfg.subsamplingLayers).map { SubsamplingLayer(cfg, $0) }
        _linear.wrappedValue = Linear(cfg.subsamplingOutHidden, cfg.hiddenSize, bias: true)
    }

    func callAsFunction(_ mel: MLXArray, _ cache: EncoderCache, isFirst: Bool) -> MLXArray {
        var x = expandedDimensions(mel, axis: -1)
        x = relu(convIn(x, cache, isFirst: isFirst))
        for l in layers { x = relu(l(x, cache, isFirst: isFirst)) }
        let (b, t, f, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        x = x.transposed(0, 1, 3, 2).reshaped(b, t, c * f)
        return linear(x)
    }
}

final class FeedForward: Module {
    @ModuleInfo var linear1: Linear
    @ModuleInfo var linear2: Linear
    init(_ cfg: EncoderConfig) {
        _linear1.wrappedValue = Linear(cfg.hiddenSize, cfg.intermediateSize, bias: cfg.attentionBias)
        _linear2.wrappedValue = Linear(cfg.intermediateSize, cfg.hiddenSize, bias: cfg.attentionBias)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(silu(linear1(x))) }
}

final class RelPosAttention: Module {
    let layerIdx: Int, heads: Int, headDim: Int, hist: Int
    let scaling: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "relative_k_proj") var relKProj: Linear
    @ParameterInfo(key: "bias_u") var biasU: MLXArray
    @ParameterInfo(key: "bias_v") var biasV: MLXArray

    init(_ cfg: EncoderConfig, _ idx: Int) {
        layerIdx = idx; heads = cfg.numHeads; headDim = cfg.headDim; hist = cfg.historyFrames
        scaling = pow(Float(cfg.headDim), -0.5)
        let h = cfg.hiddenSize
        _qProj.wrappedValue = Linear(h, h, bias: cfg.attentionBias)
        _kProj.wrappedValue = Linear(h, h, bias: cfg.attentionBias)
        _vProj.wrappedValue = Linear(h, h, bias: cfg.attentionBias)
        _oProj.wrappedValue = Linear(h, h, bias: cfg.attentionBias)
        _relKProj.wrappedValue = Linear(h, h, bias: false)
        _biasU.wrappedValue = MLXArray.zeros([cfg.numHeads, cfg.headDim])
        _biasV.wrappedValue = MLXArray.zeros([cfg.numHeads, cfg.headDim])
    }

    static func relShift(_ s: MLXArray) -> MLXArray {
        let (b, h, q, p) = (s.dim(0), s.dim(1), s.dim(2), s.dim(3))
        let x = padded(s, widths: [0, 0, 0, .init((1, 0))]).reshaped(b, h, p + 1, q)
        return x[0..., 0..., 1..., 0...].reshaped(b, h, q, p)
    }

    func callAsFunction(_ hs: MLXArray, posEmb: MLXArray, mask: MLXArray, cache: EncoderCache) -> MLXArray {
        let (b, t) = (hs.dim(0), hs.dim(1))
        let q = qProj(hs).reshaped(b, t, heads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(hs).reshaped(b, t, heads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(hs).reshaped(b, t, heads, headDim).transposed(0, 2, 1, 3)

        let kAll = concatenated([cache.keys[layerIdx], k], axis: 2)
        let vAll = concatenated([cache.values[layerIdx], v], axis: 2)
        cache.keys[layerIdx] = lastRows(kAll, axis: 2, count: hist)
        cache.values[layerIdx] = lastRows(vAll, axis: 2, count: hist)
        let totalK = kAll.dim(2)

        let qU = q + biasU[.newAxis, 0..., .newAxis, 0...]
        let qV = q + biasV[.newAxis, 0..., .newAxis, 0...]
        let relK = relKProj(posEmb).reshaped(b, -1, heads, headDim)
        var bd = matmul(qV, relK.transposed(0, 2, 3, 1))
        bd = RelPosAttention.relShift(bd)[.ellipsis, ..<totalK] * scaling
        let ac = matmul(qU, kAll.transposed(0, 1, 3, 2)) * scaling
        var scores = ac + bd
        scores = which(mask, scores, MLXArray(Float(-1e9)).asType(scores.dtype))
        let w = softmax(scores.asType(.float32), axis: -1).asType(q.dtype)
        let out = matmul(w, vAll).transposed(0, 2, 1, 3).reshaped(b, t, -1)
        return oProj(out)
    }
}

final class ConvModule: Module {
    let cacheKey: String, leftPad: Int, groups: Int
    @ParameterInfo(key: "pointwise_conv1_weight") var pw1: MLXArray
    @ParameterInfo(key: "pointwise_conv1_bias") var pw1b: MLXArray?
    @ParameterInfo(key: "depthwise_conv_weight") var dw: MLXArray
    @ParameterInfo(key: "depthwise_conv_bias") var dwb: MLXArray?
    @ModuleInfo var norm: LayerNorm
    @ParameterInfo(key: "pointwise_conv2_weight") var pw2: MLXArray
    @ParameterInfo(key: "pointwise_conv2_bias") var pw2b: MLXArray?

    init(_ cfg: EncoderConfig, _ idx: Int) {
        let c = cfg.hiddenSize, k = cfg.convKernelSize
        cacheKey = "conv.\(idx)"; leftPad = k - 1; groups = c
        _pw1.wrappedValue = MLXArray.zeros([2 * c, 1, c])
        _pw1b.wrappedValue = cfg.convolutionBias ? MLXArray.zeros([2 * c]) : nil
        _dw.wrappedValue = MLXArray.zeros([c, k, 1])
        _dwb.wrappedValue = cfg.convolutionBias ? MLXArray.zeros([c]) : nil
        _norm.wrappedValue = LayerNorm(dimensions: c)
        _pw2.wrappedValue = MLXArray.zeros([c, 1, c])
        _pw2b.wrappedValue = cfg.convolutionBias ? MLXArray.zeros([c]) : nil
    }

    func callAsFunction(_ x: MLXArray, _ cache: EncoderCache) -> MLXArray {
        var h = matmul(x, pw1[0..., 0, 0...].T)
        if let pw1b { h = h + pw1b }
        let (a, g) = split(h, axis: -1)
        h = a * sigmoid(g)
        let p = concatenated([cache.conv[cacheKey]!, h], axis: 1)
        if leftPad > 0 { cache.conv[cacheKey] = lastRows(p, axis: 1, count: leftPad) }
        h = conv1d(p, dw, stride: 1, groups: groups)
        if let dwb { h = h + dwb }
        h = silu(norm(h))
        h = matmul(h, pw2[0..., 0, 0...].T)
        if let pw2b { h = h + pw2b }
        return h
    }
}

final class ConformerBlock: Module {
    @ModuleInfo(key: "feed_forward1") var ff1: FeedForward
    @ModuleInfo(key: "self_attn") var attn: RelPosAttention
    @ModuleInfo var conv: ConvModule
    @ModuleInfo(key: "feed_forward2") var ff2: FeedForward
    @ModuleInfo(key: "norm_feed_forward1") var nFF1: LayerNorm
    @ModuleInfo(key: "norm_self_att") var nAtt: LayerNorm
    @ModuleInfo(key: "norm_conv") var nConv: LayerNorm
    @ModuleInfo(key: "norm_feed_forward2") var nFF2: LayerNorm
    @ModuleInfo(key: "norm_out") var nOut: LayerNorm

    init(_ cfg: EncoderConfig, _ idx: Int) {
        let h = cfg.hiddenSize
        _ff1.wrappedValue = FeedForward(cfg)
        _attn.wrappedValue = RelPosAttention(cfg, idx)
        _conv.wrappedValue = ConvModule(cfg, idx)
        _ff2.wrappedValue = FeedForward(cfg)
        _nFF1.wrappedValue = LayerNorm(dimensions: h)
        _nAtt.wrappedValue = LayerNorm(dimensions: h)
        _nConv.wrappedValue = LayerNorm(dimensions: h)
        _nFF2.wrappedValue = LayerNorm(dimensions: h)
        _nOut.wrappedValue = LayerNorm(dimensions: h)
    }

    func callAsFunction(_ xIn: MLXArray, posEmb: MLXArray, mask: MLXArray, cache: EncoderCache) -> MLXArray {
        var x = xIn
        x = x + 0.5 * ff1(nFF1(x))
        x = x + attn(nAtt(x), posEmb: posEmb, mask: mask, cache: cache)
        x = x + conv(nConv(x), cache)
        x = x + 0.5 * ff2(nFF2(x))
        return nOut(x)
    }
}

/// Streaming Nemotron-3.5-ASR-0.6B FastConformer encoder (NemotronFastConformerMLX).
public final class FastConformer: Module {
    let cfg: EncoderConfig
    let inputScale: Float
    let subsampling: Subsampling
    let layers: [ConformerBlock]
    private let _invFreq: MLXArray
    private var _posCache: [Int: MLXArray] = [:]

    init(_ cfg: EncoderConfig) {
        self.cfg = cfg
        inputScale = cfg.scaleInput ? sqrt(Float(cfg.hiddenSize)) : 1
        subsampling = Subsampling(cfg)
        layers = (0..<cfg.numLayers).map { ConformerBlock(cfg, $0) }
        let half = stride(from: 0, to: cfg.hiddenSize, by: 2).map {
            Float(1.0 / pow(10000.0, Double($0) / Double(cfg.hiddenSize)))
        }
        _invFreq = MLXArray(half)
    }

    func positions(_ len: Int) -> MLXArray {
        if let p = _posCache[len] { return p }
        let ids = MLXArray(stride(from: len - 1, to: -len, by: -1).map { Float($0) })
        let freqs = ids[0..., .newAxis] * _invFreq[.newAxis, 0...]
        let pe = stacked([sin(freqs), cos(freqs)], axis: -1).reshaped(1, 2 * len - 1, cfg.hiddenSize)
        eval(pe)
        _posCache[len] = pe
        return pe
    }

    func mask(seen: Int, chunk: Int, lookahead: Int) -> MLXArray {
        let hist = cfg.historyFrames, totalK = hist + chunk, att = lookahead + 1
        var m = [Bool](repeating: false, count: chunk * totalK)
        for qi in 0..<chunk {
            let qPos = seen + qi
            for c in 0..<totalK {
                let kPos = seen - hist + c
                let diff = qPos / att - kPos / att
                m[qi * totalK + c] = kPos >= 0 && diff >= 0 && diff <= hist / att
            }
        }
        return MLXArray(m, [1, 1, chunk, totalK])
    }

    /// Sequential per-chunk masks laid out for `chunks` consecutive chunks of `chunkLen` frames in one pass.
    func multiChunkMask(seen: Int, chunks: Int, chunkLen: Int, lookahead: Int) -> MLXArray {
        let hist = cfg.historyFrames, t = chunks * chunkLen, totalK = hist + t, att = lookahead + 1
        var m = [Bool](repeating: false, count: t * totalK)
        for qi in 0..<t {
            let qPos = seen + qi, chunkSeen = seen + (qi / chunkLen) * chunkLen
            for c in 0..<totalK {
                let kPos = seen - hist + c
                let diff = qPos / att - kPos / att
                m[qi * totalK + c] = kPos >= chunkSeen - hist && kPos < chunkSeen + chunkLen && kPos >= 0
                    && diff >= 0 && diff <= hist / att
            }
        }
        return MLXArray(m, [1, 1, t, totalK])
    }

    /// `chunks` consecutive mel chunks concatenated -> [1, chunks * chunkLen, 1024] in one forward pass.
    func encodeChunks(_ mel: MLXArray, cache: EncoderCache, isFirst: Bool, lookahead: Int, chunks: Int, chunkLen: Int)
        -> MLXArray
    {
        var x = subsampling(mel, cache, isFirst: isFirst)
        if inputScale != 1 { x = x * inputScale }
        let t = x.dim(1)
        precondition(t == chunks * chunkLen, "encoder frames \(t) != \(chunks) x \(chunkLen)")
        let m = multiChunkMask(seen: cache.seenFrames, chunks: chunks, chunkLen: chunkLen, lookahead: lookahead)
        let pe = positions(cfg.historyFrames + t)
        for l in layers { x = l(x, posEmb: pe, mask: m, cache: cache) }
        cache.seenFrames += t
        return x
    }

    func initCache() -> EncoderCache {
        let hist = cfg.historyFrames
        let kv = { (0..<self.cfg.numLayers).map { _ in MLXArray.zeros([1, self.cfg.numHeads, hist, self.cfg.headDim]) } }
        var conv: [String: MLXArray] = [:]
        var freq = cfg.numMelBins
        for c in [subsampling.convIn] + subsampling.layers.map({ $0.depthwise }) {
            let fPad = freq + c.freqPad.0 + c.freqPad.1
            conv[c.cacheKey] = MLXArray.zeros([1, c.leftPad, fPad, c.inChannels])
            freq = (fPad - c.kernel) / c.stride + 1
        }
        for i in 0..<cfg.numLayers { conv["conv.\(i)"] = MLXArray.zeros([1, cfg.convKernelSize - 1, cfg.hiddenSize]) }
        return EncoderCache(keys: kv(), values: kv(), conv: conv, seenFrames: 0)
    }

    /// [1, T_mel, 128] -> [1, T_enc, 1024]; updates `cache`.
    func encodeChunk(_ mel: MLXArray, cache: EncoderCache, isFirst: Bool, lookahead: Int) -> MLXArray {
        var x = subsampling(mel, cache, isFirst: isFirst)
        if inputScale != 1 { x = x * inputScale }
        let chunk = x.dim(1)
        let m = mask(seen: cache.seenFrames, chunk: chunk, lookahead: lookahead)
        let pe = positions(cfg.historyFrames + chunk)
        for l in layers { x = l(x, posEmb: pe, mask: m, cache: cache) }
        cache.seenFrames += chunk
        return x
    }
}
