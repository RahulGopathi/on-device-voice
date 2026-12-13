import Foundation
import MLX
import MLXNN

/// Port of mlx_lm/models/qwen3.py driven by input embeddings, plus mlx-lm's KVCache (256-step growth).
struct Qwen3Config: Decodable {
    let hiddenSize: Int
    let numHiddenLayers: Int
    let intermediateSize: Int
    let numAttentionHeads: Int
    let rmsNormEps: Float
    let vocabSize: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let tieWordEmbeddings: Bool
    let ropeTheta: Float
    let quantization: Quant?

    struct Quant: Decodable { let groupSize: Int; let bits: Int; let mode: String? }
    struct RopeParams: Decodable { let ropeTheta: Float?; let ropeType: String? }

    enum CodingKeys: String, CodingKey {
        case hiddenSize, numHiddenLayers, intermediateSize, numAttentionHeads, rmsNormEps, vocabSize
        case numKeyValueHeads, headDim, tieWordEmbeddings, ropeTheta, ropeParameters, ropeScaling, quantization
    }

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        tieWordEmbeddings = try c.decode(Bool.self, forKey: .tieWordEmbeddings)
        quantization = try c.decodeIfPresent(Quant.self, forKey: .quantization)
        let rp = try c.decodeIfPresent(RopeParams.self, forKey: .ropeParameters)
        if let t = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) {
            ropeTheta = t
        } else if let t = rp?.ropeTheta {
            ropeTheta = t
        } else {
            throw BrainError.invalid("config.json rope_theta")
        }
        if let rt = rp?.ropeType, rt != "default" { throw BrainError.invalid("rope_type \(rt) not ported") }
        if c.contains(.ropeScaling), (try? c.decodeNil(forKey: .ropeScaling)) == false {
            let s = try? c.decode(RopeParams.self, forKey: .ropeScaling)
            if let rt = s?.ropeType, rt != "default" { throw BrainError.invalid("rope_scaling \(rt) not ported") }
        }
    }
}

final class KVCache {
    var keys: MLXArray?
    var values: MLXArray?
    var offset = 0
    let step = 256

    func truncate(to n: Int) { offset = min(offset, n) }

    func updateAndFetch(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        let prev = offset
        if keys == nil || prev + k.dim(2) > keys!.dim(2) {
            let nSteps = (step + k.dim(2) - 1) / step
            let newK = MLXArray.zeros([k.dim(0), k.dim(1), nSteps * step, k.dim(3)], dtype: k.dtype)
            let newV = MLXArray.zeros([v.dim(0), v.dim(1), nSteps * step, v.dim(3)], dtype: v.dtype)
            if var ck = keys, var cv = values {
                if prev % step != 0 {
                    ck = ck[.ellipsis, ..<prev, 0...]
                    cv = cv[.ellipsis, ..<prev, 0...]
                }
                keys = concatenated([ck, newK], axis: 2)
                values = concatenated([cv, newV], axis: 2)
            } else {
                keys = newK
                values = newV
            }
        }
        offset += k.dim(2)
        keys![.ellipsis, prev ..< offset, 0...] = k
        values![.ellipsis, prev ..< offset, 0...] = v
        if offset < keys!.dim(2) {
            return (keys![.ellipsis, ..<offset, 0...], values![.ellipsis, ..<offset, 0...])
        }
        return (keys!, values!)
    }
}

/// With `exact`, a 2-8 row quantized product runs the per-row-exact kernel (QmvRows.swift).
func lin(_ l: Linear, _ x: MLXArray, _ exact: Bool) -> MLXArray {
    if exact, let q = l as? QuantizedLinear, q.mode == .affine, let b = q.biases, q.bias == nil {
        let rows = x.size / x.dim(-1)
        if qmvRowsSupported(rows: rows, k: x.dim(-1), n: q.scales.dim(0), bits: q.bits, groupSize: q.groupSize) {
            return qmvRows(x, q.weight, scales: q.scales, biases: b, groupSize: q.groupSize, bits: q.bits)
        }
    }
    return l(x)
}

final class Qwen3Attention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let scale: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let rope: RoPE

    init(_ a: Qwen3Config) {
        nHeads = a.numAttentionHeads
        nKVHeads = a.numKeyValueHeads
        scale = pow(Float(a.headDim), -0.5)
        _qProj.wrappedValue = Linear(a.hiddenSize, nHeads * a.headDim, bias: false)
        _kProj.wrappedValue = Linear(a.hiddenSize, nKVHeads * a.headDim, bias: false)
        _vProj.wrappedValue = Linear(a.hiddenSize, nKVHeads * a.headDim, bias: false)
        _oProj.wrappedValue = Linear(nHeads * a.headDim, a.hiddenSize, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: a.headDim, eps: a.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: a.headDim, eps: a.rmsNormEps)
        rope = RoPE(dimensions: a.headDim, traditional: false, base: a.ropeTheta, scale: 1.0)
    }

    func callAsFunction(_ x: MLXArray, causal: Bool, cache: KVCache, exact: Bool) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q = qNorm(lin(qProj, x, exact).reshaped(B, L, nHeads, -1)).transposed(0, 2, 1, 3)
        var k = kNorm(lin(kProj, x, exact).reshaped(B, L, nKVHeads, -1)).transposed(0, 2, 1, 3)
        let v = lin(vProj, x, exact).reshaped(B, L, nKVHeads, -1).transposed(0, 2, 1, 3)
        q = rope(q, offset: cache.offset)
        k = rope(k, offset: cache.offset)
        let (ks, vs) = cache.updateAndFetch(k, v)
        let o = MLXFast.scaledDotProductAttention(
            queries: q, keys: ks, values: vs, scale: scale, mask: causal ? .causal : .none)
        return lin(oProj, o.transposed(0, 2, 1, 3).reshaped(B, L, -1), exact)
    }
}

final class Qwen3MLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(_ d: Int, _ h: Int) {
        _gate.wrappedValue = Linear(d, h, bias: false)
        _down.wrappedValue = Linear(h, d, bias: false)
        _up.wrappedValue = Linear(d, h, bias: false)
    }

    func callAsFunction(_ x: MLXArray, exact: Bool) -> MLXArray {
        lin(down, silu(lin(gate, x, exact)) * lin(up, x, exact), exact)
    }
}

final class Qwen3Block: Module {
    @ModuleInfo(key: "self_attn") var attn: Qwen3Attention
    @ModuleInfo(key: "mlp") var mlp: Qwen3MLP
    @ModuleInfo(key: "input_layernorm") var inNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm

    init(_ a: Qwen3Config) {
        _attn.wrappedValue = Qwen3Attention(a)
        _mlp.wrappedValue = Qwen3MLP(a.hiddenSize, a.intermediateSize)
        _inNorm.wrappedValue = RMSNorm(dimensions: a.hiddenSize, eps: a.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: a.hiddenSize, eps: a.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, causal: Bool, cache: KVCache, exact: Bool) -> MLXArray {
        let h = x + attn(inNorm(x), causal: causal, cache: cache, exact: exact)
        return h + mlp(postNorm(h), exact: exact)
    }
}

final class Qwen3Inner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen3Block]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ a: Qwen3Config) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: a.vocabSize, dimensions: a.hiddenSize)
        _layers.wrappedValue = (0..<a.numHiddenLayers).map { _ in Qwen3Block(a) }
        _norm.wrappedValue = RMSNorm(dimensions: a.hiddenSize, eps: a.rmsNormEps)
    }

    func callAsFunction(embeddings: MLXArray, cache: [KVCache], exactRows: Bool = false) -> MLXArray {
        var h = embeddings
        let causal = h.dim(1) > 1
        for (l, c) in zip(layers, cache) { h = l(h, causal: causal, cache: c, exact: exactRows) }
        return norm(h)
    }
}

final class Qwen3LM: Module {
    let config: Qwen3Config
    @ModuleInfo(key: "model") var model: Qwen3Inner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ a: Qwen3Config) {
        config = a
        _model.wrappedValue = Qwen3Inner(a)
        if !a.tieWordEmbeddings { _lmHead.wrappedValue = Linear(a.hiddenSize, a.vocabSize, bias: false) }
    }

    func makeCache() -> [KVCache] { (0..<config.numHiddenLayers).map { _ in KVCache() } }

    func embed(_ ids: [Int]) -> MLXArray {
        model.embedTokens(MLXArray(ids.map { Int32($0) }).reshaped(1, ids.count))
    }

    func logits(_ h: MLXArray, exactRows: Bool = false) -> MLXArray {
        if let lmHead { return lin(lmHead, h, exactRows) }
        if exactRows, let e = model.embedTokens as? QuantizedEmbedding, e.mode == .affine, let b = e.biases {
            let rows = h.size / h.dim(-1)
            if qmvRowsSupported(rows: rows, k: h.dim(-1), n: e.scales.dim(0), bits: e.bits, groupSize: e.groupSize) {
                return qmvRows(h, e.weight, scales: e.scales, biases: b, groupSize: e.groupSize, bits: e.bits)
            }
        }
        return model.embedTokens.asLinear(h)
    }

    static func load(directory: URL) throws -> Qwen3LM {
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        let cfg = try dec.decode(Qwen3Config.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let lm = Qwen3LM(cfg)
        var files: [URL] = []
        let idx = directory.appendingPathComponent("model.safetensors.index.json")
        if let d = try? Data(contentsOf: idx),
           let j = try JSONSerialization.jsonObject(with: d) as? [String: Any],
           let wm = j["weight_map"] as? [String: String] {
            files = Set(wm.values).sorted().map { directory.appendingPathComponent($0) }
        } else {
            files = [directory.appendingPathComponent("model.safetensors")]
        }
        var weights: [String: MLXArray] = [:]
        for f in files { weights.merge(try loadArrays(url: f)) { $1 } }
        if cfg.tieWordEmbeddings { weights.removeValue(forKey: "lm_head.weight") }
        if let q = cfg.quantization {
            let mode: QuantizationMode = (q.mode ?? "affine") == "affine" ? .affine : .affine
            if let m = q.mode, m != "affine" { throw BrainError.invalid("quantization mode \(m) not ported") }
            quantize(model: lm, groupSize: q.groupSize, bits: q.bits, mode: mode) { path, _ in
                weights["\(path).scales"] != nil
            }
        }
        try lm.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(lm)
        return lm
    }
}
