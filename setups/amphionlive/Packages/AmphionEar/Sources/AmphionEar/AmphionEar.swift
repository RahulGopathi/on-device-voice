import Foundation
import MLX
import MLXNN

/// Output for one 80 ms input block (perception.py PerceptionFrameResult).
public struct EarFrame {
    /// [1024] float32, or nil while buffering.
    public let encoderFrame: MLXArray?
    /// Index of the emitted encoder frame in this session, -1 if none.
    public let frameIndex: Int
    public let blockRMS: Float
    public let isListeningSpeech: Bool
    public let isTalkingOverSpeech: Bool
    /// Wall time of the whole step (includes GPU eval when a chunk ran).
    public let ms: Double
    public let melMs: Double
    public let conformerMs: Double
}

/// Per-conversation streaming audio buffer, encoder cache and emitted-frame queue (PerceptionSession).
public final class EarSession {
    var cache: EncoderCache
    var audio: [Float]
    var audioBase: Int
    var melUsed: Int
    var ready: [MLXArray] = []
    public private(set) var emittedFrameCount = 0

    init(cache: EncoderCache, audio: [Float], audioBase: Int, melUsed: Int) {
        self.cache = cache; self.audio = audio; self.audioBase = audioBase; self.melUsed = melUsed
    }

    var totalSamples: Int { audioBase + audio.count }

    fileprivate func takeFrameIndex() -> Int {
        defer { emittedFrameCount += 1 }
        return emittedFrameCount
    }

    fileprivate func popFrame() -> (MLXArray, Int)? {
        guard !ready.isEmpty else { return nil }
        let f = ready.removeFirst()
        defer { emittedFrameCount += 1 }
        return (f, emittedFrameCount)
    }
}

/// Streaming Stage 0 Perception of AmphionLive-1.0 (perception.py MLXPerceptionStage), [56, 1] context,
/// 76-frame silence prime, user_frame_lag 1.
public final class AmphionEar {
    public static let frameSamples = 1280
    public static let sampleRate = 16000
    public static let listeningRMSThreshold = 0.01
    public static let talkingOverRMSThreshold = 0.02
    static let melOverlapFrames = 4

    public let encoderPrimeFrames: Int
    public let userFrameLag: Int
    public let numLookaheadTokens: Int
    public let quantizeBits: Int?
    public let config: EncoderConfig

    let encoder: FastConformer
    let mel: MelExtractor
    let chunkEncoderFrames: Int
    let firstMelFrames: Int
    let subsequentMelFrames: Int
    private var prime: EarSession?

    /// `bundleDir` = AmphionLive MLX bundle root (reads `amphionlive.json` and `encoder/`).
    public convenience init(bundleDir: URL, quantizeBits: Int? = 8) throws {
        var lag = 1, primeFrames = 76, lookahead = 1
        let man = bundleDir.appendingPathComponent("amphionlive.json")
        if let d = try? Data(contentsOf: man), let raw = try JSONSerialization.jsonObject(with: d) as? [String: Any] {
            lag = (raw["user_frame_lag"] as? NSNumber)?.intValue ?? 1
            primeFrames = (raw["encoder_prime_frames"] as? NSNumber)?.intValue ?? 76
            if let att = raw["att_context_size"] as? [NSNumber], att.count == 2 { lookahead = att[1].intValue }
        }
        try self.init(
            encoderDir: bundleDir.appendingPathComponent("encoder"), encoderPrimeFrames: primeFrames,
            userFrameLag: lag, numLookaheadTokens: lookahead, quantizeBits: quantizeBits)
    }

    /// `weightsFile` overrides `encoder/encoder_mlx.safetensors` (e.g. a file written by `saveWeights`).
    public init(
        encoderDir: URL, encoderPrimeFrames: Int = 76, userFrameLag: Int = 1, numLookaheadTokens: Int = 1,
        quantizeBits: Int? = 8, quantizeGroupSize: Int = 64, weightsFile: URL? = nil
    ) throws {
        config = try EncoderConfig(encoderDir: encoderDir)
        encoder = FastConformer(config)
        let file = weightsFile ?? encoderDir.appendingPathComponent("encoder_mlx.safetensors")
        guard FileManager.default.fileExists(atPath: file.path) else { throw EarError.badFile("missing \(file.path)") }
        do {
            let w = try loadArrays(url: file)
            let preQuantized = w.keys.contains { $0.hasSuffix(".scales") }
            if preQuantized {
                quantize(model: encoder) { path, _ in
                    guard let s = w["\(path).scales"], let q = w["\(path).weight"] else { return nil }
                    let bits = q.dim(-1) * 32 / (s.dim(-1) * quantizeGroupSize)
                    return (quantizeGroupSize, bits)
                }
            }
            try encoder.update(parameters: ModuleParameters.unflattened(w), verify: .all)
            eval(encoder)
            if !preQuantized, let b = quantizeBits, b == 4 || b == 8 {
                quantize(model: encoder, groupSize: quantizeGroupSize, bits: b)
                eval(encoder)
            }
        }
        Memory.clearCache()
        self.quantizeBits = quantizeBits
        mel = try MelExtractor(encoderDir: encoderDir)
        self.encoderPrimeFrames = encoderPrimeFrames
        self.userFrameLag = userFrameLag
        self.numLookaheadTokens = numLookaheadTokens
        chunkEncoderFrames = numLookaheadTokens + 1
        firstMelFrames = 1 + config.subsamplingFactor * numLookaheadTokens
        subsequentMelFrames = config.subsamplingFactor * chunkEncoderFrames
        prime = try buildSilencePrime(encoderPrimeFrames)
    }

    /// Writes the loaded (quantized) encoder weights; pass the file back as `weightsFile` to skip fp32 loading.
    public func saveWeights(to url: URL) throws {
        let flat = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened())
        try save(arrays: flat, url: url)
    }

    private func buildSilencePrime(_ frames: Int) throws -> EarSession? {
        guard frames > 0 else { return nil }
        guard frames % chunkEncoderFrames == 0 else {
            throw EarError.badInput("encoder_prime_frames must be a multiple of chunk_encoder_frames")
        }
        let s = EarSession(
            cache: encoder.initCache(), audio: [Float](repeating: 0, count: frames * Self.frameSamples), audioBase: 0,
            melUsed: 0)
        var produced = 0, melMs = 0.0, encMs = 0.0
        while hasReadyChunk(s) {
            let enc = runChunk(s, melMs: &melMs, encMs: &encMs)
            eval([enc] + s.cache.allArrays)
            produced += enc.dim(1)
        }
        guard produced == frames else { throw EarError.badInput("silence prime expected \(frames) frames, got \(produced)") }
        return s
    }

    public func newSession() -> EarSession {
        let lag = [Float](repeating: 0, count: userFrameLag * Self.frameSamples)
        if let p = prime {
            return EarSession(cache: p.cache.clone(), audio: p.audio + lag, audioBase: p.audioBase, melUsed: p.melUsed)
        }
        return EarSession(cache: encoder.initCache(), audio: lag, audioBase: 0, melUsed: 0)
    }

    private func requiredSamples(melEnd: Int) -> Int { (melEnd - 1) * mel.hop + mel.halfWindow }

    private func hasReadyChunk(_ s: EarSession) -> Bool {
        let chunk = s.melUsed == 0 ? firstMelFrames : subsequentMelFrames
        return s.totalSamples >= requiredSamples(melEnd: s.melUsed + chunk)
    }

    /// Next mel chunk [nMel * numMels] for the encoder; advances the session's mel/audio state.
    private func prepareChunk(_ s: EarSession, melMs: inout Double) -> (feats: [Float], nMel: Int, isFirst: Bool) {
        let isFirst = s.melUsed == 0
        let melEnd = s.melUsed + (isFirst ? firstMelFrames : subsequentMelFrames)
        let req = requiredSamples(melEnd: melEnd)
        let segStart = max(0, (s.melUsed - Self.melOverlapFrames) * mel.hop)
        let segFirstMel = segStart / mel.hop
        let t0 = now()
        let feats = mel.extract(
            s.audio[(segStart - s.audioBase)..<(req - s.audioBase)], frameStart: s.melUsed - segFirstMel,
            frameEnd: melEnd - segFirstMel)
        melMs += now() - t0
        let nMel = feats.count / mel.numMels
        precondition(nMel == melEnd - s.melUsed, "mel frames \(nMel) != \(melEnd - s.melUsed)")

        s.melUsed = melEnd
        let keepFrom = max(0, (s.melUsed - Self.melOverlapFrames) * mel.hop)
        let drop = keepFrom - s.audioBase
        if drop > 0 {
            s.audio.removeFirst(drop)
            s.audioBase += drop
        }
        return (feats, nMel, isFirst)
    }

    /// One mel chunk -> encoder chunk [1, T_enc, 1024] (not evaluated); advances the session.
    private func runChunk(_ s: EarSession, melMs: inout Double, encMs: inout Double) -> MLXArray {
        let (feats, nMel, isFirst) = prepareChunk(s, melMs: &melMs)
        let t1 = now()
        let enc = encoder.encodeChunk(
            MLXArray(feats, [1, nMel, mel.numMels]), cache: s.cache, isFirst: isFirst, lookahead: numLookaheadTokens)
        encMs += now() - t1
        return enc
    }

    /// Process one 80 ms block of 16 kHz mono float PCM (exactly 1280 samples).
    public func step(_ s: EarSession, pcm: [Float]) -> EarFrame {
        precondition(pcm.count == Self.frameSamples, "expected \(Self.frameSamples) samples, got \(pcm.count)")
        let t0 = now()
        var acc = 0.0
        for x in pcm { acc += Double(x * x) }
        let rms = sqrtf(Float(acc / Double(pcm.count)))
        let listening = Double(rms) >= Self.listeningRMSThreshold
        let talkingOver = Double(rms) >= Self.talkingOverRMSThreshold

        s.audio.append(contentsOf: pcm)
        var melMs = 0.0, encMs = 0.0
        while hasReadyChunk(s) {
            let enc = runChunk(s, melMs: &melMs, encMs: &encMs)
            let t = now()
            eval(enc)
            encMs += now() - t
            for i in 0..<enc.dim(1) { s.ready.append(enc[0, i]) }
        }
        let popped = s.popFrame()
        return EarFrame(
            encoderFrame: popped?.0, frameIndex: popped?.1 ?? -1, blockRMS: rms, isListeningSpeech: listening,
            isTalkingOverSpeech: talkingOver, ms: now() - t0, melMs: melMs, conformerMs: encMs)
    }
}

extension AmphionEar {
    /// Same results and session state as calling `step` once per block, with every encoder chunk that becomes ready
    /// within `pcms` run in one forward pass. Per-frame `ms` / `conformerMs` are the batch totals divided by N.
    public func stepMany(_ s: EarSession, pcms: [[Float]]) -> [EarFrame] {
        if pcms.count == 1 { return [step(s, pcm: pcms[0])] }
        enum Slot { case have(MLXArray), pending(Int) }
        let t0 = now()
        var queue: [Slot] = s.ready.map { .have($0) }
        var feats: [Float] = [], nMelTotal = 0, chunks = 0, batchFirst = false
        var pops: [(slot: Slot?, index: Int)] = [], info: [(Float, Bool, Bool, Double)] = []
        for pcm in pcms {
            precondition(pcm.count == Self.frameSamples, "expected \(Self.frameSamples) samples, got \(pcm.count)")
            var acc = 0.0
            for x in pcm { acc += Double(x * x) }
            let rms = sqrtf(Float(acc / Double(pcm.count)))
            s.audio.append(contentsOf: pcm)
            var melMs = 0.0
            while hasReadyChunk(s) {
                let c = prepareChunk(s, melMs: &melMs)
                if chunks == 0 { batchFirst = c.isFirst } else { precondition(!c.isFirst) }
                feats += c.feats
                nMelTotal += c.nMel
                for j in 0..<chunkEncoderFrames { queue.append(.pending(chunks * chunkEncoderFrames + j)) }
                chunks += 1
            }
            if queue.isEmpty { pops.append((nil, -1)) } else { pops.append((queue.removeFirst(), s.takeFrameIndex())) }
            info.append((rms, Double(rms) >= Self.listeningRMSThreshold, Double(rms) >= Self.talkingOverRMSThreshold, melMs))
        }
        var enc: MLXArray? = nil, encMs = 0.0
        if chunks > 0 {
            let t1 = now()
            let e = encoder.encodeChunks(
                MLXArray(feats, [1, nMelTotal, mel.numMels]), cache: s.cache, isFirst: batchFirst,
                lookahead: numLookaheadTokens, chunks: chunks, chunkLen: chunkEncoderFrames)
            eval(e)
            encMs = now() - t1
            enc = e
        }
        func resolve(_ sl: Slot) -> MLXArray {
            switch sl {
            case .have(let a): return a
            case .pending(let j): return enc![0, j]
            }
        }
        s.ready = queue.map(resolve)
        let n = Double(pcms.count), ms = (now() - t0) / n
        return zip(pops, info).map { p, i in
            EarFrame(
                encoderFrame: p.slot.map(resolve), frameIndex: p.index, blockRMS: i.0, isListeningSpeech: i.1,
                isTalkingOverSpeech: i.2, ms: ms, melMs: i.3, conformerMs: encMs / n)
        }
    }

    /// Max abs difference of two sessions' caches, or nil if their structure, audio buffer or queue differ.
    public func debugStateDifference(_ a: EarSession, _ b: EarSession) -> Float? {
        guard a.audio == b.audio, a.audioBase == b.audioBase, a.melUsed == b.melUsed,
            a.emittedFrameCount == b.emittedFrameCount, a.ready.count == b.ready.count,
            var worst = a.cache.maxDifference(b.cache)
        else { return nil }
        for (x, y) in zip(a.ready, b.ready) { worst = max(worst, abs(x - y).max().item(Float.self)) }
        return worst
    }
}

@inline(__always) func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
