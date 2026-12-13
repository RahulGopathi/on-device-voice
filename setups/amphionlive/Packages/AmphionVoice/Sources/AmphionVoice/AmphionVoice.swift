import Foundation
@preconcurrency import MLX
@preconcurrency import MLXAudioCore
import MLXNN
import MLXRandom

// Port of talker.py MlxAudioTalkerBackend (Qwen3-TTS path), output fixed at the model's 24 kHz.

public struct TalkerFrameInput {
    public var frameIndex: Int
    public var eos: Bool
    public var replyId: Int?
    public var replyStarted: Bool
    public var replyForced: Bool
    public var speechDelayFrames: Int
    public var replyTokenId: Int?
    public var replyTextDelta: String
    public var replyText: String
    public var replyFinished: Bool
    public var replyDoneReason: String?
    public var previousReplyFinished: Bool
    public var previousReplyId: Int?
    public var previousReplyText: String
    public var previousReplyDoneReason: String?
    public var yieldFired: Bool
    public var yieldProb: Float

    public init(
        frameIndex: Int, eos: Bool = false, replyId: Int? = nil, replyStarted: Bool = false, replyForced: Bool = false,
        speechDelayFrames: Int = 1, replyTokenId: Int? = nil, replyTextDelta: String = "", replyText: String = "",
        replyFinished: Bool = false, replyDoneReason: String? = nil, previousReplyFinished: Bool = false,
        previousReplyId: Int? = nil, previousReplyText: String = "", previousReplyDoneReason: String? = nil,
        yieldFired: Bool = false, yieldProb: Float = 0
    ) {
        self.frameIndex = frameIndex; self.eos = eos; self.replyId = replyId; self.replyStarted = replyStarted
        self.replyForced = replyForced; self.speechDelayFrames = speechDelayFrames; self.replyTokenId = replyTokenId
        self.replyTextDelta = replyTextDelta; self.replyText = replyText; self.replyFinished = replyFinished
        self.replyDoneReason = replyDoneReason; self.previousReplyFinished = previousReplyFinished
        self.previousReplyId = previousReplyId; self.previousReplyText = previousReplyText
        self.previousReplyDoneReason = previousReplyDoneReason; self.yieldFired = yieldFired; self.yieldProb = yieldProb
    }
}

public struct TalkerStepOutput {
    /// 24 kHz mono, this frame's new audio.
    public var pcm: [Float] = []
    public var replyDoneReason: String?
    public var ms: Double = 0
    public var llmMs: Double = 0
    public var vocoderMs: Double = 0
}

public struct VoiceSampling: Sendable {
    public var temperature: Float = 0.7
    public var topK: Int = 50
    public var topP: Float = 0.9
    public var repetitionPenalty: Float = 1.05
    public init() {}
}

public enum VoiceTrace {
    case clauseStart(frame: Int, replyId: Int, clause: String, spoken: String, tokenIds: [Int], maxSteps: Int)
    case clauseEnd(frame: Int, replyId: Int, steps: Int, eos: Bool, codes0: [Int])
}

let framesPerPatch = 2
let qwen3StepsPerPatch = 2
let qwen3MaxClauseSteps = 160
let defaultMaxPatches = 500
let replyGapMs = 200

final class Qwen3Turn {
    let replyId: Int
    var nextPatchFrame: Int
    let voice: String
    var text = ""
    var textFinished = false
    var consumedChars = 0
    var clauseQueue: [String] = []
    var clauseActive = false
    var clauseDone = false
    var isDone = false
    var cache: [any KVCache] = []
    var codeCache: [any KVCache] = []
    var nextInputEmbeds: MLXArray?
    var ttsPadEmbed: MLXArray?
    var generatedTokenIds: [Int] = []
    var pendingCodes: [MLXArray] = []
    var clauseStepCount = 0
    var clauseMaxSteps = qwen3MaxClauseSteps
    var patchCount = 0
    var needsReplyGap = false
    var traceEnded = true
    var aheadIters = 0
    var aheadBroke = false
    var rngBeforeAhead: MLXArray?

    init(replyId: Int, nextPatchFrame: Int, voice: String, text: String = "", textFinished: Bool = false,
         needsReplyGap: Bool = false) {
        self.replyId = replyId; self.nextPatchFrame = nextPatchFrame; self.voice = voice; self.text = text
        self.textFinished = textFinished; self.needsReplyGap = needsReplyGap
    }
}

struct QueuedReply {
    let replyId: Int
    let nextPatchFrame: Int
    var text = ""
    var textFinished = false
}

public final class VoiceSession {
    public let voice: String
    var activeTurn: Qwen3Turn?
    var waitingReplies: [QueuedReply] = []
    init(voice: String) { self.voice = voice }
}

public final class AmphionVoice {
    let model: Qwen3TTSModel
    public let defaultVoice: String
    public let useNumberWords: Bool
    public var sampling = VoiceSampling()
    public var trace: ((VoiceTrace) -> Void)?
    /// Cumulative ms spent building talker/code-predictor graphs vs waiting in eval (profiling).
    public private(set) var graphMs = 0.0, evalMs = 0.0
    public let sampleRate = 24000
    public let speakers: [String]

    private let eosId: Int
    let suppress: MLXArray
    private let replyGapSamples: Int
    private var currentFrame = 0

    /// Per-instance random state, so voice sampling does not share the global MLX key with other models.
    /// Own key (same split sequence as MLXRandom.RandomState) so a dropped run-ahead can be rolled back.
    var rngKey = MLXRandom.key(UInt64(DispatchTime.now().uptimeNanoseconds))
    /// Compute each patch's codec steps on the frame before its patch frame (outputs unchanged; halves peak frame cost).
    public var runAheadEnabled = ProcessInfo.processInfo.environment["AMPHION_NO_RUNAHEAD"] != "1"
    public func seed(_ value: UInt64) { rngKey = MLXRandom.key(value) }
    func nextKey() -> MLXArray {
        let (a, b) = MLXRandom.split(key: rngKey)
        rngKey = a
        return b
    }

    public init(modelDir: URL, defaultVoice: String = "serena", useNumberWords: Bool) throws {
        model = try Qwen3TTSModel.load(modelDir: modelDir)
        guard model.sampleRate == sampleRate else { throw VoiceError.badModel("expected a 24 kHz Qwen3-TTS") }
        self.defaultVoice = defaultVoice
        self.useNumberWords = useNumberWords
        let tc = model.talkerConfig
        eosId = tc.codecEosTokenId
        suppress = MLXArray(((tc.vocabSize - 1024) ..< tc.vocabSize).filter { $0 != tc.codecEosTokenId }.map { Int32($0) })
            .reshaped(1, -1)
        speakers = (tc.spkId ?? [:]).keys.map { $0.lowercased() }.sorted()
        replyGapSamples = max(0, sampleRate * replyGapMs / 1000)
        warmup()
    }

    public func resolveVoice(_ voice: String?) -> String {
        let raw = [voice, defaultVoice, "serena"].compactMap { $0 }.first { !$0.isEmpty } ?? "serena"
        let v = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if speakers.contains(v) { return v }
        if speakers.contains("serena") { return "serena" }
        if speakers.contains("vivian") { return "vivian" }
        return speakers.first ?? v
    }

    public func newSession(voice: String? = nil) -> VoiceSession { VoiceSession(voice: resolveVoice(voice)) }

    private func warmup() {
        let t = Qwen3Turn(replyId: -1, nextPatchFrame: 0, voice: resolveVoice(nil))
        let saved = trace
        trace = nil
        startClause(t, "你好。")
        var out = TalkerStepOutput()
        _ = runPatch(t, &out)
        model.speechTokenizer.decoder.resetStreamingState()
        trace = saved
    }

    // MARK: sampling (mlx-audio Qwen3TTS._sample_token)

    func sample(_ logits: MLXArray, generated: [Int]? = nil, suppress: MLXArray? = nil,
                        repetitionPenalty: Float = 1.0) -> MLXArray {
        Self.sampleToken(logits, sampling, generated: generated, suppress: suppress, repetitionPenalty: repetitionPenalty, key: nextKey())
    }

    static func sampleToken(_ logits: MLXArray, _ s: VoiceSampling, generated: [Int]?, suppress: MLXArray?,
                            repetitionPenalty: Float, key: MLXArray? = nil) -> MLXArray {
        var l = logits[0..., -1, 0...]
        let negInf = MLXArray(-Float.infinity).asType(l.dtype)
        if let suppress { l = putAlong(l, suppress, values: negInf, axis: -1) }
        if let generated, !generated.isEmpty, repetitionPenalty != 1.0 {
            let vocab = l.dim(-1)
            let unique = Array(Set(generated.suffix(64))).filter { $0 < vocab }
            if !unique.isEmpty {
                let ids = MLXArray(unique.map { Int32($0) }).reshaped(1, -1)
                let sel = takeAlong(l, ids, axis: -1)
                let pen = which(sel .< 0, sel * repetitionPenalty, sel / repetitionPenalty)
                l = putAlong(l, ids, values: pen, axis: -1)
            }
        }
        if s.temperature <= 0 { return argMax(l, axis: -1, keepDims: true) }
        return categorical(compiledFilter(s)([l])[0], key: key).reshaped(1, 1)
    }

    private struct FilterKey: Hashable { let t: Float, k: Int, p: Float }
    nonisolated(unsafe) private static var filters = [FilterKey: @Sendable ([MLXArray]) -> [MLXArray]]()
    private static let filtersLock = NSLock()

    /// Temperature, top-k and top-p as one compiled graph (fewer kernels; same math as Python).
    static func compiledFilter(_ s: VoiceSampling) -> @Sendable ([MLXArray]) -> [MLXArray] {
        let key = FilterKey(t: s.temperature, k: s.topK, p: s.topP)
        filtersLock.lock()
        defer { filtersLock.unlock() }
        if let f = filters[key] { return f }
        let f: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { a in [filterLogits(a[0], s)] }
        filters[key] = f
        return f
    }

    static func filterLogits(_ logits: MLXArray, _ s: VoiceSampling) -> MLXArray {
        var l = logits
        let negInf = MLXArray(-Float.infinity).asType(l.dtype)
        if s.temperature != 1.0 { l = l / s.temperature }
        let vocab = l.dim(-1)
        if s.topK > 0, s.topK < vocab {
            let maskIdx = argPartition(-l, kth: s.topK - 1, axis: -1)[0..., s.topK...]
            l = putAlong(l, maskIdx, values: negInf, axis: -1)
        }
        if s.topP > 0, s.topP < 1 {
            var logprobs = l - logSumExp(l, axis: -1, keepDims: true)
            let probs = exp(logprobs)
            let sortedIdx = argSort(logprobs, axis: -1)
            let cum = cumsum(takeAlong(probs, sortedIdx, axis: -1), axis: -1)
            let arange = MLXArray.arange(vocab, dtype: sortedIdx.dtype).reshaped(1, -1)
            let inverse = putAlong(MLXArray.zeros(like: sortedIdx), sortedIdx, values: arange, axis: -1)
            let cumOrig = takeAlong(cum, inverse, axis: -1)
            logprobs = which(cumOrig .> (1 - s.topP), logprobs, negInf)
            l = which(logprobs .== negInf, negInf, l)
        }
        return l
    }

    // MARK: clause generation

    private func startClause(_ turn: Qwen3Turn, _ clause: String) {
        let isZh = hasCJK(clause)
        let spoken = isZh ? clause : (useNumberWords ? spokenNumberWords(clause) : clause)
        let (embeds, pad) = model.prepareGenerationInputs(text: spoken, language: isZh ? "chinese" : "english",
                                                          speaker: turn.voice)
        turn.cache = model.talker.makeCache()
        turn.codeCache = model.talker.codePredictor.makeCache()
        model.speechTokenizer.decoder.resetStreamingState()
        turn.nextInputEmbeds = embeds
        turn.ttsPadEmbed = pad
        turn.generatedTokenIds.removeAll()
        turn.pendingCodes.removeAll()
        turn.clauseStepCount = 0
        let n = Double(spoken.unicodeScalars.count)
        turn.clauseMaxSteps = min(qwen3MaxClauseSteps, max(24, Int(n * (isZh ? 4.0 : 1.5)) + 16))
        turn.clauseActive = true
        turn.clauseDone = false
        if let trace {
            let ids = model.tokenIds("<|im_start|>assistant\n\(spoken)<|im_end|>\n<|im_start|>assistant\n")
            trace(.clauseStart(frame: currentFrame, replyId: turn.replyId, clause: clause, spoken: spoken,
                               tokenIds: ids, maxSteps: turn.clauseMaxSteps))
            turn.traceEnded = false
        }
    }

    private func emitWave(_ turn: Qwen3Turn, _ wave: [Float], flush: Bool, _ out: inout TalkerStepOutput) {
        var w = wave
        if turn.needsReplyGap, replyGapSamples > 0, !w.isEmpty {
            w = [Float](repeating: 0, count: replyGapSamples) + w
            turn.needsReplyGap = false
        }
        if w.isEmpty { return }
        out.pcm.append(contentsOf: w.map { min(1, max(-1, $0)) })
    }

    /// One codec step (talker + code predictor); false where Python's loop would `break`.
    private func codecIteration(_ turn: Qwen3Turn) -> Bool {
        let tc = model.talkerConfig
        let talker = model.talker
        if turn.clauseDone || turn.clauseStepCount >= turn.clauseMaxSteps {
            turn.clauseDone = true
            return false
        }
        let tStep = CFAbsoluteTimeGetCurrent()
        let (logits, hidden) = talker(turn.nextInputEmbeds!, cache: turn.cache)
        let nxt = sample(logits, generated: turn.generatedTokenIds.isEmpty ? nil : turn.generatedTokenIds,
                         suppress: suppress, repetitionPenalty: sampling.repetitionPenalty)
        let isEos = nxt[0, 0] .== Int32(eosId)
        var codeTokens = [nxt]
        let codeHidden = hidden[0..., (-1)..., 0...]
        for c in turn.codeCache { _ = c.trim(c.offset) }
        for ci in 0 ..< (tc.numCodeGroups - 1) {
            let ciIn: MLXArray = ci == 0
                ? concatenated([codeHidden, talker.getInputEmbeddings()(nxt)], axis: 1)
                : talker.codePredictor.codecEmbedding[ci - 1](codeTokens.last!)
            let (codeLogits, _, _) = talker.codePredictor(ciIn, cache: turn.codeCache, generationStep: ci)
            codeTokens.append(sample(codeLogits))
        }
        let allCodes = concatenated(codeTokens, axis: 1)
        var codecEmb = talker.getInputEmbeddings()(nxt)
        for (i, code) in codeTokens.dropFirst().enumerated() {
            codecEmb = codecEmb + talker.codePredictor.codecEmbedding[i](code)
        }
        turn.nextInputEmbeds = turn.ttsPadEmbed! + codecEmb
        let tEval = CFAbsoluteTimeGetCurrent()
        graphMs += (tEval - tStep) * 1000
        eval(turn.nextInputEmbeds!, isEos, allCodes)
        evalMs += (CFAbsoluteTimeGetCurrent() - tEval) * 1000
        if isEos.item(Bool.self) {
            turn.clauseDone = true
            return false
        }
        turn.generatedTokenIds.append(Int(nxt[0, 0].item(Int32.self)))
        turn.pendingCodes.append(allCodes)
        turn.clauseStepCount += 1
        return true
    }

    /// Runs the next patch's codec steps one frame early (the frame before its patch frame), so each frame
    /// carries about half the work. Same steps, same order, same random keys; dropped turns roll the key back.
    private func runAhead(_ turn: Qwen3Turn, _ out: inout TalkerStepOutput) {
        guard turn.clauseActive, !turn.isDone, turn.aheadIters == 0, !turn.aheadBroke else { return }
        let tLlm = CFAbsoluteTimeGetCurrent()
        turn.rngBeforeAhead = rngKey
        while turn.aheadIters < qwen3StepsPerPatch {
            turn.aheadIters += 1
            if !codecIteration(turn) { turn.aheadBroke = true; break }
        }
        out.llmMs += (CFAbsoluteTimeGetCurrent() - tLlm) * 1000
    }

    private func dropActive(_ s: VoiceSession) {
        if let k = s.activeTurn?.rngBeforeAhead { rngKey = k }
        s.activeTurn = nil
    }

    private func runPatch(_ turn: Qwen3Turn, _ out: inout TalkerStepOutput) -> Bool {
        let tLlm = CFAbsoluteTimeGetCurrent()
        if !turn.aheadBroke {
            for _ in turn.aheadIters ..< qwen3StepsPerPatch {
                if !codecIteration(turn) { break }
            }
        }
        (turn.aheadIters, turn.aheadBroke, turn.rngBeforeAhead) = (0, false, nil)
        out.llmMs += (CFAbsoluteTimeGetCurrent() - tLlm) * 1000

        let replyFinishedNow = turn.clauseDone && turn.textFinished && turn.clauseQueue.isEmpty
        if turn.pendingCodes.count >= qwen3StepsPerPatch || (turn.clauseDone && !turn.pendingCodes.isEmpty) {
            let tVoc = CFAbsoluteTimeGetCurrent()
            let codes = stacked(turn.pendingCodes, axis: 1).transposed(0, 2, 1)
            let wav = model.speechTokenizer.decoder.streamingStep(codes).squeezed(axis: 1)[0].asType(.float32)
            eval(wav)
            let wave = wav.asArray(Float.self)
            turn.pendingCodes.removeAll()
            turn.patchCount += 1
            emitWave(turn, wave, flush: replyFinishedNow, &out)
            out.vocoderMs += (CFAbsoluteTimeGetCurrent() - tVoc) * 1000
        }
        if turn.clauseDone {
            turn.clauseActive = false
            if let trace, !turn.traceEnded {
                turn.traceEnded = true
                trace(.clauseEnd(frame: currentFrame, replyId: turn.replyId, steps: turn.clauseStepCount,
                                 eos: turn.clauseStepCount < turn.clauseMaxSteps, codes0: turn.generatedTokenIds))
            }
        }
        return replyFinishedNow || turn.patchCount >= defaultMaxPatches
    }

    // MARK: per-frame step (_step_frame_qwen3)

    public func step(_ s: VoiceSession, _ fi: TalkerFrameInput) -> TalkerStepOutput {
        let t0 = CFAbsoluteTimeGetCurrent()
        currentFrame = fi.frameIndex
        var out = TalkerStepOutput()
        func done(_ reason: String?) -> TalkerStepOutput {
            out.replyDoneReason = reason ?? out.replyDoneReason
            out.ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000
            return out
        }

        if fi.yieldFired {
            s.waitingReplies.removeAll()
            dropActive(s)
            return done("yield")
        }

        var active = s.activeTurn
        if fi.previousReplyFinished, let a = active, fi.previousReplyId == nil || a.replyId == fi.previousReplyId {
            if fi.previousReplyDoneReason == "next_reply" {
                a.clauseQueue.removeAll()
                a.isDone = true
                dropActive(s)
                active = nil
            } else {
                if !fi.previousReplyText.isEmpty { a.text = fi.previousReplyText }
                a.textFinished = true
            }
        }

        if fi.replyStarted, let rid = fi.replyId {
            let firstFrame = fi.frameIndex + 1 + max(0, fi.speechDelayFrames)
            let isSpeaking = active.map { !$0.isDone && (!$0.text.isEmpty || $0.patchCount > 0) } ?? false
            if isSpeaking || !s.waitingReplies.isEmpty {
                s.waitingReplies.append(QueuedReply(replyId: rid, nextPatchFrame: firstFrame))
            } else {
                let t = Qwen3Turn(replyId: rid, nextPatchFrame: firstFrame, voice: s.voice)
                active = t
                s.activeTurn = t
            }
        }

        if let rid = fi.replyId {
            if let a = active, a.replyId == rid {
                if !fi.replyText.isEmpty, !fi.replyText.utf8.elementsEqual(a.text.utf8) {
                    a.text = fi.replyText
                } else if !fi.replyTextDelta.isEmpty {
                    a.text += fi.replyTextDelta
                }
                if fi.replyFinished { a.textFinished = true }
            } else if let i = s.waitingReplies.firstIndex(where: { $0.replyId == rid }) {
                if !fi.replyText.isEmpty {
                    s.waitingReplies[i].text = fi.replyText
                } else if !fi.replyTextDelta.isEmpty {
                    s.waitingReplies[i].text += fi.replyTextDelta
                }
                if fi.replyFinished { s.waitingReplies[i].textFinished = true }
            }
        }

        if fi.eos {
            s.waitingReplies.removeAll()
            dropActive(s)
            return done("session_end")
        }

        if s.activeTurn == nil, !s.waitingReplies.isEmpty {
            let q = s.waitingReplies.removeFirst()
            s.activeTurn = Qwen3Turn(replyId: q.replyId, nextPatchFrame: min(q.nextPatchFrame, fi.frameIndex + 1),
                                     voice: s.voice, text: q.text, textFinished: q.textFinished,
                                     needsReplyGap: replyGapSamples > 0)
        }

        if let turn = s.activeTurn, !turn.isDone, fi.frameIndex >= turn.nextPatchFrame {
            extractClauses(text: turn.text, finished: turn.textFinished, consumed: &turn.consumedChars,
                           queue: &turn.clauseQueue)
            if !turn.clauseActive {
                if !turn.clauseQueue.isEmpty {
                    startClause(turn, turn.clauseQueue.removeFirst())
                } else if turn.textFinished {
                    emitWave(turn, [], flush: true, &out)
                    turn.isDone = true
                    s.activeTurn = nil
                    out.replyDoneReason = "eos"
                } else {
                    turn.nextPatchFrame = fi.frameIndex + 1
                }
            }
            if turn.clauseActive, !turn.isDone {
                let prev = turn.patchCount
                if runPatch(turn, &out) {
                    turn.isDone = true
                    s.activeTurn = nil
                    out.replyDoneReason = "eos"
                } else if turn.patchCount > prev {
                    turn.nextPatchFrame = fi.frameIndex + framesPerPatch
                } else {
                    turn.nextPatchFrame = fi.frameIndex + 1
                }
            }
        }
        if runAheadEnabled, let turn = s.activeTurn, !turn.isDone, fi.frameIndex + 1 == turn.nextPatchFrame {
            if !turn.clauseActive, !turn.clauseQueue.isEmpty { startClause(turn, turn.clauseQueue.removeFirst()) }
            runAhead(turn, &out)
        }
        return done(nil)
    }
}

extension AmphionVoiceTesting {
    public static func paramDtypes(_ v: AmphionVoice) -> [String: Int] {
        var d = [String: Int]()
        for (_, a) in v.model.talker.parameters().flattened() { d["\(a.dtype)", default: 0] += a.size }
        return d
    }

    /// A brain-like stand-in load: returns a closure running one greedy talker + code-predictor step per call.
    public static func loadStep(_ v: AmphionVoice) -> () -> Void {
        let m = v.model, talker = m.talker
        var cache = talker.makeCache()
        let cc = talker.codePredictor.makeCache()
        var (x, pad) = m.prepareGenerationInputs(text: "This is a background load for timing only.", language: "english", speaker: "serena")
        let start = x
        return {
            if cache[0].offset > 400 { cache = talker.makeCache(); x = start }
            let (logits, hidden) = talker(x, cache: cache)
            let nxt = argMax(logits[0..., -1, 0...], axis: -1, keepDims: true)
            for c in cc { _ = c.trim(c.offset) }
            var codes = [nxt]
            for ci in 0 ..< (m.talkerConfig.numCodeGroups - 1) {
                let ciIn = ci == 0 ? concatenated([hidden[0..., (-1)..., 0...], talker.getInputEmbeddings()(nxt)], axis: 1)
                    : talker.codePredictor.codecEmbedding[ci - 1](codes.last!)
                let (cl, _, _) = talker.codePredictor(ciIn, cache: cc, generationStep: ci)
                codes.append(argMax(cl[0..., -1, 0...], axis: -1, keepDims: true))
            }
            var e = talker.getInputEmbeddings()(nxt)
            for i in 1 ..< codes.count { e = e + talker.codePredictor.codecEmbedding[i - 1](codes[i]) }
            x = pad + e
            eval(x)
            _ = pad
        }
    }

    /// Median ms per greedy step for talker / code predictor / embeddings (eval after each), decoder per 2-step patch.
    public static func profile(_ v: AmphionVoice) -> [String: Double] {
        let m = v.model, talker = m.talker
        var T = ["talker": [Double](), "codepred": [], "embed": [], "decoder": []]
        let now = { CFAbsoluteTimeGetCurrent() * 1000 }
        for _ in 0 ..< 3 {
            let (emb, pad) = m.prepareGenerationInputs(
                text: "A full-duplex voice assistant can listen and talk at the same time,", language: "english", speaker: "serena")
            let cache = talker.makeCache(), cc = talker.codePredictor.makeCache()
            m.speechTokenizer.decoder.resetStreamingState()
            var x = emb
            var pend = [MLXArray]()
            for step in 0 ..< 40 {
                let t0 = now()
                let (logits, hidden) = talker(x, cache: cache)
                let nxt = argMax(logits[0..., -1, 0...], axis: -1, keepDims: true)
                eval(nxt, hidden)
                let t1 = now()
                for c in cc { _ = c.trim(c.offset) }
                var codes = [nxt]
                for ci in 0 ..< (m.talkerConfig.numCodeGroups - 1) {
                    let ciIn = ci == 0 ? concatenated([hidden[0..., (-1)..., 0...], talker.getInputEmbeddings()(nxt)], axis: 1)
                        : talker.codePredictor.codecEmbedding[ci - 1](codes.last!)
                    let (cl, _, _) = talker.codePredictor(ciIn, cache: cc, generationStep: ci)
                    codes.append(argMax(cl[0..., -1, 0...], axis: -1, keepDims: true))
                }
                eval(codes)
                let t2 = now()
                var e = talker.getInputEmbeddings()(nxt)
                for i in 1 ..< codes.count { e = e + talker.codePredictor.codecEmbedding[i - 1](codes[i]) }
                x = pad + e
                eval(x)
                let t3 = now()
                pend.append(concatenated(codes, axis: 1))
                if pend.count == 2 {
                    let t4 = now()
                    let w = m.speechTokenizer.decoder.streamingStep(stacked(pend, axis: 1).transposed(0, 2, 1))
                    eval(w)
                    T["decoder"]!.append(now() - t4)
                    pend.removeAll()
                }
                if step > 0 { T["talker"]!.append(t1 - t0); T["codepred"]!.append(t2 - t1); T["embed"]!.append(t3 - t2) }
            }
        }
        var B = [Double](), E = [Double]()
        let real = ProcessInfo.processInfo.environment["REAL_SAMPLER"] == "1"
        var hist = [Int]()
        for _ in 0 ..< 3 {
            let (emb, pad) = m.prepareGenerationInputs(
                text: "A full-duplex voice assistant can listen and talk at the same time,", language: "english", speaker: "serena")
            let cache = talker.makeCache(), cc = talker.codePredictor.makeCache()
            var x = emb
            for step in 0 ..< 40 {
                let t0 = now()
                let (logits, hidden) = talker(x, cache: cache)
                let nxt = real ? v.sample(logits, generated: hist.isEmpty ? nil : hist, suppress: v.suppress, repetitionPenalty: v.sampling.repetitionPenalty)
                    : argMax(logits[0..., -1, 0...], axis: -1, keepDims: true)
                for c in cc { _ = c.trim(c.offset) }
                var codes = [nxt]
                for ci in 0 ..< (m.talkerConfig.numCodeGroups - 1) {
                    let ciIn = ci == 0 ? concatenated([hidden[0..., (-1)..., 0...], talker.getInputEmbeddings()(nxt)], axis: 1)
                        : talker.codePredictor.codecEmbedding[ci - 1](codes.last!)
                    let (cl, _, _) = talker.codePredictor(ciIn, cache: cc, generationStep: ci)
                    codes.append(real ? v.sample(cl) : argMax(cl[0..., -1, 0...], axis: -1, keepDims: true))
                }
                var e = talker.getInputEmbeddings()(nxt)
                for i in 1 ..< codes.count { e = e + talker.codePredictor.codecEmbedding[i - 1](codes[i]) }
                x = pad + e
                let t1 = now()
                eval(x, concatenated(codes, axis: 1))
                if real { hist.append(Int(nxt[0, 0].item(Int32.self))) }
                let t2 = now()
                if step > 0 { B.append(t1 - t0); E.append(t2 - t1) }
            }
        }
        T["fused_build"] = B
        T["fused_eval"] = E
        T["fused_total"] = zip(B, E).map { $0 + $1 }
        return T.mapValues { $0.sorted()[$0.count / 2] }
    }

    /// Python `_sample_token` port on a [1, 1, vocab] float32 logits row; returns the token id.
    public static func sample(_ logits: [Float], dtype: DType, sampling: VoiceSampling, generated: [Int]?,
                              suppress: [Int]?, repetitionPenalty: Float) -> Int {
        let l = MLXArray(logits).reshaped(1, 1, -1).asType(dtype)
        let sup = suppress.map { MLXArray($0.map { Int32($0) }).reshaped(1, -1) }
        let t = AmphionVoice.sampleToken(l, sampling, generated: generated, suppress: sup, repetitionPenalty: repetitionPenalty)
        return Int(t[0, 0].item(Int32.self))
    }

    public struct StepLogits {
        public var top0: [(Int, Float)]
        public var sub: [[(Int, Float)]]
    }

    /// Teacher-forced talker + code predictor on `codes` (per step, all groups); returns top logits per step.
    public static func teacherForced(_ v: AmphionVoice, text: String, codes: [[Int]], k: Int = 8)
        -> (prefillLen: Int, prefillSum: Float, prefillAbs: Float, dtypes: String, steps: [StepLogits]) {
        let m = v.model, talker = m.talker
        let (emb, pad) = m.prepareGenerationInputs(text: text, language: "english", speaker: "serena")
        let cache = talker.makeCache()
        let codeCache = talker.codePredictor.makeCache()
        func top(_ x: MLXArray, _ k: Int) -> [(Int, Float)] {
            let a = x.asType(.float32).reshaped(-1).asArray(Float.self)
            return Array(a.enumerated().sorted { $0.element > $1.element }.prefix(k)).map { ($0.offset, $0.element) }
        }
        var x = emb
        var out = [StepLogits]()
        var dtypes = ""
        for step in codes {
            let (logits, hidden) = talker(x, cache: cache)
            if dtypes.isEmpty { dtypes = "hidden \(hidden.dtype) logits \(logits.dtype)" }
            var s = StepLogits(top0: top(logits[0..., -1, 0...], k), sub: [])
            let tok = step.map { MLXArray([Int32($0)]).reshaped(1, 1) }
            for c in codeCache { _ = c.trim(c.offset) }
            for ci in 0 ..< (m.talkerConfig.numCodeGroups - 1) {
                let ciIn = ci == 0 ? concatenated([hidden[0..., (-1)..., 0...], talker.getInputEmbeddings()(tok[0])], axis: 1)
                    : talker.codePredictor.codecEmbedding[ci - 1](tok[ci])
                let (cl, _, _) = talker.codePredictor(ciIn, cache: codeCache, generationStep: ci)
                s.sub.append(top(cl[0..., -1, 0...], 2))
            }
            var e = talker.getInputEmbeddings()(tok[0])
            for i in 1 ..< tok.count { e = e + talker.codePredictor.codecEmbedding[i - 1](tok[i]) }
            x = pad + e
            eval(x)
            out.append(s)
        }
        let ef = emb.asType(.float32)
        return (emb.dim(1), ef.sum().item(Float.self), abs(ef).mean().item(Float.self), dtypes, out)
    }
}
