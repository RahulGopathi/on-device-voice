import Foundation
import MLX
import MLXNN

let defaultMaxToolTokens = 512
let defaultVoiceRmsThreshold = 0.02
let defaultReplayMaxFrames = 25
let defaultForceReplyAfterS = 1.6
let defaultForceResultAfterS = 1.5
let recentUserHistoryFrames = 64
let bargeInQuietToleranceFrames = 3
let userRunQuietToleranceFrames = 1

public struct ParsedToolCall {
    public let name: String
    public let arguments: [String: String]
    public let text: String
    public let delegateMode: String?
}

/// Port of thinker.checked_tool_call; returns nil where Python raises ValueError.
func checkedToolCall(_ callText: String, delegateMode: String?) -> ParsedToolCall? {
    let open = "<tool_call>", close = "</tool_call>"
    guard callText.hasPrefix(open), callText.hasSuffix(close) else { return nil }
    let ws = CharacterSet.whitespacesAndNewlines
    let inner = callText.unicodeScalars.dropFirst(open.unicodeScalars.count).dropLast(close.unicodeScalars.count)
    let body = String(String.UnicodeScalarView(inner)).trimmingCharacters(in: ws)
    func full(_ pattern: String, _ s: String) -> NSTextCheckingResult? {
        let re = try! NSRegularExpression(pattern: "\\A(?:\(pattern))\\z", options: [.dotMatchesLineSeparators])
        return re.firstMatch(in: s, range: NSRange(s.startIndex..., in: s))
    }
    func group(_ m: NSTextCheckingResult, _ i: Int, _ s: String) -> String { String(s[Range(m.range(at: i), in: s)!]) }
    guard let m = full("<function=([^>]+)>(.*?)</function>", body) else { return nil }
    let fname = group(m, 1, body).trimmingCharacters(in: ws)
    guard full("[^\\s<>]+", fname) != nil else { return nil }
    let payload = group(m, 2, body)
    let pre = try! NSRegularExpression(pattern: "<parameter=([^>]+)>(.*?)</parameter>", options: [.dotMatchesLineSeparators])
    var args: [String: String] = [:]
    let ns = payload as NSString
    var prevEnd = 0
    for pm in pre.matches(in: payload, range: NSRange(location: 0, length: ns.length)) {
        let gap = ns.substring(with: NSRange(location: prevEnd, length: pm.range.location - prevEnd))
        if !gap.trimmingCharacters(in: ws).isEmpty { return nil }
        let pname = ns.substring(with: pm.range(at: 1)).trimmingCharacters(in: ws)
        if full("[^\\s<>]+", pname) == nil || args[pname] != nil { return nil }
        args[pname] = ns.substring(with: pm.range(at: 2))
        prevEnd = pm.range.location + pm.range.length
    }
    if !ns.substring(from: prevEnd).trimmingCharacters(in: ws).isEmpty { return nil }
    return ParsedToolCall(name: fname, arguments: args, text: callText, delegateMode: fname == "delegate" ? delegateMode : nil)
}

final class ActiveReplyState {
    let replyId: Int
    let startFrame: Int
    var tokenIds: [Int] = []
    var textFinished = false
    var sentChars = 0
    var speechPending = true
    init(replyId: Int, startFrame: Int) { self.replyId = replyId; self.startFrame = startFrame }
}

public struct ThinkerFrameResult {
    public var frameIndex: Int
    public var eos = false
    public var replyId: Int?
    public var replyStarted = false
    public var replyForced = false
    public var speechDelayFrames = 1
    public var replyTokenId: Int?
    public var replyTextDelta = ""
    public var replyText = ""
    public var replyFinished = false
    public var replyDoneReason: String?
    public var previousReplyFinished = false
    public var previousReplyId: Int?
    public var previousReplyText = ""
    public var previousReplyDoneReason: String?
    public var yieldFired = false
    public var yieldProb: Float = 0
    /// Same value as yieldProb at Python's double precision.
    public var yieldProbDouble: Double = 0
    public var toolCalls: [ParsedToolCall] = []
    public var audioProjMs = 0.0
    public var fusionWindowMs = 0.0
    public var backboneMs = 0.0
    public var yieldHeadMs = 0.0
    public var tokensGenerated = 0
    public var ms = 0.0
}

public enum BiasWindowOverride {
    case preset
    case disabled
    case frames(Int, Int)
}

/// Port of ThinkerSessionState: KV cache, fusion/yield history and the duplex state machine.
public final class ThinkerSession {
    public let mode: String
    public let decodePreset: DecodePreset
    public let systemIds: [Int]
    var prevTokenId: Int
    var kvCache: [KVCache]
    var replayBargeIn = true
    var replayMaxFrames = defaultReplayMaxFrames
    var maxToolTokens = defaultMaxToolTokens
    var voiceRmsThreshold = defaultVoiceRmsThreshold
    var yieldNullLogitPenalty = 0.0
    var forceReplyFrames = 0
    var forceMinSpeechBlocks = 5
    var forceResultFrames = 0
    var forceYieldBlocks = 0
    var applyBiasWindow = true
    var positionCount = 0
    var fusionHistory: MLXArray?
    var yieldAudioHistory: MLXArray?
    public internal(set) var frameIndex = 0
    var yieldConsumed = false
    var isOpen = false
    var inHeader = false
    var replyCounter = 0
    var activeReply: ActiveReplyState?
    var pendingInserts: [[Int]] = []
    var blockRms: [Float] = []
    var blockListening: [Bool] = []
    var blockTalkingOver: [Bool] = []
    var lastVoiceFrame: Int?
    var answered = true
    var recentYieldProbs: [Double] = []
    var yieldPending = false
    public internal(set) var yieldsHeld = 0
    /// stepBatch: frames decided from batched passes, batched passes, speculated positions rolled back.
    public internal(set) var batchedFrames = 0, batchPasses = 0, rolledBackPositions = 0
    var lastConfirmedSpeech: (Int, Int)?
    var forceVoiceBlocks = 0
    var forceSpeechRun = 0
    var forceLastVoiceFrame: Int?
    var resultWaitFrames: Int?
    var talkOverRun = 0
    var talkOverQuiet = 0
    var recentUsers: [(Int, MLXArray, Bool)] = []
    var pendingBargeFrames: [MLXArray]?

    public var activeReplyIsOpen: Bool { activeReply != nil }
    public var activeReplyId: Int? { activeReply?.replyId }
    public var kvLength: Int { kvCache.first?.offset ?? 0 }

    init(mode: String, preset: DecodePreset, systemIds: [Int], padTokenId: Int, cache: [KVCache]) {
        self.mode = mode
        decodePreset = preset
        self.systemIds = systemIds
        prevTokenId = padTokenId
        kvCache = cache
    }

    func isSpeechAt(_ i: Int, overReply: Bool) -> Bool {
        guard i >= 0, i < blockListening.count else { return false }
        return overReply ? blockTalkingOver[i] : blockListening[i]
    }

    func isBiasOpen(_ frame: Int, _ lag: Int) -> Bool {
        if !applyBiasWindow { return true }
        if isSpeechAt(frame - lag, overReply: false) {
            lastVoiceFrame = frame
            answered = false
        }
        guard !answered, let lv = lastVoiceFrame else { return false }
        let since = frame - lv
        return decodePreset.biasWindowStartFrames <= since && since <= decodePreset.biasWindowEndFrames
    }

    func userSpeechRun(_ frame: Int, _ lag: Int, _ minFrames: Int) -> Int {
        var idx = frame - lag
        var run = 0, quiet = 0
        while idx >= 0 && idx < blockListening.count && run < minFrames {
            if isSpeechAt(idx, overReply: true) {
                run += 1
                quiet = 0
            } else {
                quiet += 1
                if quiet > userRunQuietToleranceFrames { break }
            }
            idx -= 1
        }
        return run
    }

    func shouldForceReply(_ frame: Int, _ lag: Int) -> Bool {
        if let rw = resultWaitFrames {
            let userTalking = isSpeechAt(frame - lag, overReply: false)
            if activeReply != nil || isOpen || inHeader || yieldConsumed || userTalking {
                resultWaitFrames = 0
            } else {
                resultWaitFrames = rw + 1
                if resultWaitFrames! >= forceResultFrames { return true }
            }
        }
        if forceReplyFrames <= 0 { return false }
        let b = frame - lag
        if activeReply == nil && b >= 0 && b < blockListening.count {
            if isSpeechAt(b, overReply: false) {
                forceSpeechRun += 1
                if forceSpeechRun >= forceMinSpeechBlocks { forceVoiceBlocks = max(forceVoiceBlocks, forceSpeechRun) }
                if forceVoiceBlocks >= forceMinSpeechBlocks { forceLastVoiceFrame = frame }
            } else {
                forceSpeechRun = 0
            }
        }
        guard let lv = forceLastVoiceFrame, forceVoiceBlocks >= forceMinSpeechBlocks, activeReply == nil,
              !isOpen, !inHeader, !yieldConsumed
        else { return false }
        return frame - lv >= forceReplyFrames
    }

    func clearSpokenReply() -> (Int, [Int])? {
        if let r = activeReply, r.textFinished {
            activeReply = nil
            return (r.replyId, r.tokenIds)
        }
        return nil
    }

    func markAnswered() {
        answered = true
        resultWaitFrames = nil
        forceVoiceBlocks = 0
        forceLastVoiceFrame = nil
        forceSpeechRun = 0
    }

    func checkTalkedOver(_ frame: Int, _ lag: Int, speaking: Bool) -> Bool {
        if forceYieldBlocks <= 0 || !speaking {
            talkOverRun = 0
            talkOverQuiet = 0
            return false
        }
        if isSpeechAt(frame - lag, overReply: true) {
            talkOverRun += 1
            talkOverQuiet = 0
        } else {
            talkOverQuiet += 1
            if talkOverQuiet > bargeInQuietToleranceFrames {
                talkOverRun = 0
                talkOverQuiet = 0
            }
        }
        return talkOverRun >= forceYieldBlocks
    }

    func collectBargeFrames(_ frame: Int, _ lag: Int, _ reply: ActiveReplyState?) -> [MLXArray]? {
        guard replayBargeIn, let reply else { return nil }
        var onset: Int?
        var quiet = 0
        let earliest = max(reply.startFrame, frame - (recentUserHistoryFrames - 1))
        var sf = frame
        while sf >= earliest {
            if isSpeechAt(sf - lag, overReply: true) {
                onset = sf
                quiet = 0
            } else {
                quiet += 1
                if quiet > bargeInQuietToleranceFrames && onset != nil { break }
            }
            sf -= 1
        }
        guard let onset else { return nil }
        let frames = recentUsers.filter { onset <= $0.0 && $0.0 <= frame && !$0.2 }.map { $0.1 }
        return frames.isEmpty ? nil : Array(frames.suffix(replayMaxFrames))
    }

    func advanceYieldDecision(_ p: Double, speaking: Bool, consumed: Bool, userRun: Int) -> (Bool, Double) {
        let win = max(1, decodePreset.yieldWindow)
        if !consumed && speaking {
            recentYieldProbs = Array((recentYieldProbs + [p]).suffix(win))
        } else {
            recentYieldProbs = []
        }
        var keep = 1.0
        for q in recentYieldProbs { keep *= 1.0 - q }
        let score = 1.0 - keep
        var fires = !recentYieldProbs.isEmpty && score >= decodePreset.yieldThreshold

        let minSF = decodePreset.minUserSpeechFrames
        if minSF > 0 {
            var confirmed = userRun >= minSF
            let grace = decodePreset.yieldSpeechGraceFrames
            if grace > 0 {
                if !speaking || consumed {
                    lastConfirmedSpeech = nil
                } else if confirmed, let r = activeReply {
                    lastConfirmedSpeech = (r.replyId, frameIndex)
                } else if fires, let (rid, rframe) = lastConfirmedSpeech, let r = activeReply {
                    confirmed = rid == r.replyId && 0 < frameIndex - rframe && frameIndex - rframe <= grace
                }
            }
            if !speaking || consumed {
                yieldPending = false
            } else if fires || yieldPending {
                if confirmed {
                    fires = true
                    yieldPending = false
                } else {
                    yieldsHeld += fires ? 1 : 0
                    fires = false
                    yieldPending = userRun > 0
                }
            }
        }
        return (fires, score)
    }
}

func nowMs() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

/// Port of MLXThinkerStage (thinker.py) for AmphionLive-1.0 bundles with a Qwen3 backbone.
public final class AmphionThinker {
    public let spec: AmphionSpec
    public let tokenizer: BrainTokenizer
    let layout: SessionPromptLayout
    let lm: Qwen3LM
    let heads: DuplexHeads
    let embedDtype: DType
    let headerTail: [Int]
    let decisionWithWord: Bool
    let headerLastTokenId: Int
    let fusionHistoryLen: Int
    public var headerIds: [Int] { layout.headerIds }
    public var loadSeconds = 0.0
    /// Debug hook: called after every backbone pass with (input length, last logits [V]).
    public var onForward: ((Int, MLXArray) -> Void)?
    /// stepBatch: duplex heads over all N frames at once, row-exact (else one frame at a time).
    public var batchHeads = true
    /// stepBatch: multi-row quantized products with the per-row-exact kernel (else MLX's own, which round differently).
    public var exactRows = true

    public init(bundleDir: URL) throws {
        let t0 = nowMs()
        spec = try AmphionSpec(modelDir: bundleDir)
        tokenizer = try BrainTokenizer(directory: spec.thinkerDir)
        layout = try SessionPromptLayout(tokenizer: tokenizer, spec: spec)
        lm = try Qwen3LM.load(directory: spec.thinkerDir)
        heads = try DuplexHeads.load(spec: spec)
        let probe = lm.embed([spec.padTokenId])
        eval(probe)
        embedDtype = probe.dtype
        headerTail = (spec.headerFrames == 0 || spec.headerFrames == 1) ? Array(layout.headerIds.dropFirst()) : []
        decisionWithWord = spec.headerFrames == 0
        headerLastTokenId = layout.headerIds.last!
        fusionHistoryLen = max(0, spec.fusionWindowFrames - 1)
        loadSeconds = (nowMs() - t0) / 1000
    }

    public func newSession(
        mode: String = "qa", language: String = "en", instructions: String = "", basePrompt: Bool = true,
        decodeOverrides: [String: Double] = [:], yieldReadout: String? = nil, biasWindow: BiasWindowOverride = .preset
    ) -> ThinkerSession {
        let sysText = layout.systemText(mode: mode, language: language, instructions: instructions, basePrompt: basePrompt)
        let systemIds = layout.systemTokenIds(sysText, tools: mode == "delegation")
        var ov: [String: Any] = decodeOverrides
        if let yieldReadout { ov["yield_readout"] = yieldReadout }
        if case .frames(let a, let b) = biasWindow { ov["bias_window"] = [a, b] }
        let preset = spec.decodePreset.withOverrides(ov)
        let s = ThinkerSession(mode: mode, preset: preset, systemIds: systemIds, padTokenId: spec.padTokenId, cache: lm.makeCache())
        let o = decodeOverrides
        s.replayBargeIn = (o["replay_barge_in"] ?? 1) != 0
        s.replayMaxFrames = max(1, Int(o["replay_max_frames"] ?? Double(defaultReplayMaxFrames)))
        s.maxToolTokens = max(1, Int(o["max_tool_tokens"] ?? Double(defaultMaxToolTokens)))
        s.voiceRmsThreshold = o["voice_rms"] ?? defaultVoiceRmsThreshold
        s.yieldNullLogitPenalty = o["yield_null_logit_penalty"] ?? 0
        s.forceReplyFrames = secondsToFrameCount(o["force_reply_after"] ?? defaultForceReplyAfterS)
        s.forceMinSpeechBlocks = max(1, secondsToFrameCount(o["force_min_speech"] ?? 0.4))
        s.forceResultFrames = secondsToFrameCount(o["force_result_after"] ?? defaultForceResultAfterS)
        s.forceYieldBlocks = secondsToFrameCount(o["force_yield_after"] ?? 0)
        if case .disabled = biasWindow { s.applyBiasWindow = false }
        return s
    }

    public func queueInsert(_ s: ThinkerSession, role: String, text: String) {
        s.pendingInserts.append(layout.messageTokenIds(role: role, text: text))
        if role == "tool" && s.forceResultFrames > 0 && (text.hasPrefix("result done") || text.hasPrefix("result failed")) {
            s.resultWaitFrames = 0
        }
    }

    public func finishSpokenReply(_ s: ThinkerSession) -> (Int, String)? {
        guard let (rid, tids) = s.clearSpokenReply() else { return nil }
        return (rid, decodeText(tids))
    }

    // MARK: internals

    /// Debug: when on, step() records intermediates as "f<frame>_<name>_<n>" in debugTensors.
    public var debugCapture = false
    public var debugTensors: [String: MLXArray] = [:]
    private var debugFrame = 0
    private var debugCounters: [String: Int] = [:]

    func debugPut(_ name: String, _ a: MLXArray) {
        guard debugCapture else { return }
        let n = debugCounters[name, default: 0]
        debugCounters[name] = n + 1
        debugTensors["f\(debugFrame)_\(name)_\(n)"] = a.asType(.float32)
    }

    func fuse(_ text: MLXArray, _ user: MLXArray, _ closed: MLXArray, history: MLXArray?) -> (MLXArray, MLXArray) {
        let (f, p) = heads.fusion(text, user, closed, history: history)
        debugPut("fusion_text", text)
        debugPut("fusion_user", user)
        debugPut("fusion_fused", f)
        debugPut("fusion_proj", p)
        return (f, p)
    }

    func embedIds(_ ids: [Int]) -> MLXArray { lm.embed(ids) }

    func forwardLast(_ embeds: MLXArray, _ cache: [KVCache]) -> (MLXArray, MLXArray) {
        let h = lm.model(embeddings: embeds.asType(embedDtype), cache: cache)
        let lastH = h[0..., (h.dim(1) - 1)..., 0...]
        let lg = lm.logits(lastH)
        eval(lastH, lg)
        debugPut("fwd_in", embeds.asType(embedDtype))
        debugPut("fwd_h", lastH[0, 0])
        debugPut("fwd_logits", lg[0, 0])
        onForward?(embeds.dim(1), lg[0, 0])
        return (lastH[0, 0], lg[0, 0])
    }

    func appendFusionHistory(_ s: ThinkerSession, _ projected: MLXArray) {
        let n = fusionHistoryLen
        if n <= 0 {
            s.fusionHistory = nil
        } else if let h = s.fusionHistory {
            let c = concatenated([h, projected], axis: 1)
            s.fusionHistory = c[0..., max(0, c.dim(1) - n)..., 0...]
        } else {
            s.fusionHistory = projected[0..., max(0, projected.dim(1) - n)..., 0...]
        }
    }

    func decodeText(_ ids: [Int], keepSpecial: Bool = false) -> String {
        ids.isEmpty ? "" : tokenizer.decode(ids, skipSpecial: !keepSpecial)
    }

    func advanceReplyText(_ r: ActiveReplyState) -> (String, String) {
        let full = decodeText(r.tokenIds)
        let sc = full.unicodeScalars
        if sc.count > r.sentChars && sc.last != "\u{FFFD}" {
            let delta = String(String.UnicodeScalarView(sc.dropFirst(r.sentChars)))
            r.sentChars = sc.count
            return (delta, full)
        }
        return ("", full)
    }

    func fuseDecodeToken(_ s: ThinkerSession, _ tok: Int) -> (MLXArray, Double) {
        let t0 = nowMs()
        let text = embedIds([tok]).asType(heads.dtype)
        let zero = MLXArray.zeros(like: text)
        let open = MLXArray.zeros([1, 1], dtype: .bool)
        let (fused, proj) = fuse(text, zero, open, history: s.fusionHistory)
        appendFusionHistory(s, proj)
        s.positionCount += 1
        return (fused, nowMs() - t0)
    }

    @discardableResult
    func openNewReply(_ res: inout ThinkerFrameResult, _ s: ThinkerSession, forceStart: Bool) -> ActiveReplyState {
        if let a = s.activeReply {
            res.previousReplyFinished = true
            res.previousReplyId = a.replyId
            res.previousReplyDoneReason = "next_reply"
            res.previousReplyText = decodeText(a.tokenIds)
        }
        s.replyCounter += 1
        s.markAnswered()
        let r = ActiveReplyState(replyId: s.replyCounter, startFrame: res.frameIndex)
        s.activeReply = r
        res.replyId = r.replyId
        res.replyStarted = true
        res.replyForced = forceStart
        return r
    }

    func finalizeTransition(_ res: inout ThinkerFrameResult, _ s: ThinkerSession, _ finalTok: Int, _ forceStart: Bool) {
        if headerTail.isEmpty && !res.yieldFired {
            if finalTok == spec.imStartTokenId {
                s.inHeader = true
            } else if s.inHeader && finalTok == headerLastTokenId {
                s.inHeader = false
                openNewReply(&res, s, forceStart: forceStart)
            }
        }
        var inject = false
        if res.yieldFired {
            let wasOpen = s.isOpen || (s.activeReply != nil && !s.activeReply!.textFinished)
            inject = wasOpen
            s.pendingBargeFrames = inject ? s.collectBargeFrames(res.frameIndex, spec.userFrameLag, s.activeReply) : nil
            if let a = s.activeReply {
                res.replyId = a.replyId
                res.replyFinished = true
                res.replyDoneReason = "yield"
                res.replyText = decodeText(a.tokenIds)
                s.activeReply = nil
            }
        }
        s.prevTokenId = res.yieldFired ? spec.padTokenId : finalTok
        s.yieldConsumed = inject
        s.frameIndex += 1
    }

    private static func argmax(_ v: [Float]) -> Int {
        var best = 0
        var bv = v[0]
        for i in 1..<v.count where v[i] > bv { bv = v[i]; best = i }
        return best
    }

    struct FrameAcc {
        var audioProjMs = 0.0, fusionMs = 0.0, backboneMs = 0.0, yieldMs = 0.0
        var tokens = 1
    }

    /// Post-forward part of step_frame; `beforeExtra` runs once before any further backbone pass.
    func decide(
        _ s: ThinkerSession, logits: MLXArray, yieldProb: Double, consumed: Bool, hasTalker: Bool, eos: Bool,
        acc: inout FrameAcc, beforeExtra: (() -> Void)?
    ) -> ThinkerFrameResult {
        let frameIndex = s.frameIndex
        var res = ThinkerFrameResult(frameIndex: frameIndex, eos: eos, speechDelayFrames: spec.speechDelayFrames)
        var extraStarted = false
        func prepareExtra() {
            if !extraStarted { extraStarted = true; beforeExtra?() }
        }

        var lg = logits.asType(.float32).asArray(Float.self)
        let biasOpen = s.isBiasOpen(frameIndex, spec.userFrameLag)
        if s.decodePreset.startPadBias != 0 && biasOpen && !s.isOpen && !s.inHeader {
            lg[spec.padTokenId] += Float(s.decodePreset.startPadBias)
        }
        var tokenId = Self.argmax(lg)
        let forceStart = tokenId == spec.padTokenId && s.shouldForceReply(frameIndex, spec.userFrameLag)
        if forceStart { tokenId = spec.imStartTokenId }

        res.yieldProbDouble = yieldProb

        if consumed { tokenId = spec.padTokenId }

        let speaking = s.activeReply != nil && !s.activeReply!.speechPending && (hasTalker || !s.activeReply!.textFinished)
        let userRun = s.decodePreset.minUserSpeechFrames > 0
            ? s.userSpeechRun(frameIndex, spec.userFrameLag, s.decodePreset.minUserSpeechFrames) : 0
        var (yieldFired, yieldScore) = s.advanceYieldDecision(yieldProb, speaking: speaking, consumed: consumed, userRun: userRun)
        if s.checkTalkedOver(frameIndex, spec.userFrameLag, speaking: speaking && !consumed) && !yieldFired {
            yieldFired = true
            yieldScore = 1.0
        }
        res.yieldFired = yieldFired
        if yieldFired {
            res.yieldProbDouble = yieldScore
            tokenId = spec.padTokenId
        }

        if let a = s.activeReply, !a.textFinished, tokenId != spec.padTokenId, tokenId != spec.toolOpenTokenId {
            if tokenId == spec.imEndTokenId {
                a.textFinished = true
                res.replyId = a.replyId
                res.replyFinished = true
                res.replyDoneReason = "eos"
                res.replyText = decodeText(a.tokenIds)
                if !hasTalker || a.tokenIds.isEmpty { s.activeReply = nil }
            } else {
                a.speechPending = false
                a.tokenIds.append(tokenId)
                res.replyId = a.replyId
                res.replyTokenId = tokenId
                (res.replyTextDelta, res.replyText) = advanceReplyText(a)
            }
        }

        func runToolBurst(_ startTok: Int) {
            prepareExtra()
            var toolTokens = [startTok]
            var nextIn = startTok
            let forbidden: Set<Int> = [spec.padTokenId, spec.imStartTokenId, spec.imEndTokenId, spec.toolOpenTokenId]
            while true {
                let (emb, fms) = fuseDecodeToken(s, nextIn)
                acc.fusionMs += fms
                let t2 = nowMs()
                let (_, lg2) = forwardLast(emb, s.kvCache)
                acc.backboneMs += nowMs() - t2
                acc.tokens += 1
                let ntok = Int(argMax(lg2).item(Int32.self))
                if forbidden.contains(ntok) {
                    finalizeTransition(&res, s, spec.padTokenId, forceStart)
                    return
                }
                toolTokens.append(ntok)
                if ntok == spec.toolCloseTokenId {
                    let raw = decodeText(toolTokens, keepSpecial: true)
                    guard let parsed = checkedToolCall(raw, delegateMode: layout.delegateMode) else {
                        finalizeTransition(&res, s, spec.padTokenId, forceStart)
                        return
                    }
                    res.toolCalls.append(parsed)
                    let shouldClose = spec.fusedCallAfterReply
                        && (s.activeReply == nil || !s.activeReply!.tokenIds.isEmpty || s.activeReply!.textFinished)
                    if shouldClose {
                        let (embC, fmsC) = fuseDecodeToken(s, spec.toolCloseTokenId)
                        acc.fusionMs += fmsC
                        let t3 = nowMs()
                        _ = forwardLast(embC, s.kvCache)
                        acc.backboneMs += nowMs() - t3
                        acc.tokens += 1
                        s.isOpen = false
                        finalizeTransition(&res, s, spec.imEndTokenId, forceStart)
                    } else {
                        finalizeTransition(&res, s, spec.toolCloseTokenId, forceStart)
                    }
                    return
                }
                if toolTokens.count >= s.maxToolTokens {
                    finalizeTransition(&res, s, spec.padTokenId, forceStart)
                    return
                }
                nextIn = ntok
            }
        }

        if !headerTail.isEmpty && tokenId == spec.imStartTokenId && !consumed {
            prepareExtra()
            var nextIn = spec.imStartTokenId
            for forced in headerTail {
                let (emb, fms) = fuseDecodeToken(s, nextIn)
                acc.fusionMs += fms
                let t2 = nowMs()
                _ = forwardLast(emb, s.kvCache)
                acc.backboneMs += nowMs() - t2
                acc.tokens += 1
                nextIn = forced
            }
            s.isOpen = true
            s.inHeader = true
            if decisionWithWord {
                let (emb, fms) = fuseDecodeToken(s, headerTail.last!)
                acc.fusionMs += fms
                let t2 = nowMs()
                let (_, lgW) = forwardLast(emb, s.kvCache)
                acc.backboneMs += nowMs() - t2
                acc.tokens += 1
                var w = lgW.asType(.float32).asArray(Float.self)
                w[spec.padTokenId] = -1e9
                let firstTok = Self.argmax(w)
                s.inHeader = false
                if firstTok == spec.toolOpenTokenId && spec.fusedCallAfterReply {
                    runToolBurst(firstTok)
                } else {
                    let reply = openNewReply(&res, s, forceStart: forceStart)
                    if firstTok == spec.imEndTokenId {
                        reply.textFinished = true
                        res.replyFinished = true
                        res.replyDoneReason = "eos"
                        res.replyText = ""
                        s.activeReply = nil
                        finalizeTransition(&res, s, firstTok, forceStart)
                    } else if firstTok == spec.toolOpenTokenId {
                        runToolBurst(firstTok)
                    } else {
                        reply.speechPending = false
                        reply.tokenIds.append(firstTok)
                        res.replyTokenId = firstTok
                        (res.replyTextDelta, res.replyText) = advanceReplyText(reply)
                        finalizeTransition(&res, s, firstTok, forceStart)
                    }
                }
            } else {
                finalizeTransition(&res, s, headerTail.last!, forceStart)
            }
        } else if tokenId == spec.toolOpenTokenId && !consumed {
            runToolBurst(spec.toolOpenTokenId)
        } else {
            finalizeTransition(&res, s, tokenId, forceStart)
        }

        if eos, let closed = s.activeReply {
            s.activeReply = nil
            res.replyId = closed.replyId
            res.replyFinished = true
            res.replyDoneReason = "session_end"
            res.replyText = decodeText(closed.tokenIds)
        }

        return res
    }

    /// One 80 ms frame; mirrors MLXThinkerStage.step_frame.
    public func step(
        _ s: ThinkerSession, encoderFrame: MLXArray?, blockRMS: Float, isListeningSpeech: Bool,
        isTalkingOverSpeech: Bool, hasTalker: Bool, eos: Bool
    ) -> ThinkerFrameResult {
        let tUnit = nowMs()
        debugFrame = s.frameIndex
        debugCounters.removeAll()
        guard let encoderFrame else {
            var res = ThinkerFrameResult(frameIndex: s.frameIndex, eos: eos, speechDelayFrames: spec.speechDelayFrames)
            if eos, let closed = s.activeReply {
                s.activeReply = nil
                res.replyId = closed.replyId
                res.replyFinished = true
                res.replyDoneReason = "session_end"
                res.replyText = decodeText(closed.tokenIds)
            }
            res.ms = nowMs() - tUnit
            return res
        }

        s.blockRms.append(blockRMS)
        s.blockListening.append(isListeningSpeech)
        s.blockTalkingOver.append(isTalkingOverSpeech)

        let hdt = heads.dtype
        var prefill: [MLXArray] = []
        var audioProjMs = 0.0, fusionMs = 0.0, backboneMs = 0.0, yieldMs = 0.0

        if s.positionCount == 0 {
            let tf = nowMs()
            let sysEmb = embedIds(s.systemIds).asType(hdt)
            let (fusedSys, projSys) = fuse(
                sysEmb, MLXArray.zeros(like: sysEmb), MLXArray.zeros([1, s.systemIds.count], dtype: .bool), history: nil)
            appendFusionHistory(s, projSys)
            fusionMs += nowMs() - tf
            prefill.append(fusedSys)
        }

        if !s.pendingInserts.isEmpty {
            let tf = nowMs()
            let flat = s.pendingInserts.flatMap { $0 }
            s.pendingInserts.removeAll()
            let insEmb = embedIds(flat).asType(hdt)
            let (fusedIns, projIns) = fuse(
                insEmb, MLXArray.zeros(like: insEmb), MLXArray.zeros([1, flat.count], dtype: .bool),
                history: s.fusionHistory)
            appendFusionHistory(s, projIns)
            fusionMs += nowMs() - tf
            prefill.append(fusedIns)
        }

        let tokenIn = s.prevTokenId
        let consumed = s.yieldConsumed
        if tokenIn == spec.imStartTokenId { s.isOpen = true }
        let isClosedSlot = !(s.isOpen || consumed) || (tokenIn == spec.padTokenId && !consumed)
        if tokenIn == spec.imEndTokenId || consumed { s.isOpen = false }

        let slotText = consumed
            ? heads.yieldControlEmbedding(hdt).reshaped(1, 1, -1)
            : embedIds([tokenIn]).asType(hdt)

        let tp = nowMs()
        let enc1d = encoderFrame.reshaped(-1).asType(.float32)
        let slotUser = heads.projectUser(enc1d.expandedDimensions(axis: 0)).expandedDimensions(axis: 0)
        eval(slotUser)
        audioProjMs += nowMs() - tp

        let tf = nowMs()
        let (fusedSlot, projSlot) = fuse(
            slotText, slotUser, MLXArray([isClosedSlot]).reshaped(1, 1), history: s.fusionHistory)
        appendFusionHistory(s, projSlot)
        fusionMs += nowMs() - tf
        prefill.append(fusedSlot)

        if s.replayBargeIn {
            s.recentUsers.append((s.frameIndex, slotUser, isClosedSlot))
            if s.recentUsers.count > recentUserHistoryFrames { s.recentUsers.removeFirst() }
        }

        let stepEmbeds = prefill.count == 1 ? prefill[0] : concatenated(prefill, axis: 1)
        s.positionCount += stepEmbeds.dim(1)

        let tb = nowMs()
        let (hiddenState, logits) = forwardLast(stepEmbeds, s.kvCache)
        backboneMs += nowMs() - tb

        let barge = s.pendingBargeFrames
        s.pendingBargeFrames = nil
        if consumed, let barge {
            let tf2 = nowMs()
            let replayU = concatenated(barge + [slotUser], axis: 1).asType(hdt)
            let rlen = replayU.dim(1)
            let pads = embedIds(Array(repeating: spec.padTokenId, count: rlen)).asType(hdt)
            let (fusedRep, projRep) = fuse(pads, replayU, MLXArray.ones([1, rlen], dtype: .bool), history: s.fusionHistory)
            appendFusionHistory(s, projRep)
            fusionMs += nowMs() - tf2
            s.positionCount += rlen
            let tb2 = nowMs()
            _ = forwardLast(fusedRep, s.kvCache)
            backboneMs += nowMs() - tb2
        }

        let ty = nowMs()
        let yr = heads.readoutYieldLogits(
            hiddenState, enc1d, history: s.yieldAudioHistory, isTextFrame: !isClosedSlot,
            readout: s.decodePreset.yieldReadout, nullLogitPenalty: s.yieldNullLogitPenalty)
        eval(yr.selected)
        debugPut("yield_logit", yr.selected)
        yieldMs += nowMs() - ty
        s.yieldAudioHistory = yr.audioHistory
        let yieldProb = Double(sigmoid(yr.selected).item(Float.self))

        var acc = FrameAcc(audioProjMs: audioProjMs, fusionMs: fusionMs, backboneMs: backboneMs, yieldMs: yieldMs)
        var res = decide(s, logits: logits, yieldProb: yieldProb, consumed: consumed, hasTalker: hasTalker, eos: eos,
                         acc: &acc, beforeExtra: nil)
        res.yieldProb = Float(res.yieldProbDouble)
        res.audioProjMs = acc.audioProjMs
        res.fusionWindowMs = acc.fusionMs
        res.backboneMs = acc.backboneMs
        res.yieldHeadMs = acc.yieldMs
        res.tokensGenerated = acc.tokens
        res.ms = nowMs() - tUnit
        return res
    }
}
