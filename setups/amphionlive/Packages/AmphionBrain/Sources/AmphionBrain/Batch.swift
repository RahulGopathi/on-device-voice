import Foundation
import MLX

public typealias ThinkerBatchFrame = (encoderFrame: MLXArray?, blockRMS: Float, isListeningSpeech: Bool, isTalkingOverSpeech: Bool)

private func rows(_ a: MLXArray, end: Int, keep: Int) -> MLXArray { a[0..., max(0, end - keep) ..< end, 0...] }

extension AmphionThinker {
    /// Same results as step() per frame (eos false). While the brain listens it runs one backbone pass over
    /// all frames, speculating that each emits pad; a frame that does not rolls the cache back and goes on exactly.
    public func stepBatch(_ s: ThinkerSession, frames: [ThinkerBatchFrame], hasTalker: Bool) -> [ThinkerFrameResult] {
        var out: [ThinkerFrameResult] = []
        out.reserveCapacity(frames.count)
        var i = 0
        while i < frames.count {
            var n = 0
            if canSpeculate(s) {
                while i + n < frames.count && n < 8 && frames[i + n].encoderFrame != nil { n += 1 }
            }
            if n >= 2 {
                let r = speculate(s, Array(frames[i ..< i + n]), hasTalker: hasTalker)
                out += r
                i += r.count
            } else {
                let f = frames[i]
                out.append(step(s, encoderFrame: f.encoderFrame, blockRMS: f.blockRMS, isListeningSpeech: f.isListeningSpeech,
                                isTalkingOverSpeech: f.isTalkingOverSpeech, hasTalker: hasTalker, eos: false))
                i += 1
            }
        }
        return out
    }

    /// Next slot input is pad over closed user audio, the only input a speculated frame can have.
    func canSpeculate(_ s: ThinkerSession) -> Bool {
        s.positionCount > 0 && s.pendingInserts.isEmpty && !s.yieldConsumed && s.pendingBargeFrames == nil
            && s.prevTokenId == spec.padTokenId
    }

    func speculate(_ s: ThinkerSession, _ frames: [ThinkerBatchFrame], hasTalker: Bool) -> [ThinkerFrameResult] {
        let t0 = nowMs()
        let n = frames.count
        let hdt = heads.dtype
        let base = s.kvLength
        precondition(base == s.positionCount)
        var shared = FrameAcc()

        let tp = nowMs()
        let encs = frames.map { $0.encoderFrame!.reshaped(-1).asType(.float32) }
        let keepY = (spec.yieldAudio?.windowFrames ?? 1) - 1
        let fullHistories = fusionHistoryLen > 0 && s.fusionHistory?.dim(1) == fusionHistoryLen
            && (heads.audioYieldHead == nil || (keepY > 0 && s.yieldAudioHistory?.dim(1) == keepY))
        let rowsHeads = batchHeads && fullHistories
        let encStack = stacked(encs, axis: 0)
        let users: [MLXArray]
        if rowsHeads {
            let u = heads.projectUserRows(encStack)
            users = (0 ..< n).map { u[$0 ..< $0 + 1].expandedDimensions(axis: 0) }
        } else {
            users = encs.map { heads.projectUser($0.expandedDimensions(axis: 0)).expandedDimensions(axis: 0) }
        }
        eval(users)
        shared.audioProjMs = nowMs() - tp

        let tf = nowMs()
        let padText = embedIds([spec.padTokenId]).asType(hdt)
        let closed1 = MLXArray([true]).reshaped(1, 1)
        var fusionSnaps: [MLXArray?] = []
        let fusedAll: MLXArray
        if rowsHeads {
            let h0 = s.fusionHistory!
            let (f, p) = heads.fuseClosedRows(concatenated(users, axis: 1).reshaped(n, -1), padText: padText, history: h0)
            fusedAll = f
            let full = concatenated([h0.asType(p.dtype), p], axis: 1)
            fusionSnaps = (0 ..< n).map { k in rows(full, end: fusionHistoryLen + k + 1, keep: fusionHistoryLen) }
        } else {
            var fs: [MLXArray] = []
            for k in 0 ..< n {
                let (f, p) = fuse(padText, users[k], closed1, history: s.fusionHistory)
                appendFusionHistory(s, p)
                fs.append(f)
                fusionSnaps.append(s.fusionHistory)
            }
            fusedAll = concatenated(fs, axis: 1)
        }
        shared.fusionMs = nowMs() - tf

        let tb = nowMs()
        let h = lm.model(embeddings: fusedAll.asType(embedDtype), cache: s.kvCache, exactRows: exactRows)
        let lgAll = lm.logits(h, exactRows: exactRows)
        eval(h, lgAll)
        shared.backboneMs = nowMs() - tb

        let ty = nowMs()
        let hidden = h[0]
        var ysel: [MLXArray] = []
        var ysnaps: [MLXArray?] = []
        let h0y = s.yieldAudioHistory
        if rowsHeads {
            let (lg, seq) = heads.yieldRealRows(hidden, encStack, history: h0y)
            ysel = (0 ..< n).map { lg[$0] }
            let h0n = h0y?.dim(1) ?? 0
            ysnaps = (0 ..< n).map { k in seq.map { rows($0, end: h0n + k + 1, keep: keepY) } }
        } else {
            var hist = h0y
            for k in 0 ..< n {
                let yr = heads.readoutYieldLogits(
                    hidden[k], encs[k], history: hist, isTextFrame: false,
                    readout: s.decodePreset.yieldReadout, nullLogitPenalty: s.yieldNullLogitPenalty)
                hist = yr.audioHistory
                ysel.append(yr.selected)
                ysnaps.append(hist)
            }
        }
        let yprobs = ysel.map { sigmoid($0) }
        eval(yprobs)
        shared.yieldMs = nowMs() - ty

        var results: [ThinkerFrameResult] = []
        for k in 0 ..< n {
            let f = frames[k]
            s.blockRms.append(f.blockRMS)
            s.blockListening.append(f.isListeningSpeech)
            s.blockTalkingOver.append(f.isTalkingOverSpeech)
            s.fusionHistory = fusionSnaps[k]
            s.yieldAudioHistory = ysnaps[k]
            s.positionCount = base + k + 1
            if s.replayBargeIn {
                s.recentUsers.append((s.frameIndex, users[k], true))
                if s.recentUsers.count > recentUserHistoryFrames { s.recentUsers.removeFirst() }
            }
            let lg = lgAll[0, k]
            onForward?(1, lg)
            var acc = FrameAcc()
            var extra = false
            let keepTo = base + k + 1
            var r = decide(
                s, logits: lg, yieldProb: Double(yprobs[k].item(Float.self)), consumed: false, hasTalker: hasTalker,
                eos: false, acc: &acc,
                beforeExtra: {
                    extra = true
                    for c in s.kvCache { c.truncate(to: keepTo) }
                })
            r.yieldProb = Float(r.yieldProbDouble)
            r.tokensGenerated = acc.tokens
            r.fusionWindowMs = acc.fusionMs
            r.backboneMs = acc.backboneMs
            results.append(r)
            let held = s.prevTokenId == spec.padTokenId && !s.yieldConsumed && s.pendingBargeFrames == nil && !extra
            if !held {
                if !extra { for c in s.kvCache { c.truncate(to: keepTo) } }
                break
            }
        }

        s.batchPasses += 1
        s.batchedFrames += results.count
        s.rolledBackPositions += n - results.count
        let m = Double(results.count)
        let total = nowMs() - t0
        for i in results.indices {
            results[i].audioProjMs = shared.audioProjMs / m
            results[i].fusionWindowMs += shared.fusionMs / m
            results[i].backboneMs += shared.backboneMs / m
            results[i].yieldHeadMs = shared.yieldMs / m
            results[i].ms = total / m
        }
        return results
    }

    /// Debug: median ms of one n-position backbone pass (with lm head) vs n one-position passes, after `context` positions.
    public func benchBackbone(n: Int, context: Int, reps: Int, exact: Bool = true) -> (batchMs: Double, singleMs: Double) {
        let cache = lm.makeCache()
        var done = 0
        while done < context {
            let c = min(512, context - done)
            let hh = lm.model(embeddings: embedIds(Array(repeating: spec.imStartTokenId, count: c)).asType(embedDtype), cache: cache)
            eval(hh)
            done += c
        }
        let x = embedIds(Array(repeating: spec.padTokenId, count: n)).asType(embedDtype)
        eval(x)
        var tB: [Double] = [], tS: [Double] = []
        for _ in 0 ..< reps {
            let t1 = nowMs()
            let hb = lm.model(embeddings: x, cache: cache, exactRows: exact)
            let lb = lm.logits(hb, exactRows: exact)
            eval(hb, lb)
            tB.append(nowMs() - t1)
            for c in cache { c.truncate(to: context) }
            let t2 = nowMs()
            for j in 0 ..< n {
                let hs = lm.model(embeddings: x[0..., j ..< j + 1, 0...], cache: cache)
                let ls = lm.logits(hs)
                eval(hs, ls)
            }
            tS.append(nowMs() - t2)
            for c in cache { c.truncate(to: context) }
        }
        func med(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }
        return (med(tB), med(tS))
    }

    /// Debug: median ms of the duplex heads (user projection, fusion, yield head) for n frames, one by one vs batched.
    public func benchHeads(n: Int, reps: Int) -> (perFrameMs: Double, batchedMs: Double) {
        let hdt = heads.dtype
        let encs = (0 ..< n).map { _ in MLXRandom.normal([spec.encoderDim]) }
        let hid = MLXRandom.normal([n, spec.hiddenSize]).asType(embedDtype)
        let fh0 = MLXRandom.normal([1, fusionHistoryLen, spec.fusionDim])
        let yh0: MLXArray? = spec.yieldAudio.map { MLXRandom.normal([1, $0.windowFrames - 1, $0.dim]) }
        let padText = embedIds([spec.padTokenId]).asType(hdt)
        eval(encs + [hid, fh0, padText])
        var tS: [Double] = [], tB: [Double] = []
        for _ in 0 ..< reps {
            let t1 = nowMs()
            var fh: MLXArray = fh0, yh = yh0
            var outs: [MLXArray] = []
            for k in 0 ..< n {
                let u = heads.projectUser(encs[k].expandedDimensions(axis: 0)).expandedDimensions(axis: 0)
                let (f, p) = heads.fusion(padText, u, MLXArray([true]).reshaped(1, 1), history: fh)
                let c = concatenated([fh, p], axis: 1)
                fh = c[0..., 1..., 0...]
                let yr = heads.readoutYieldLogits(hid[k], encs[k], history: yh, isTextFrame: false, readout: "real", nullLogitPenalty: 0)
                yh = yr.audioHistory
                outs += [f, yr.selected]
            }
            eval(outs)
            tS.append(nowMs() - t1)
            let t2 = nowMs()
            let e = stacked(encs, axis: 0)
            let u = heads.projectUserRows(e)
            let (f, _) = heads.fuseClosedRows(u, padText: padText, history: fh0)
            let (yl, _) = heads.yieldRealRows(hid, e, history: yh0)
            eval(f, yl)
            tB.append(nowMs() - t2)
        }
        func med(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }
        return (med(tS) / Double(n), med(tB))
    }
}
