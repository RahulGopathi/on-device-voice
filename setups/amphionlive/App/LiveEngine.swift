import AmphionBrain
import AmphionEar
import AmphionVoice
import AVFoundation
import Foundation
import MLX

// Swift port of AmphionLiveMLXEngine.step_float32_frame plus the real-time loop of emulate/runtime.py's Live.
final class LiveEngine {
    struct Step {
        var textDelta = "", replyStarted = false, replyFinished = false, yieldFired = false
        var pcm: [Float] = []
        var ms = 0.0, earMs = 0.0, brainMs = 0.0, voiceMs = 0.0
        var yieldProb: Float = 0, talkingOver = false, listening = false, rms: Float = 0
    }

    let ear: AmphionEar
    let brain: AmphionThinker
    let voice: AmphionVoice
    var earS: EarSession
    var brainS: ThinkerSession
    var voiceS: VoiceSession

    init(bundle: URL, brainDir: URL? = nil, voiceDir: URL, instructions: String, basePrompt: Bool, decode: [String: Double]) throws {
        ear = try AmphionEar(encoderDir: bundle.appendingPathComponent("encoder"), quantizeBits: 8,
                             weightsFile: bundle.appendingPathComponent("encoder/ear_q8.safetensors"))
        brain = try AmphionThinker(bundleDir: brainDir ?? bundle)
        voice = try AmphionVoice(modelDir: voiceDir, defaultVoice: "serena", useNumberWords: true)
        earS = ear.newSession()
        brainS = brain.newSession(instructions: instructions, basePrompt: basePrompt, decodeOverrides: decode)
        voiceS = voice.newSession()
    }

    func step(_ pcm: [Float]) -> Step {
        let t0 = CFAbsoluteTimeGetCurrent()
        let e = ear.step(earS, pcm: pcm)
        let th = brain.step(brainS, encoderFrame: e.encoderFrame, blockRMS: e.blockRMS,
                            isListeningSpeech: e.isListeningSpeech, isTalkingOverSpeech: e.isTalkingOverSpeech,
                            hasTalker: true, eos: false)
        let tk = voice.step(voiceS, TalkerFrameInput(
            frameIndex: th.frameIndex, eos: false, replyId: th.replyId, replyStarted: th.replyStarted,
            replyForced: th.replyForced, speechDelayFrames: th.speechDelayFrames, replyTokenId: th.replyTokenId,
            replyTextDelta: th.replyTextDelta, replyText: th.replyText, replyFinished: th.replyFinished,
            replyDoneReason: th.replyDoneReason, previousReplyFinished: th.previousReplyFinished,
            previousReplyId: th.previousReplyId, previousReplyText: th.previousReplyText,
            previousReplyDoneReason: th.previousReplyDoneReason, yieldFired: th.yieldFired, yieldProb: th.yieldProb))
        var finished = th.replyFinished
        if th.replyFinished && th.replyDoneReason == "eos" && !th.yieldFired && brainS.activeReplyIsOpen { finished = false }
        if tk.replyDoneReason == "eos" { if brain.finishSpokenReply(brainS) != nil { finished = true } }
        else if tk.replyDoneReason == "yield" || tk.replyDoneReason == "session_end" { _ = brain.finishSpokenReply(brainS) }
        return Step(textDelta: th.replyTextDelta, replyStarted: th.replyStarted, replyFinished: finished,
                    yieldFired: th.yieldFired, pcm: tk.pcm, ms: (CFAbsoluteTimeGetCurrent() - t0) * 1000,
                    earMs: e.ms, brainMs: th.ms, voiceMs: tk.ms, yieldProb: th.yieldProb, talkingOver: e.isTalkingOverSpeech, listening: e.isListeningSpeech, rms: Float(e.blockRMS))
    }
}

extension LiveEngine {
    // Catch-up: frames that piled up go through the brain in one exact batched pass, then the voice per frame.
    // The voice's "reply finished" reaches the brain after the batch instead of the next frame.

    func stepMany(_ pcms: [[Float]]) -> [Step] {
        if pcms.count == 1 { return [step(pcms[0])] }
        let t0 = CFAbsoluteTimeGetCurrent()
        let es = pcms.map { ear.step(earS, pcm: $0) }
        let te = CFAbsoluteTimeGetCurrent()
        let ths = brain.stepBatch(brainS, frames: es.map { ($0.encoderFrame, $0.blockRMS, $0.isListeningSpeech, $0.isTalkingOverSpeech) },
                                  hasTalker: true)
        let tb = CFAbsoluteTimeGetCurrent()
        var out: [Step] = []
        for (e, th) in zip(es, ths) {
            let tv = CFAbsoluteTimeGetCurrent()
            let tk = voice.step(voiceS, TalkerFrameInput(
                frameIndex: th.frameIndex, eos: false, replyId: th.replyId, replyStarted: th.replyStarted,
                replyForced: th.replyForced, speechDelayFrames: th.speechDelayFrames, replyTokenId: th.replyTokenId,
                replyTextDelta: th.replyTextDelta, replyText: th.replyText, replyFinished: th.replyFinished,
                replyDoneReason: th.replyDoneReason, previousReplyFinished: th.previousReplyFinished,
                previousReplyId: th.previousReplyId, previousReplyText: th.previousReplyText,
                previousReplyDoneReason: th.previousReplyDoneReason, yieldFired: th.yieldFired, yieldProb: th.yieldProb))
            var finished = th.replyFinished
            if th.replyFinished && th.replyDoneReason == "eos" && !th.yieldFired && brainS.activeReplyIsOpen { finished = false }
            if tk.replyDoneReason == "eos" { if brain.finishSpokenReply(brainS) != nil { finished = true } }
            else if tk.replyDoneReason == "yield" || tk.replyDoneReason == "session_end" { _ = brain.finishSpokenReply(brainS) }
            out.append(Step(textDelta: th.replyTextDelta, replyStarted: th.replyStarted, replyFinished: finished,
                            yieldFired: th.yieldFired, pcm: tk.pcm,
                            ms: ((tb - t0) * 1000) / Double(pcms.count) + (CFAbsoluteTimeGetCurrent() - tv) * 1000,
                            earMs: e.ms, brainMs: (tb - te) * 1000 / Double(pcms.count), voiceMs: tk.ms, yieldProb: th.yieldProb, talkingOver: e.isTalkingOverSpeech, listening: e.isListeningSpeech, rms: Float(e.blockRMS)))
        }
        return out
    }
}
