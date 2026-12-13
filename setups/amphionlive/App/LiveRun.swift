import AmphionVoice
import AVFoundation
import Foundation
import MLX

// Speaker output for the assistant's voice (24 kHz) with level meters.
// `mic`: live microphone with the iPhone's echo cancellation, delivered as 80 ms frames at 16 kHz.
// `lead`: seconds of assistant voice to gather before playing after a silence or an underrun (0 = play at once).
final class AudioOut {
    let engine = AVAudioEngine()
    let you = AVAudioPlayerNode(), model = AVAudioPlayerNode()
    let youFmt = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
    let modelFmt = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
    private let lock = NSLock()
    private var modelUntil = 0.0
    private var pending: [Float] = []
    var lead = 0.0
    private(set) var scheduledS = 0.0, droppedS = 0.0, playedS = 0.0, holds = 0
    private var cutS = 0.0
    private(set) var modelChunks = 0
    var onLevels: ((Float, Float) -> Void)?
    var onMic: (([Float]) -> Void)?
    private var youLevel: Float = 0, modelLevel: Float = 0
    private var micAcc: [Float] = []

    init(mic: Bool = false) throws {
        let session = AVAudioSession.sharedInstance()
        if mic {
            try session.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker, .allowBluetoothHFP])
        } else {
            try session.setCategory(.playback)
        }
        try session.setActive(true)
        if mic { try engine.inputNode.setVoiceProcessingEnabled(true) }
        for (n, f) in [(you, youFmt), (model, modelFmt)] {
            engine.attach(n)
            engine.connect(n, to: engine.mainMixerNode, format: f)
        }
        for (n, isYou) in [(you, true), (model, false)] where !(mic && isYou) {
            n.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] b, _ in
                guard let self else { return }
                let r = Self.rms(b.floatChannelData![0], Int(b.frameLength))
                if isYou { self.youLevel = r } else { self.modelLevel = r }
                self.onLevels?(self.youLevel, self.modelLevel)
            }
        }
        if mic { installMic() }
        NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { [weak self] _ in
            guard let self else { return }
            self.restarts += 1
            self.engine.stop()
            for (n, f) in [(self.you, self.youFmt), (self.model, self.modelFmt)] {
                self.engine.disconnectNodeOutput(n)
                self.engine.connect(n, to: self.engine.mainMixerNode, format: f)
            }
            try? self.engine.start(); self.you.play(); self.model.play()
            if mic { try? AVAudioSession.sharedInstance().overrideOutputAudioPort(.speaker) }
        }
        try engine.start()
        if mic { try session.overrideOutputAudioPort(.speaker) }
        you.play()
        model.play()
    }

    private(set) var micInfo = ""
    private(set) var micFrames = 0, micTaps = 0, restarts = 0
    private let sink = AVAudioMixerNode()

    private func installMic() {
        let input = engine.inputNode
        let inFmt = input.outputFormat(forBus: 0)
        let step = inFmt.sampleRate / 16000
        micInfo = String(format: "mic %.0f Hz, %d ch", inFmt.sampleRate, inFmt.channelCount)
        engine.attach(sink)
        engine.connect(input, to: sink, format: inFmt)
        engine.connect(sink, to: engine.mainMixerNode, format: nil)
        sink.outputVolume = 0
        var phase = 0.0
        input.installTap(onBus: 0, bufferSize: 1024, format: inFmt) { [weak self] b, _ in
            guard let self, let ch = b.floatChannelData else { return }
            self.micTaps += 1
            let x = ch[0], n = Int(b.frameLength)
            var out: [Float] = []
            while phase + step <= Double(n) {
                let i = Int(phase), j = min(Int(phase + step), n)
                var s: Float = 0
                for k in i..<j { s += x[k] }
                out.append(s / Float(max(j - i, 1)))
                phase += step
            }
            phase -= Double(n)
            self.micAcc += out
            if !out.isEmpty { self.youLevel = sqrt(out.reduce(0) { $0 + $1 * $1 } / Float(out.count)) }
            self.onLevels?(self.youLevel, self.modelLevel)
            while self.micAcc.count >= 1280 {
                self.micFrames += 1
                self.onMic?(Array(self.micAcc.prefix(1280)))
                self.micAcc.removeFirst(1280)
            }
        }
    }

    private static func rms(_ c: UnsafeMutablePointer<Float>, _ k: Int) -> Float {
        var s: Float = 0
        for i in 0..<k { s += c[i] * c[i] }
        return sqrt(s / Float(max(k, 1)))
    }

    func playYou(_ x: [Float]) { you.scheduleBuffer(buffer(x, youFmt)) }

    func playModel(_ x: [Float], now: Double) {
        guard !x.isEmpty else { return }
        lock.lock()
        var y = x
        if lead > 0 && modelUntil < now {
            if pending.isEmpty { holds += 1 }
            pending += x
            if Double(pending.count) / 24000 < lead { lock.unlock(); return }
            y = pending; pending = []
        }
        schedule(y, now: now)
        lock.unlock()
    }

    func flushModel(now: Double) {
        lock.lock()
        if !pending.isEmpty { schedule(pending, now: now); pending = [] }
        lock.unlock()
    }

    private func schedule(_ y: [Float], now: Double) {
        if modelUntil < now { modelChunks += 1 }
        let d = Double(y.count) / 24000
        modelUntil = max(modelUntil, now) + d
        scheduledS += d
        model.scheduleBuffer(buffer(y, modelFmt), completionCallbackType: .dataPlayedBack) { [weak self] _ in
            guard let self else { return }
            self.lock.lock(); self.playedS += d; self.lock.unlock()
        }
    }

    func clearModel(now: Double) {
        lock.lock()
        droppedS += Double(pending.count) / 24000 + max(0, modelUntil - now)
        cutS += max(0, modelUntil - now)
        modelUntil = now; pending = []
        lock.unlock()
        model.stop()
        model.play()
    }

    // Seconds of the assistant's voice that have come out of the speaker so far.
    func heard(now: Double) -> Double { lock.lock(); defer { lock.unlock() }; return scheduledS - cutS - max(0, modelUntil - now) }

    var counts: (Double, Double, Double, Int) { lock.lock(); defer { lock.unlock() }; return (scheduledS, droppedS, playedS, holds) }

    var routeInfo: String {
        let r = AVAudioSession.sharedInstance().currentRoute
        return "out " + r.outputs.map { $0.portType.rawValue }.joined(separator: ",") + " in " + r.inputs.map { $0.portType.rawValue }.joined(separator: ",")
            + " playing \(model.isPlaying) chunks \(modelChunks) running \(engine.isRunning) restarts \(restarts) vol \(engine.mainMixerNode.outputVolume)"
    }

    func modelTalking(now: Double) -> Bool { lock.lock(); defer { lock.unlock() }; return modelUntil > now }
    func modelQuietFor(_ s: Double, now: Double) -> Bool { lock.lock(); defer { lock.unlock() }; return now - modelUntil > s }

    private func buffer(_ x: [Float], _ f: AVAudioFormat) -> AVAudioPCMBuffer {
        let b = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: AVAudioFrameCount(x.count))!
        b.frameLength = AVAudioFrameCount(x.count)
        x.withUnsafeBufferPointer { b.floatChannelData![0].update(from: $0.baseAddress!, count: x.count) }
        return b
    }
}

// The real-time run: mic frames wait in the inbox; a worker runs the model on them as fast as it can,
// batching frames that piled up (exact), and plays the voice.
final class LiveRun {
    let engine: LiveEngine
    let out: AudioOut
    let state: TalkState
    let t0 = CFAbsoluteTimeGetCurrent()
    private var inbox: [(Double, [Float])] = []
    private let inboxLock = NSLock()
    private var frameMs: [Double] = []
    let maxBatch = 4, minBatch = 3

    init(engine: LiveEngine, out: AudioOut, state: TalkState) {
        self.engine = engine; self.out = out; self.state = state
    }

    func now() -> Double { CFAbsoluteTimeGetCurrent() - t0 }

    func worker() {
        while true {
            inboxLock.lock()
            if inbox.count < minBatch && inbox.first.map({ now() - $0.0 < 0.2 }) ?? true { inboxLock.unlock(); usleep(1000); continue }
            let take = Array(inbox.prefix(maxBatch))
            inbox.removeFirst(take.count)
            inboxLock.unlock()
            guard let arrived = take.first?.0 else { usleep(1000); continue }
            for s in engine.stepMany(take.map { $0.1 }) {
                let t = now()
                frameMs.append(s.ms); if frameMs.count > 1200 { frameMs.removeFirst(600) }
                if s.yieldFired { out.clearModel(now: t); DispatchQueue.main.async { self.state.markModelCut() } }
                if s.replyStarted { DispatchQueue.main.async { self.state.startModel() } }
                out.playModel(s.pcm, now: t)
                if !s.textDelta.isEmpty { DispatchQueue.main.async { self.state.appendModel(s.textDelta) } }
                if s.replyFinished { out.flushModel(now: t) }
                if frameMs.count % 12 == 0 {
                    let recent = frameMs.suffix(12).sorted()[6]
                    let mem = Double(GPU.activeMemory + GPU.cacheMemory) / 1e9
                    let lag = t - arrived
                    DispatchQueue.main.async { self.state.frameMs = recent; self.state.lagS = lag; self.state.memoryGB = mem }
                }
            }
        }
    }

    func feed(_ frame: [Float]) { inboxLock.lock(); inbox.append((now(), frame)); inboxLock.unlock() }
    func listen() { Thread { self.worker() }.start() }
}
