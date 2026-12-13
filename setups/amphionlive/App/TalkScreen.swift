import AVFoundation
import MLX
import SwiftUI

// Talk to the model through the mic, live. Models are copied into Documents/ by run.sh.
enum TalkRunner {
    static let models = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    static let role = "You are AmphionLive, a voice assistant that runs entirely on this iPhone with no internet connection. You are full-duplex: you hear the user clearly, even while you are speaking. When the user interrupts you, you stop talking right away, listen, and answer their new request, building on what you were just saying. Short sounds like 'mm-hm' or 'yeah' only mean they are listening, so you keep going. Answer in one or two short, friendly spoken sentences."
    static let decode: [String: Double] = ["yield_threshold": 0.001, "yield_window": 8, "min_user_speech_frames": 3, "yield_speech_grace_frames": 3]

    static func start(state: TalkState) {
        AVAudioApplication.requestRecordPermission { ok in
            guard ok else { DispatchQueue.main.async { state.status = "Microphone access is off (Settings › AmphionLive)" }; return }
            Thread {
                do {
                    MLX.GPU.set(cacheLimit: 384 * 1_048_576)
                    DispatchQueue.main.async { state.status = "Loading model…" }
                    let bundle = models.appendingPathComponent("bundle")
                    guard FileManager.default.fileExists(atPath: bundle.path) else {
                        DispatchQueue.main.async { state.status = "No models on the phone yet: run ./run.sh amphionlive on the Mac" }; return
                    }
                    let eng = try LiveEngine(bundle: bundle, voiceDir: models.appendingPathComponent("voice"),
                                             instructions: role, basePrompt: true, decode: decode)
                    var audio: AudioOut?
                    while audio == nil {
                        do { audio = try AudioOut(mic: true) } catch {
                            // iOS refuses the mic while a call (or another voice app) holds it; retry until it is free.
                            print("TALK audio busy: \(error)")
                            DispatchQueue.main.async { state.status = "Microphone busy (on a call?) · starts when it's free" }
                            sleep(2)
                        }
                    }
                    let out = audio!
                    out.lead = 0.5
                    let run = LiveRun(engine: eng, out: out, state: state)
                    out.onLevels = { y, m in DispatchQueue.main.async { state.youLevel = y; state.modelLevel = m } }
                    out.onMic = { run.feed($0) }
                    run.listen()
                    DispatchQueue.main.async {
                        state.status = "Listening · say something"; state.running = true
                        state.onSmooth = { out.lead = $0 ? 0.5 : 0 }
                    }
                } catch {
                    print("TALK error \(error)")
                    DispatchQueue.main.async { state.status = "Error: \(error.localizedDescription)" }
                }
            }.start()
        }
    }
}

struct TalkScreen: View {
    @StateObject private var state = TalkState()
    @StateObject private var links = Links()
    var body: some View {
        TalkView(state: state, links: links)
            .onAppear { UIApplication.shared.isIdleTimerDisabled = true; TalkRunner.start(state: state) }
    }
}
