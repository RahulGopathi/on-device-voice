import Foundation

public let frameDurationMs = 80
let frameDurationSeconds = 0.08
let frameRoundingEpsilon = 1e-9

func secondsToFrameCount(_ s: Double) -> Int {
    if s <= 0 { return 0 }
    return Int((s / frameDurationSeconds - frameRoundingEpsilon).rounded(.up))
}

func distributeLookbackFrames(_ total: Int, _ layers: Int) -> [Int] {
    (0..<layers).map { total / layers + ($0 < total % layers ? 1 : 0) }
}

public struct YieldAudioSpec {
    public var audioDim = 1024, dim = 1024, windowFrames = 37, numLayers = 4, numHeads = 8, ffnMult = 4
    public var nullHidden = true, banded = true
}

public struct DecodePreset {
    public var yieldReadout = "null"
    public var yieldThreshold = 0.005
    public var yieldWindow = 3
    public var minUserSpeechFrames = 3
    public var yieldSpeechGraceFrames = 3
    public var startPadBias = -1.5
    public var biasWindowStartFrames = 10
    public var biasWindowEndFrames = 38
    public var eosThreshold = 0.8

    static let v3 = DecodePreset(
        yieldReadout: "real", yieldThreshold: 0.25, yieldWindow: 3, minUserSpeechFrames: 0,
        yieldSpeechGraceFrames: 0, startPadBias: -1.5, biasWindowStartFrames: 6, biasWindowEndFrames: 38)
    static let v4_1 = DecodePreset()

    /// Mirrors `DecodePresetSpec.with_overrides` (numeric keys plus yield_readout / bias_window).
    func withOverrides(_ o: [String: Any]) -> DecodePreset {
        var p = self
        if let r = o["yield_readout"] as? String {
            precondition(["real", "null", "either"].contains(r), "Unsupported yield_readout \(r)")
            p.yieldReadout = r
        }
        if let bw = o["bias_window"] as? [Any], bw.count == 2 {
            p.biasWindowStartFrames = Self.int(bw[0])!
            p.biasWindowEndFrames = Self.int(bw[1])!
        }
        if let v = Self.dbl(o["yield_threshold"]) { p.yieldThreshold = v }
        if let v = Self.int(o["yield_window"]) { p.yieldWindow = v }
        if let v = Self.int(o["min_user_speech_frames"]) { p.minUserSpeechFrames = v }
        if let v = Self.int(o["yield_speech_grace_frames"]) { p.yieldSpeechGraceFrames = v }
        if let v = Self.dbl(o["start_pad_bias"]) { p.startPadBias = v }
        if let v = Self.dbl(o["eos_threshold"]) { p.eosThreshold = v }
        return p
    }

    static func dbl(_ v: Any?) -> Double? {
        if let d = v as? Double { return d }
        if let i = v as? Int { return Double(i) }
        if let n = v as? NSNumber { return n.doubleValue }
        return nil
    }

    static func int(_ v: Any?) -> Int? {
        if let i = v as? Int { return i }
        if let d = v as? Double { return Int(d) }
        if let n = v as? NSNumber { return n.intValue }
        return nil
    }
}

public struct AmphionSpec {
    public let modelDir: URL
    public var hiddenSize = 2048
    public var vocabSize = 151936
    public var padTokenId = 151643
    public var imStartTokenId = 151644
    public var imEndTokenId = 151645
    public var toolOpenTokenId = 151657
    public var toolCloseTokenId = 151658
    public var speechDelayFrames = 1
    public var userFrameLag = 1
    public var encoderDim = 1024
    public var fusionDim = 1024
    public var fusionWindowFrames = 37
    public var openUserNorm = false
    public var yieldAudio: YieldAudioSpec?
    public var fusedCallAfterReply = true
    public var headerFrames = 0
    public var decodePreset = DecodePreset()
    public var frontendContractSha256: String?

    public var thinkerDir: URL {
        let d = modelDir.appendingPathComponent("thinker_mlx")
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: d.path, isDirectory: &isDir) && isDir.boolValue ? d : modelDir
    }
    public var duplexHeadsURL: URL { modelDir.appendingPathComponent("duplex_heads.safetensors") }
    public var frontendContractURL: URL { modelDir.appendingPathComponent("frontend_contract.json") }

    public init(modelDir: URL) throws {
        self.modelDir = modelDir
        let url = modelDir.appendingPathComponent("amphionlive.json")
        guard let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw BrainError.invalid("amphionlive.json")
        }
        func req(_ k: String) throws -> Int {
            guard let v = raw[k] as? Int else { throw BrainError.invalid("amphionlive.json \(k)") }
            return v
        }
        guard let mt = raw["model_type"] as? String, ["qwen3"].contains(mt) else {
            throw BrainError.invalid("model_type (only qwen3 is ported)")
        }
        hiddenSize = try req("hidden_size")
        vocabSize = try req("vocab_size")
        padTokenId = try req("pad_id")
        imStartTokenId = try req("im_start_id")
        imEndTokenId = try req("im_end_id")
        toolOpenTokenId = try req("tool_open_id")
        toolCloseTokenId = try req("tool_close_id")
        speechDelayFrames = raw["speech_delay_frames"] as? Int ?? 1
        userFrameLag = raw["user_frame_lag"] as? Int ?? 1
        encoderDim = raw["encoder_dim"] as? Int ?? 1024
        fusionDim = raw["fusion_dim"] as? Int ?? 1024
        fusionWindowFrames = raw["fusion_window_frames"] as? Int ?? 37
        openUserNorm = raw["open_user_norm"] as? Bool ?? false
        fusedCallAfterReply = raw["fused_call_after_reply"] as? Bool ?? true
        headerFrames = raw["header_frames"] as? Int ?? 0
        frontendContractSha256 = raw["frontend_contract_sha256"] as? String
        if let y = raw["yield_audio_config"] as? [String: Any] {
            var s = YieldAudioSpec()
            s.audioDim = y["audio_dim"] as? Int ?? 1024
            s.dim = y["dim"] as? Int ?? 1024
            s.windowFrames = y["window_frames"] as? Int ?? 37
            s.numLayers = y["num_layers"] as? Int ?? 4
            s.numHeads = y["num_heads"] as? Int ?? 8
            s.ffnMult = y["ffn_mult"] as? Int ?? 4
            s.nullHidden = y["null_hidden"] as? Bool ?? true
            s.banded = raw["yield_audio_banded"] as? Bool ?? true
            yieldAudio = s
        }
        let base = (yieldAudio?.nullHidden ?? false) ? DecodePreset.v4_1 : DecodePreset.v3
        decodePreset = (raw["decode_preset"] as? [String: Any]).map { base.withOverrides($0) } ?? base
    }
}
