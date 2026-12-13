// Trimmed from mlx-audio-swift Qwen3TTS.swift (ea001a1): loading + CustomVoice prefill only, no prints.
import Foundation
@preconcurrency import MLX
import MLXNN
import Tokenizers

final class Qwen3TTSModel {
    let config: Qwen3TTSModelConfig
    let talkerConfig: Qwen3TTSTalkerConfig
    let talker: Qwen3TTSTalkerForConditionalGeneration
    let speechTokenizer: Qwen3TTSSpeechTokenizer
    let tokenizer: Tokenizers.Tokenizer

    var sampleRate: Int { config.sampleRate }

    private init(config: Qwen3TTSModelConfig, talker: Qwen3TTSTalkerForConditionalGeneration,
                 speechTokenizer: Qwen3TTSSpeechTokenizer, tokenizer: Tokenizers.Tokenizer) {
        self.config = config
        self.talkerConfig = config.talkerConfig!
        self.talker = talker
        self.speechTokenizer = speechTokenizer
        self.tokenizer = tokenizer
    }

    static func load(modelDir: URL) throws -> Qwen3TTSModel {
        let config = try JSONDecoder().decode(
            Qwen3TTSModelConfig.self, from: Data(contentsOf: modelDir.appendingPathComponent("config.json")))
        guard let talkerConfig = config.talkerConfig else { throw VoiceError.badModel("talker_config missing") }
        let talker = Qwen3TTSTalkerForConditionalGeneration(config: talkerConfig)

        var allWeights = [String: MLXArray]()
        for file in try FileManager.default.contentsOfDirectory(at: modelDir, includingPropertiesForKeys: nil)
        where file.pathExtension == "safetensors" {
            allWeights.merge(try MLX.loadArrays(url: file)) { _, new in new }
        }
        let talkerWeights = Qwen3TTSTalkerForConditionalGeneration.sanitize(weights: allWeights)
        if config.quantization != nil || config.perLayerQuantization != nil {
            quantize(model: talker) { path, _ in
                guard talkerWeights["\(path).scales"] != nil else { return nil }
                if let per = config.perLayerQuantization, let q = per.quantization(layer: path) { return q.asTuple }
                return config.quantization?.asTuple
            }
        }
        try talker.update(parameters: ModuleParameters.unflattened(talkerWeights.map { ($0.key, $0.value) }), verify: .all)
        eval(talker.parameters())
        allWeights.removeAll()
        if ProcessInfo.processInfo.environment["AMPHION_FUSE"] == "1" {
            // Fused copies replace the separate weights, which are emptied so memory is not doubled.
            func fuse(_ m: Module, _ keys: [String], _ layers: [Linear]) -> FusedQProj? {
                guard let f = FusedQProj(layers) else { return nil }
                let empty = MLXArray.zeros([0])
                let p = keys.flatMap { k in ["weight", "scales", "biases"].map { ("\(k).\($0)", empty) } }
                try? m.update(parameters: ModuleParameters.unflattened(p), verify: .none)
                return f
            }
            for l in talker.model.layers {
                l.selfAttn.fusedQKV = fuse(l.selfAttn, ["q_proj", "k_proj", "v_proj"], [l.selfAttn.qProj, l.selfAttn.kProj, l.selfAttn.vProj])
                l.mlp.fusedGateUp = fuse(l.mlp, ["gate_proj", "up_proj"], [l.mlp.gateProj, l.mlp.upProj])
            }
            for l in talker.codePredictor.model.layers {
                l.selfAttn.fusedQKV = fuse(l.selfAttn, ["q_proj", "k_proj", "v_proj"], [l.selfAttn.qProj, l.selfAttn.kProj, l.selfAttn.vProj])
                l.mlp.fusedGateUp = fuse(l.mlp, ["gate_proj", "up_proj"], [l.mlp.gateProj, l.mlp.upProj])
            }
            Memory.clearCache()
        }

        let stDir = modelDir.appendingPathComponent("speech_tokenizer")
        var stConfig = try JSONDecoder().decode(
            Qwen3TTSTokenizerConfig.self, from: Data(contentsOf: stDir.appendingPathComponent("config.json")))
        stConfig.encoderConfig = nil
        let speechTokenizer = Qwen3TTSSpeechTokenizer(config: stConfig)
        var stWeights = [String: MLXArray]()
        for file in try FileManager.default.contentsOfDirectory(at: stDir, includingPropertiesForKeys: nil)
        where file.pathExtension == "safetensors" {
            stWeights.merge(try MLX.loadArrays(url: file)) { _, new in new }
        }
        let decoderOnly = Qwen3TTSSpeechTokenizer.sanitize(weights: stWeights).filter { !$0.key.hasPrefix("encoder_model.") }
        try speechTokenizer.update(parameters: ModuleParameters.unflattened(decoderOnly.map { ($0.key, $0.value) }), verify: .all)
        eval(speechTokenizer.parameters())

        let tokenizer = try loadTokenizer(modelDir: modelDir)
        return Qwen3TTSModel(config: config, talker: talker, speechTokenizer: speechTokenizer, tokenizer: tokenizer)
    }

    // Qwen3-TTS ships vocab.json + merges.txt only; swift-transformers needs tokenizer.json, built in a temp dir.
    private static func loadTokenizer(modelDir: URL) throws -> Tokenizers.Tokenizer {
        let fm = FileManager.default
        var folder = modelDir
        if !fm.fileExists(atPath: modelDir.appendingPathComponent("tokenizer.json").path) {
            folder = fm.temporaryDirectory.appendingPathComponent("amphion-voice-tokenizer", isDirectory: true)
            try? fm.removeItem(at: folder)
            try fm.createDirectory(at: folder, withIntermediateDirectories: true)
            let cfg = modelDir.appendingPathComponent("tokenizer_config.json")
            try Data(contentsOf: cfg).write(to: folder.appendingPathComponent("tokenizer_config.json"))
            try generateTokenizerJson(
                vocabPath: modelDir.appendingPathComponent("vocab.json"),
                mergesPath: modelDir.appendingPathComponent("merges.txt"),
                tokenizerConfigPath: cfg,
                outputPath: folder.appendingPathComponent("tokenizer.json"))
        }
        let sem = DispatchSemaphore(value: 0)
        var result: Result<Tokenizers.Tokenizer, Error> = .failure(VoiceError.badModel("tokenizer"))
        Task.detached {
            do { result = .success(try await AutoTokenizer.from(modelFolder: folder)) } catch { result = .failure(error) }
            sem.signal()
        }
        sem.wait()
        return try result.get()
    }

    /// Python `_prepare_generation_inputs(text, language, speaker)`: whole text in the prefill (non-streaming text).
    func prepareGenerationInputs(text: String, language: String, speaker: String?) -> (MLXArray, MLXArray) {
        let tc = talkerConfig
        let chatText = "<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n"
        let inputIds = MLXArray(tokenizer.encode(text: chatText).map { Int32($0) }).reshaped(1, -1)
        let textEmbed = talker.textProjection(talker.getTextEmbeddings()(inputIds))

        let ttsTokens = MLXArray(
            [Int32(config.ttsBosTokenId), Int32(config.ttsEosTokenId), Int32(config.ttsPadTokenId)]).reshaped(1, 3)
        let ttsEmbeds = talker.textProjection(talker.getTextEmbeddings()(ttsTokens))
        let ttsBosEmbed = ttsEmbeds[0..., 0 ..< 1, 0...]
        let ttsEosEmbed = ttsEmbeds[0..., 1 ..< 2, 0...]
        let ttsPadEmbed = ttsEmbeds[0..., 2 ..< 3, 0...]

        var speakerEmbed: MLXArray?
        if let speaker, let v = tc.spkId?[speaker.lowercased()] {
            speakerEmbed = talker.getInputEmbeddings()(MLXArray([Int32(v.intValue)]).reshaped(1, 1))
        }
        var languageId: Int?
        if language.lowercased() != "auto", let m = tc.codecLanguageId { languageId = m[language.lowercased()] }
        if ["chinese", "auto"].contains(language.lowercased()), let speaker,
           let d = tc.spkIsDialect?[speaker.lowercased()], d.isDialect, let name = d.dialectName,
           let id = tc.codecLanguageId?[name] {
            languageId = id
        }
        let codecPrefill: [Int32] = if let languageId {
            [Int32(tc.codecThinkId), Int32(tc.codecThinkBosId), Int32(languageId), Int32(tc.codecThinkEosId)]
        } else {
            [Int32(tc.codecNothinkId), Int32(tc.codecThinkBosId), Int32(tc.codecThinkEosId)]
        }
        var codecEmbed = talker.getInputEmbeddings()(MLXArray(codecPrefill).reshaped(1, -1))
        let codecEmbedSuffix = talker.getInputEmbeddings()(
            MLXArray([Int32(tc.codecPadId), Int32(tc.codecBosId)]).reshaped(1, 2))
        if let speakerEmbed {
            codecEmbed = concatenated(
                [codecEmbed, speakerEmbed.reshaped([1, 1, -1]).asType(codecEmbed.dtype), codecEmbedSuffix], axis: 1)
        } else {
            codecEmbed = concatenated([codecEmbed, codecEmbedSuffix], axis: 1)
        }

        let roleEmbed = textEmbed[0..., ..<3, 0...]
        let padCount = codecEmbed.dim(1) - 2
        let padEmbeds = broadcast(ttsPadEmbed, to: [1, padCount, ttsPadEmbed.dim(-1)])
        var combined = concatenated([padEmbeds, ttsBosEmbed], axis: 1)
        combined = combined + codecEmbed[0..., ..<(-1), 0...]
        var inputEmbeds = concatenated([roleEmbed, combined], axis: 1)
        let textAll = concatenated([textEmbed[0..., 3 ..< (textEmbed.dim(1) - 5), 0...], ttsEosEmbed], axis: 1)
        inputEmbeds = concatenated(
            [inputEmbeds, textAll + codecEmbedSuffix[0..., 0 ..< 1, 0...],
             ttsPadEmbed + codecEmbedSuffix[0..., 1 ..< 2, 0...]], axis: 1)
        return (inputEmbeds, ttsPadEmbed)
    }

    func tokenIds(_ text: String) -> [Int] { tokenizer.encode(text: text) }

    private static func generateTokenizerJson(
        vocabPath: URL, mergesPath: URL, tokenizerConfigPath: URL, outputPath: URL
    ) throws {
        let vocabDict = try JSONSerialization.jsonObject(with: Data(contentsOf: vocabPath)) as? [String: Int] ?? [:]
        let mergeLines = try String(contentsOf: mergesPath, encoding: .utf8).components(separatedBy: .newlines)
            .filter { !$0.isEmpty && !$0.hasPrefix("#") }
        var addedTokens = [[String: Any]]()
        if let d = try? Data(contentsOf: tokenizerConfigPath),
           let cfg = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
           let dec = cfg["added_tokens_decoder"] as? [String: [String: Any]] {
            for (idStr, info) in dec {
                guard let id = Int(idStr), let content = info["content"] as? String else { continue }
                addedTokens.append([
                    "id": id, "content": content,
                    "single_word": info["single_word"] as? Bool ?? false,
                    "lstrip": info["lstrip"] as? Bool ?? false,
                    "rstrip": info["rstrip"] as? Bool ?? false,
                    "normalized": info["normalized"] as? Bool ?? false,
                    "special": info["special"] as? Bool ?? true,
                ])
            }
            addedTokens.sort { ($0["id"] as? Int ?? 0) < ($1["id"] as? Int ?? 0) }
        }
        let json: [String: Any] = [
            "version": "1.0", "truncation": NSNull(), "padding": NSNull(), "added_tokens": addedTokens,
            "normalizer": ["type": "NFC"] as [String: Any],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split",
                     "pattern": ["Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"],
                     "behavior": "Isolated", "invert": false] as [String: Any],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false] as [String: Any],
                ] as [[String: Any]],
            ] as [String: Any],
            "post_processor": NSNull(),
            "decoder": ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false] as [String: Any],
            "model": [
                "type": "BPE", "dropout": NSNull(), "unk_token": NSNull(), "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocabDict, "merges": mergeLines,
            ] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: outputPath)
    }
}

enum VoiceError: Error { case badModel(String) }
