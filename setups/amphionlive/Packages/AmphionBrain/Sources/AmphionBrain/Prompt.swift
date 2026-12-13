import Foundation

/// Port of spec.py FrontendContract + SessionPromptLayout for sessions without tools.
final class SessionPromptLayout {
    let tokenizer: BrainTokenizer
    let protocolName: String
    let systemPrompt: String
    let qaSystemPrompt: String
    let delegateMode: String?
    let chineseSystemPrompts: [String: String]
    let delegationPromptsV51: [String: String]
    let headerIds: [Int]

    static let defaultChinese: [String: String] = [
        "You are a helpful voice assistant. You talk with the user by voice and answer their questions directly.":
            "你是一名乐于助人的语音助手。你通过语音与用户交谈，直接回答用户的问题。",
    ]
    static let defaultDelegation: [String: String] = [
        "en": "You are a voice agent. You talk with the user; a background coding agent does the work in their workspace.\nUse an available frontend tool when it directly and fully satisfies the user's request. Use delegate for workspace tasks, and for looking things up (the web, live or recent information, specific facts, or anything the user asks to search), when the available frontend tools cannot fully handle them. Follow each tool's description and input schema.",
        "zh": "你是一个语音智能体。你负责和用户对话，后台的编程智能体在用户的工作区里完成实际工作。\n当某个可用的前端工具能直接、完整地满足用户的请求时，使用该工具。可用的前端工具无法完整处理的工作区任务，以及需要查找的信息（网上、实时或最新的信息、具体事实，或用户要求搜索的内容），使用 delegate。按照每个工具的描述和输入 schema 调用。",
    ]

    init(tokenizer: BrainTokenizer, spec: AmphionSpec) throws {
        self.tokenizer = tokenizer
        guard let c = try JSONSerialization.jsonObject(with: Data(contentsOf: spec.frontendContractURL)) as? [String: Any],
              let sp = c["system_prompt"] as? String, let qa = c["qa_system_prompt"] as? String,
              let sha = c["sha256"] as? String
        else { throw BrainError.invalid("frontend_contract.json") }
        if let exp = spec.frontendContractSha256, exp != sha { throw BrainError.invalid("frontend contract sha256") }
        protocolName = c["protocol"] as? String ?? "duplex_v5"
        systemPrompt = sp
        qaSystemPrompt = qa
        delegateMode = c["delegate_tool_override"] is [String: Any] ? "steer" : nil
        func strMap(_ name: String) -> [String: String] {
            let u = spec.modelDir.appendingPathComponent(name)
            guard let d = try? Data(contentsOf: u), let m = try? JSONSerialization.jsonObject(with: d) as? [String: Any]
            else { return [:] }
            return m.compactMapValues { $0 as? String }
        }
        chineseSystemPrompts = Self.defaultChinese.merging(strMap("system_prompts_zh.json")) { $1 }
        let del = strMap("serving_delegation_prompts_v5_1.json").filter { ["en", "zh"].contains($0.key) }
        delegationPromptsV51 = Self.defaultDelegation.merging(del) { $1 }

        // The probe in SessionPromptLayout.__init__ renders U/A through the chat template; this template's
        // assistant header is "<|im_start|>assistant\n<think></think>". Refuse other templates.
        let tpl = (try? String(contentsOf: spec.thinkerDir.appendingPathComponent("chat_template.jinja"), encoding: .utf8)) ?? ""
        guard tpl.contains("'<|im_start|>assistant\\n<think>' ~ reasoning ~ '</think>' ~ content"),
              tpl.contains("'<|im_start|>' ~ message.role ~ '\\n' ~ body")
        else { throw BrainError.invalid("chat_template.jinja (layout differs from the ported one)") }
        headerIds = tokenizer.encode("<|im_start|>assistant\n<think></think>")
    }

    private static func dropPrefix(_ s: String, count: Int) -> String {
        String(String.UnicodeScalarView(s.unicodeScalars.dropFirst(count)))
    }

    func systemText(mode: String, language: String, instructions: String, basePrompt: Bool) -> String {
        if !instructions.isEmpty {
            return basePrompt ? "\(systemPrompt)\n\n\(instructions)" : instructions
        }
        let useQA = mode == "qa"
        var base = useQA ? qaSystemPrompt : systemPrompt
        if mode == "delegation" && protocolName == "duplex_v5_1" {
            base = delegationPromptsV51[language]! + Self.dropPrefix(base, count: systemPrompt.unicodeScalars.count)
        } else if language == "zh" {
            let orig = useQA ? qaSystemPrompt : systemPrompt
            if let zh = chineseSystemPrompts[orig] {
                base = zh + Self.dropPrefix(base, count: orig.unicodeScalars.count)
            }
        }
        return base
    }

    func systemTokenIds(_ text: String, tools: Bool) -> [Int] {
        precondition(!tools, "delegation mode (tool schemas in the system prompt) is not ported")
        return tokenizer.encode("<|im_start|>system\n\(text)<|im_end|>")
    }

    func messageTokenIds(role: String, text: String) -> [Int] {
        tokenizer.encode("<|im_start|>\(role)\n\(text)<|im_end|>")
    }
}

/// Prompt token ids without loading the model (same code path as AmphionThinker).
public final class AmphionPrompt {
    public let tokenizer: BrainTokenizer
    let layout: SessionPromptLayout

    public init(bundleDir: URL) throws {
        let spec = try AmphionSpec(modelDir: bundleDir)
        tokenizer = try BrainTokenizer(directory: spec.thinkerDir)
        layout = try SessionPromptLayout(tokenizer: tokenizer, spec: spec)
    }

    public var headerIds: [Int] { layout.headerIds }

    public func systemTokenIds(mode: String = "qa", language: String = "en", instructions: String = "", basePrompt: Bool = true) -> [Int] {
        layout.systemTokenIds(
            layout.systemText(mode: mode, language: language, instructions: instructions, basePrompt: basePrompt),
            tools: mode == "delegation")
    }

    public func messageTokenIds(role: String, text: String) -> [Int] { layout.messageTokenIds(role: role, text: text) }
}
