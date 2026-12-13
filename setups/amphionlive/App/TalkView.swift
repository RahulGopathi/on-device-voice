import SwiftUI

struct TalkView: View {
    @ObservedObject var state: TalkState
    @ObservedObject var links: Links
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private var calm: Bool { reduceMotion }

    var body: some View {
        ZStack {
            background
            VStack(spacing: 0) {
                header.padding(.top, 8)
                Spacer(minLength: 12)
                Rings(you: state.youLevel, model: state.modelLevel)
                    .frame(height: 250)
                legend.padding(.top, 6)
                Text(state.event.isEmpty ? state.status : state.event)
                    .font(.system(.subheadline, design: .rounded).weight(.medium))
                    .foregroundStyle(state.event.isEmpty ? .white.opacity(0.55) : Palette.cut)
                    .frame(height: 22).padding(.top, 10)
                    .animation(.easeInOut(duration: 0.2), value: state.event)
                Spacer(minLength: 12)
                captions
                Spacer(minLength: 10)
                stats
            }
            .padding(.horizontal, 20)
        }
        .foregroundStyle(.white)
    }

    private var background: some View {
        ZStack {
            Color(red: 0.03, green: 0.035, blue: 0.06)
            RadialGradient(colors: [Palette.model.opacity(0.16 + (calm ? 0 : Double(min(state.modelLevel * 2, 0.25)))), .clear],
                           center: .init(x: 0.5, y: 0.33), startRadius: 10, endRadius: 420)
                .animation(calm ? nil : .easeOut(duration: 0.15), value: state.modelLevel)
        }
        .ignoresSafeArea()
    }

    private var header: some View {
        VStack(spacing: 10) {
            HStack(spacing: 6) {
                chip(icon: "airplane", text: links.wifi || links.cellular ? "Online" : "Airplane mode",
                     ok: !(links.wifi || links.cellular))
                chip(icon: "wifi.slash", text: links.wifi ? "Wi-Fi on" : "Wi-Fi off", ok: !links.wifi)
                chip(icon: "antenna.radiowaves.left.and.right.slash", text: links.cellular ? "Cellular on" : "Cellular off",
                     ok: !links.cellular)
            }
            VStack(spacing: 2) {
                Text("Full-duplex voice").font(.system(size: 26, weight: .semibold, design: .rounded))
                if state.intro {
                    Text("\(state.modelName) · \(deviceName) · \(links.wifi || links.cellular ? "online" : "airplane mode")")
                        .font(.system(size: 15, weight: .semibold, design: .rounded)).foregroundStyle(.white.opacity(0.9))
                        .lineLimit(1).minimumScaleFactor(0.7)
                } else {
                    Text("listening and talking at the same time · on this iPhone")
                        .font(.footnote).foregroundStyle(.white.opacity(0.5))
                }
            }
        }
    }

    private var legend: some View {
        HStack(spacing: 18) {
            dot(Palette.you, "you", active: state.youLevel > 0.01)
            dot(Palette.model, "assistant", active: state.modelLevel > 0.01)
            Button { state.smooth.toggle() } label: {
                    Label(state.smooth ? "smooth voice" : "instant voice", systemImage: state.smooth ? "waveform" : "bolt")
                        .padding(.horizontal, 9).padding(.vertical, 4)
                        .background(Capsule().fill(.white.opacity(0.08)))
                }
                .foregroundStyle(.white.opacity(0.75))
        }
        .font(.caption.weight(.medium))
    }

    private var captions: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(state.lines.suffix(4)) { line in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(line.who == .you ? "YOU" : "AI")
                        .font(.system(size: 10, weight: .bold, design: .rounded))
                        .foregroundStyle(line.who == .you ? Palette.you : Palette.model)
                        .frame(width: 26, alignment: .leading)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(line.text)
                            .font(.system(size: 15, weight: line.who == .model ? .regular : .medium))
                            .foregroundStyle(line.who == .you ? .white.opacity(0.75) : .white)
                        if !line.note.isEmpty {
                            Text(line.note).font(.caption2.weight(.semibold)).foregroundStyle(Palette.cut)
                        }
                    }
                    Spacer(minLength: 0)
                }
                .transition(.opacity.combined(with: .move(edge: .bottom)))
            }
        }
        .frame(maxWidth: .infinity, minHeight: 190, alignment: .bottomLeading)
        .animation(.easeOut(duration: 0.25), value: state.lines.count)
    }

    private var stats: some View {
        HStack(spacing: 0) {
            stat(state.modelName, "model")
            Divider().frame(height: 22).overlay(.white.opacity(0.15))
            stat(state.frameMs > 0 ? String(format: "%.0f ms", state.frameMs) : "–", "per 80 ms frame")
            Divider().frame(height: 22).overlay(.white.opacity(0.15))
            stat(state.memoryGB > 0 ? String(format: "%.1f GB", state.memoryGB) : "–", "memory")
        }
        .padding(.vertical, 10)
        .background(RoundedRectangle(cornerRadius: 14).fill(.white.opacity(0.05)))
        .padding(.bottom, 6)
    }

    private func stat(_ value: String, _ label: String) -> some View {
        VStack(spacing: 2) {
            Text(value).font(.system(size: 13, weight: .semibold, design: .monospaced))
            Text(label).font(.system(size: 10)).foregroundStyle(.white.opacity(0.45))
        }
        .frame(maxWidth: .infinity)
    }

    private func chip(icon: String, text: String, ok: Bool) -> some View {
        Label(text, systemImage: icon)
            .font(.system(size: 11, weight: .semibold))
            .padding(.horizontal, 9).padding(.vertical, 5)
            .background(Capsule().fill((ok ? Palette.ok : Palette.cut).opacity(0.16)))
            .foregroundStyle(ok ? Palette.ok : Palette.cut)
    }

    private func dot(_ c: Color, _ name: String, active: Bool) -> some View {
        HStack(spacing: 6) {
            Circle().fill(c).frame(width: 7, height: 7).opacity(active ? 1 : 0.3)
            Text(name).foregroundStyle(.white.opacity(active ? 0.9 : 0.4))
        }
        .animation(.easeOut(duration: 0.15), value: active)
    }
}

enum Palette {
    static let you = Color(red: 1.0, green: 0.78, blue: 0.42)
    static let model = Color(red: 0.36, green: 0.82, blue: 1.0)
    static let cut = Color(red: 1.0, green: 0.45, blue: 0.42)
    static let ok = Color(red: 0.45, green: 0.9, blue: 0.6)
}

struct Rings: View {
    var you: Float
    var model: Float
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private var calm: Bool { reduceMotion }

    var body: some View {
        ZStack {
            ring(Palette.model, level: model, base: 150, width: 10)
            ring(Palette.you, level: you, base: 196, width: 4)
            Circle()
                .fill(RadialGradient(colors: [Palette.model.opacity(0.85), Palette.model.opacity(0.08)], center: .center,
                                     startRadius: 2, endRadius: 70))
                .frame(width: 118, height: 118)
                .opacity(calm ? 0.55 + Double(min(model * 6, 0.45)) : 1)
                .scaleEffect(calm ? 1 : 1 + CGFloat(min(model * 4, 0.35)))
                .animation(calm ? nil : .easeOut(duration: 0.09), value: model)
        }
    }

    // Reduce Motion: brightness only, no scaling or glow (the glow is a GPU blur on every level change).
    @ViewBuilder private func ring(_ c: Color, level: Float, base: CGFloat, width: CGFloat) -> some View {
        let stroke = Circle()
            .stroke(c.opacity(0.25 + Double(min(level * 8, 0.75))), lineWidth: width)
            .frame(width: base, height: base)
        if calm {
            stroke
        } else {
            stroke
                .scaleEffect(1 + CGFloat(min(level * 3, 0.18)))
                .shadow(color: c.opacity(Double(min(level * 10, 0.9))), radius: 14)
                .animation(.easeOut(duration: 0.09), value: level)
        }
    }
}

let deviceName: String = {
    var u = utsname(); uname(&u)
    let id = withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    let model = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? id
    return ["iPhone18,4": "iPhone Air"][model] ?? "iPhone"
}()
