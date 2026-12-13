import Accelerate
import Foundation

/// Streaming log-mel extractor matching NemotronAsrStreamingFeatureExtractor (perception.py StreamingMelExtractor).
public final class MelExtractor {
    public let sampleRate: Int
    public let nFFT: Int
    public let halfWindow: Int
    public let winLength: Int
    public let hop: Int
    public let numMels: Int
    public let preemphasis: Float
    static let logGuard: Float = 5.9604644775390625e-08  // 2^-24

    let window: [Float]
    let nBins: Int
    let dft: [Double]  // [nFFT, 2*nBins]: cos | sin
    let melT: [Float]  // [nBins, numMels]

    public init(encoderDir: URL) throws {
        var fe: [String: Any] = [:]
        let proc = encoderDir.appendingPathComponent("processor_config.json")
        let pre = encoderDir.appendingPathComponent("preprocessor_config.json")
        if let d = try? Data(contentsOf: proc), let raw = try JSONSerialization.jsonObject(with: d) as? [String: Any] {
            fe = (raw["feature_extractor"] as? [String: Any]) ?? raw
        } else if let d = try? Data(contentsOf: pre), let raw = try JSONSerialization.jsonObject(with: d) as? [String: Any] {
            fe = raw
        }
        func int(_ k: String, _ d: Int) -> Int { (fe[k] as? NSNumber)?.intValue ?? d }
        sampleRate = int("sampling_rate", 16000)
        nFFT = int("n_fft", 512)
        halfWindow = nFFT / 2
        winLength = int("win_length", 400)
        hop = int("hop_length", 160)
        numMels = int("feature_size", 128)
        preemphasis = (fe["preemphasis"] as? NSNumber)?.floatValue ?? 0.97
        nBins = nFFT / 2 + 1

        let padL = (nFFT - winLength) / 2
        var w = [Float](repeating: 0, count: nFFT)
        for i in 0..<winLength {
            w[padL + i] = Float(0.5 * (1.0 - cos(2.0 * Double.pi * Double(i) / Double(winLength - 1))))
        }
        window = w

        var m = [Double](repeating: 0, count: nFFT * 2 * nBins)
        for n in 0..<nFFT {
            for k in 0..<nBins {
                let a = 2.0 * Double.pi * Double((n * k) % nFFT) / Double(nFFT)
                m[n * 2 * nBins + k] = cos(a)
                m[n * 2 * nBins + nBins + k] = -sin(a)
            }
        }
        dft = m

        let melURL = encoderDir.appendingPathComponent("mel_filters.npy")
        let filters: [Float]
        if FileManager.default.fileExists(atPath: melURL.path) {
            let a = try NpyArray(url: melURL)
            guard a.shape == [numMels, nBins] else { throw EarError.badFile("mel_filters.npy shape \(a.shape)") }
            filters = a.floats
        } else {
            filters = MelExtractor.slaneyFilterbank(sr: sampleRate, nFFT: nFFT, nMels: numMels)
        }
        var t = [Float](repeating: 0, count: nBins * numMels)
        for i in 0..<numMels { for j in 0..<nBins { t[j * numMels + i] = filters[i * nBins + j] } }
        melT = t
    }

    /// Log-mel frames [frameStart, frameEnd) of `segment` with center padding; returns [count * numMels].
    public func extract(_ segment: ArraySlice<Float>, frameStart: Int = 0, frameEnd: Int? = nil) -> [Float] {
        let w = Array(segment)
        var x = w
        if preemphasis != 0, w.count > 1 {
            for i in 1..<w.count { x[i] = w[i] - preemphasis * w[i - 1] }
        }
        let padded = [Float](repeating: 0, count: halfWindow) + x + [Float](repeating: 0, count: halfWindow)
        let total = 1 + (padded.count - nFFT) / hop
        let end = min(frameEnd ?? total, total)
        let count = max(0, end - frameStart)
        if count == 0 { return [] }

        var frames = [Double](repeating: 0, count: count * nFFT)
        for f in 0..<count {
            let off = (frameStart + f) * hop
            for n in 0..<nFFT { frames[f * nFFT + n] = Double(padded[off + n] * window[n]) }
        }
        var spec = [Double](repeating: 0, count: count * 2 * nBins)
        vDSP_mmulD(frames, 1, dft, 1, &spec, 1, vDSP_Length(count), vDSP_Length(2 * nBins), vDSP_Length(nFFT))
        var power = [Float](repeating: 0, count: count * nBins)
        for f in 0..<count {
            for k in 0..<nBins {
                let re = Float(spec[f * 2 * nBins + k]), im = Float(spec[f * 2 * nBins + nBins + k])
                power[f * nBins + k] = re * re + im * im
            }
        }
        var mel = [Float](repeating: 0, count: count * numMels)
        vDSP_mmul(power, 1, melT, 1, &mel, 1, vDSP_Length(count), vDSP_Length(numMels), vDSP_Length(nBins))
        for i in 0..<mel.count { mel[i] = logf(mel[i] + MelExtractor.logGuard) }
        return mel
    }

    static func slaneyFilterbank(sr: Int, nFFT: Int, nMels: Int) -> [Float] {
        let fSp = 200.0 / 3.0, minLogHz = 1000.0, minLogMel = minLogHz / fSp, logstep = log(6.4) / 27.0
        func hzToMel(_ f: Double) -> Double { f >= minLogHz ? minLogMel + log(max(f, 1e-12) / minLogHz) / logstep : f / fSp }
        func melToHz(_ m: Double) -> Double { m >= minLogMel ? minLogHz * exp(logstep * (m - minLogMel)) : fSp * m }
        let nFreqs = nFFT / 2 + 1
        let fft = (0..<nFreqs).map { Double($0) * (Double(sr) / 2.0) / Double(nFreqs - 1) }
        let lo = hzToMel(0), hi = hzToMel(Double(sr) / 2.0)
        let melF = (0..<(nMels + 2)).map { melToHz(lo + (hi - lo) * Double($0) / Double(nMels + 1)) }
        var out = [Float](repeating: 0, count: nMels * nFreqs)
        for i in 0..<nMels {
            let enorm = 2.0 / (melF[i + 2] - melF[i])
            for j in 0..<nFreqs {
                let lower = -(melF[i] - fft[j]) / (melF[i + 1] - melF[i])
                let upper = (melF[i + 2] - fft[j]) / (melF[i + 2] - melF[i + 1])
                out[i * nFreqs + j] = Float(max(0, min(lower, upper)) * enorm)
            }
        }
        return out
    }
}
