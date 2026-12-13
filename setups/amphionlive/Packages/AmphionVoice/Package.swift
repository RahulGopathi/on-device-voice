// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AmphionVoice",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "AmphionVoice", targets: ["AmphionVoice"]),
    ],
    dependencies: [
        .package(url: "https://github.com/Neywa-Labs/mlx-audio-swift", revision: "ea001a1087a813abd1d73d7267fb9f807bddb319"),
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
    ],
    targets: [
        .target(
            name: "AmphionVoice",
            dependencies: [
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
                .product(name: "MLXAudioCodecs", package: "mlx-audio-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            exclude: ["Qwen3TTS/LICENSE-mlx-audio-swift"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
