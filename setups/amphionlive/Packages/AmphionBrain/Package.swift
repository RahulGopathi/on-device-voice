// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "AmphionBrain",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "AmphionBrain", targets: ["AmphionBrain"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
    ],
    targets: [
        .target(
            name: "AmphionBrain",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
            ]),
    ]
)
