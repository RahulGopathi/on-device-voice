// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "AmphionEar",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "AmphionEar", targets: ["AmphionEar"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
    ],
    targets: [
        .target(
            name: "AmphionEar",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]),
    ]
)
