// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "QuantizeEar",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../../Packages/AmphionEar")],
    targets: [.executableTarget(name: "QuantizeEar", dependencies: [.product(name: "AmphionEar", package: "AmphionEar")])]
)
