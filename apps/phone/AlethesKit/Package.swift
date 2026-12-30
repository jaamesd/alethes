// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "AlethesKit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "AlethesKit", targets: ["AlethesKit"]),
        .library(name: "AlethesUI", targets: ["AlethesUI"]),
        .executable(name: "alethes-swift-client", targets: ["alethes-swift-client"]),
        .executable(name: "alethes-swift-verify", targets: ["alethes-swift-verify"]),
        .executable(name: "alethes-ui-smoke", targets: ["alethes-ui-smoke"]),
    ],
    dependencies: [
        .package(path: "../../core"),
    ],
    targets: [
        .target(name: "AlethesKit"),
        .target(name: "AlethesUI", dependencies: ["AlethesKit", .product(name: "AlethesCore", package: "core")]),
        .executableTarget(name: "alethes-swift-client", dependencies: ["AlethesKit"]),
        .executableTarget(name: "alethes-swift-verify", dependencies: ["AlethesKit"]),
        .executableTarget(name: "alethes-ui-smoke", dependencies: ["AlethesKit", "AlethesUI", .product(name: "AlethesCore", package: "core")]),
        .testTarget(name: "AlethesKitTests", dependencies: ["AlethesKit"]),
        .testTarget(name: "AlethesUITests", dependencies: ["AlethesUI"]),
    ]
)
