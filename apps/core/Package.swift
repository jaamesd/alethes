// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "AlethesCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "AlethesCore", targets: ["AlethesCore"]),
        .executable(name: "alethes-fast-client", targets: ["alethes-fast-client"]),
    ],
    targets: [
        .target(name: "AlethesCore"),
        .executableTarget(name: "alethes-fast-client", dependencies: ["AlethesCore"]),
        .testTarget(name: "AlethesCoreTests", dependencies: ["AlethesCore"]),
    ]
)
