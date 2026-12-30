// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "AlethesProjector",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../core")],
    targets: [
        .target(name: "CUVC", linkerSettings: [.linkedFramework("IOKit"), .linkedFramework("CoreFoundation")]),
        .target(name: "CQuiet"),
        .executableTarget(name: "alethes-uvc", dependencies: ["CUVC"]),
        .executableTarget(name: "AlethesProjector", dependencies: ["CUVC", "CQuiet", .product(name: "AlethesCore", package: "core")]),
    ]
)
