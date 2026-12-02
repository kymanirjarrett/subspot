// swift-tools-version:6.0
import PackageDescription

// Any Swift target that imports a C++ module, and every client of such a target (tests, the app),
// must enable C++ interoperability.
let cxxInterop: [SwiftSetting] = [.interoperabilityMode(.Cxx)]

let package = Package(
    name: "SubspotKit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "SubspotKit", targets: ["SubspotKit"]),
    ],
    dependencies: [
        // The repository root's Package.swift, which builds the C++ engine in engine/.
        .package(name: "SubspotEngine", path: "../.."),
    ],
    targets: [
        .target(
            name: "SubspotKit",
            dependencies: [.product(name: "SubspotEngine", package: "SubspotEngine")],
            swiftSettings: cxxInterop
        ),
        .testTarget(
            name: "SubspotKitTests",
            dependencies: ["SubspotKit"],
            swiftSettings: cxxInterop
        ),
    ],
    cxxLanguageStandard: .cxx20
)
