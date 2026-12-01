// swift-tools-version:5.9
// Exposes the C++ engine in engine/ as a Swift package so the iOS app links the exact code that
// CMake builds and tests. Swift reaches it through C++ interoperability (SubspotKit enables it).
import PackageDescription

let package = Package(
    name: "SubspotEngine",
    products: [
        .library(name: "SubspotEngine", targets: ["SubspotEngine"]),
    ],
    targets: [
        .target(
            name: "SubspotEngine",
            path: "engine",
            sources: ["src"],
            publicHeadersPath: "include"
        ),
    ],
    cxxLanguageStandard: .cxx20
)
