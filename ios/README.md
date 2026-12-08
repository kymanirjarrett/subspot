# iOS

| Path | What lives there |
| --- | --- |
| `Subspot.xcodeproj`, `Subspot/` | The SwiftUI app: upcoming fixtures and the season simulator |
| `Subspot/Resources/` | `season.json` and `GoalRates.mlpackage`, written by `python -m subspot_ml.snapshot` |
| `SubspotKit/` | Swift package with everything testable: the C++ engine bridge, the Core ML wrapper, the Poisson forecast and the view models |

## How the pieces connect

- **C++ engine:** the repository root's `Package.swift` builds `engine/` as the `SubspotEngine`
  Swift package (a module map in `engine/include/` exposes the headers). `SubspotKit` imports it
  through Swift's C++ interoperability, so the app runs the same season simulator that the C++
  tests and benchmarks cover. Interop is enabled with `.interoperabilityMode(.Cxx)` in
  `SubspotKit/Package.swift` and with the app's "C++ and Objective-C Interoperability" build
  setting (`SWIFT_OBJC_INTEROP_MODE = objcxx`). The engine reports bad input by throwing C++
  exceptions, which would terminate the app if they reached Swift, so `SeasonSimulator` validates
  everything in Swift first.
- **Core ML:** Xcode compiles the bundled `GoalRates.mlpackage` at build time. `CoreMLGoalRates`
  maps team ids to the model's indices using the team list stored in its metadata.
- **Screens:** the fixtures tab turns each upcoming match's expected goals into win, draw and loss
  probabilities with the Poisson pmf; the season tab rates all remaining fixtures and runs 20,000
  simulated seasons on device for title, top-four and relegation odds.

## Running

```bash
# Unit tests (macOS: they link the C++ engine and run the real Core ML model)
cd ios/SubspotKit && swift test

# Build the app for the simulator, or open ios/Subspot.xcodeproj in Xcode and press Run
xcodebuild build -project ios/Subspot.xcodeproj -scheme Subspot \
  -destination 'generic/platform=iOS Simulator'

# Refresh the bundled table, fixtures and model (from the repository root)
python -m subspot_ml.snapshot
```

## Planned

- Scoreline heatmap with Swift Charts (#30)
- In-match what-if simulation, once the engine models game state (#4, #31)
- TestFlight distribution (needs a paid Apple Developer membership)
