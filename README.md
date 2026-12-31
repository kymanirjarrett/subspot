# Subspot

Premier League forecasts on iOS. A PyTorch model estimates each side's expected goals for
win/draw/loss odds, and a multithreaded C++ engine simulates the rest of the season on device for
title, top-four and relegation odds.

[![Engine](https://github.com/kymanirjarrett/subspot/actions/workflows/engine.yml/badge.svg)](https://github.com/kymanirjarrett/subspot/actions/workflows/engine.yml)
[![ML](https://github.com/kymanirjarrett/subspot/actions/workflows/ml.yml/badge.svg)](https://github.com/kymanirjarrett/subspot/actions/workflows/ml.yml)
[![iOS](https://github.com/kymanirjarrett/subspot/actions/workflows/ios.yml/badge.svg)](https://github.com/kymanirjarrett/subspot/actions/workflows/ios.yml)

## Architecture

```mermaid
flowchart LR
    A[football-data.co.uk] -->|download| B[(ml/data/raw<br/>local CSV cache)]
    B --> C[Walk-forward refits<br/>only matches before each week]
    C --> D[PyTorch model<br/>expected goals per side]
    D --> E[C++ Monte Carlo engine]
    E --> F[Season-odds backtest<br/>vs final tables]
    D -->|coremltools| G[iOS app<br/>Core ML]
    E -->|Swift C++ interop| G
```

One C++ engine runs in two places: in the Python backtests through pybind11, and in the app
through Swift C++ interop, so the app runs the same code that was evaluated. The model ships to
the app as Core ML, parity-tested against PyTorch.

| Path | Contents | Stack |
| --- | --- | --- |
| [`engine/`](engine) | Match and season simulators, tests, benchmarks | C++20, CMake, GoogleTest, pybind11 |
| [`ml/`](ml) | Data loading, Poisson, Dixon-Coles and PyTorch models, backtests, Core ML export | Python, PyTorch, coremltools |
| [`ios/`](ios) | SwiftUI app and `SubspotKit` (engine bridge, Core ML, view models) | Swift, SwiftUI, Core ML |

## Results

In a walk-forward backtest over 1,722 matches (2021-22 to 2025-26), the PyTorch model scores a
log loss of 0.973 against Dixon-Coles' 0.983 and the Pinnacle closing line's 0.947 (lower is
better). The engine simulates about 327,000 seasons per second on 8 threads of an Apple M4.
Calibration, season-odds backtests and how to rebuild every table are in
[`ml/results.md`](ml/results.md).

## Design decisions

- **One engine, two hosts.** The simulator is written once in C++ and used from both Python and
  Swift, so the backtest numbers describe the code the app ships.
- **Simulation over a formula.** Constant scoring rates have a closed-form answer, and the engine's
  tests check against it. Simulating also allows rates that change with the score or the minute,
  and restarting from a match in progress.
- **No future data.** Every fit takes a cutoff and sees only matches played before it. Leaking
  later results is the easiest way to make a sports model look better than it is.
- **Unknown team names raise an error.** Sources spell clubs differently, so every name maps to one
  ID instead of silently dropping rows.
- **The benchmark is the closing line.** Pinnacle's closing odds are the strongest public forecast,
  so results are reported as the gap to them, not as betting returns.

## Getting started

```bash
# C++ engine
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
ctest --test-dir engine/build --output-on-failure

# Python
python -m venv .venv && source .venv/bin/activate
pip install -e "ml[dev]"
pytest ml

# Swift (macOS)
(cd ios/SubspotKit && swift test)
xcodebuild build -project ios/Subspot.xcodeproj -scheme Subspot -destination 'generic/platform=iOS Simulator'

# Git hooks (formatting, linting, secret detection)
pip install pre-commit && pre-commit install
```

CI installs hash-locked Python dependencies from `.github/requirements/`. After changing
`ml/pyproject.toml`, regenerate them with `scripts/lock-ci-deps.sh`.

## Credits and disclaimer

Match results and bookmaker closing odds come from
[football-data.co.uk](https://www.football-data.co.uk/), and goal times from
[openfootball](https://github.com/openfootball/england) (public domain). Subspot is a forecasting
project. It does not offer betting advice or facilitate wagering.
