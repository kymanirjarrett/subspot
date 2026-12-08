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
| [`docs/`](docs) | [Design decisions](docs/architecture.md) and [full results](docs/results.md) | |

## Results

In a walk-forward backtest over 1,722 matches (2021-22 to 2025-26), the PyTorch model scores a
log loss of 0.973 against Dixon-Coles' 0.983 and the Pinnacle closing line's 0.947 (lower is
better). The engine simulates about 327,000 seasons per second on 8 threads of an Apple M4.
Calibration, season-odds backtests and how to rebuild every table are in
[`docs/results.md`](docs/results.md).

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

CI installs hash-locked Python dependencies from `ci/requirements/`. After changing
`ml/pyproject.toml`, regenerate them with `scripts/lock-ci-deps.sh`.

## Credits and disclaimer

Match results and bookmaker closing odds come from
[football-data.co.uk](https://www.football-data.co.uk/), and goal times from
[openfootball](https://github.com/openfootball/england) (public domain). Subspot is a forecasting
project. It does not offer betting advice or facilitate wagering.

© 2026 Kymani Jarrett. All rights reserved.
