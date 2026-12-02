# Subspot

**Premier League match forecasts that grade themselves against the market.**

Subspot is an iOS app that forecasts every Premier League match. A machine learning model estimates
each side's scoring rate, a multithreaded C++ engine simulates the match thousands of times, and the
app shows full probability distributions: win/draw/loss, scorelines, and season outcomes. Every
forecast is scored against the bookmaker closing line, the sharpest public estimate there is, and
the results are published in-app.

[![Engine](https://github.com/kymanirjarrett/subspot/actions/workflows/engine.yml/badge.svg)](https://github.com/kymanirjarrett/subspot/actions/workflows/engine.yml)
[![ML](https://github.com/kymanirjarrett/subspot/actions/workflows/ml.yml/badge.svg)](https://github.com/kymanirjarrett/subspot/actions/workflows/ml.yml)
[![iOS](https://github.com/kymanirjarrett/subspot/actions/workflows/ios.yml/badge.svg)](https://github.com/kymanirjarrett/subspot/actions/workflows/ios.yml)

> 🚧 **Status:** early development. The C++ match and season simulators, the Poisson,
> Dixon-Coles and PyTorch models, the walk-forward backtest, the Core ML export and the iOS app
> (upcoming fixtures and an on-device season simulator) are working and tested. Game-state effects
> and TestFlight are next. See the [roadmap](#roadmap) and the [backtest results](#backtest-results).

## How it works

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

One C++ engine runs in two places: in Python through pybind11 for backtesting, and inside the iOS
app for instant on-device "what if" simulation. The numbers you see in the app come from the same
code that was evaluated.

## Repository layout

| Path | What lives there | Stack |
| --- | --- | --- |
| [`engine/`](engine) | Match and season simulation engine, tests and benchmarks | C++20, CMake, GoogleTest, Google Benchmark, pybind11 |
| [`ml/`](ml) | Data loading, team canonicalization, models, backtests, Core ML export | Python, pandas, SciPy, PyTorch, coremltools |
| [`ios/`](ios) | SwiftUI app and the `SubspotKit` package (engine bridge, Core ML, view models) | Swift, SwiftUI, Core ML, Swift C++ interop |
| [`docs/`](docs) | Architecture and design decisions | |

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

# Swift (macOS): engine bridge, Core ML and view model tests, then the app
(cd ios/SubspotKit && swift test)
xcodebuild build -project ios/Subspot.xcodeproj -scheme Subspot -destination 'generic/platform=iOS Simulator'

# Git hooks (formatting, linting, secret detection)
pip install pre-commit && pre-commit install
```

CI installs exact, hash-checked Python versions from `ci/requirements/`; after changing
`ml/pyproject.toml`, regenerate them with `scripts/lock-ci-deps.sh` (needs
[uv](https://docs.astral.sh/uv/)). CI also builds the engine with warnings as errors
(`-DSUBSPOT_WARNINGS_AS_ERRORS=ON`), which local builds leave off.

## Engine benchmarks

Seasons simulated per second for a full 20-team, 380-fixture Premier League season, from
[`engine/bench/bench_season.cpp`](engine/bench/bench_season.cpp). Each call simulates 10,000
seasons; the figures are the median of three repetitions, timed on the wall clock.

| Threads | Time per 10,000 seasons | Seasons per second |
| ---: | ---: | ---: |
| 1 | 158 ms | 63,400 |
| 2 | 81 ms | 122,800 |
| 4 | 43 ms | 233,500 |
| 8 | 31 ms | 327,600 |

Machine: Apple M4 (4 performance and 6 efficiency cores), Apple clang 21, Release build. Scaling
is close to linear up to 4 threads. Past that, the extra threads land on the slower efficiency
cores, so 8 threads gives about 1.4x the throughput of 4 rather than 2x.

```bash
cmake -S engine -B engine/build-bench -DCMAKE_BUILD_TYPE=Release \
  -DSUBSPOT_BUILD_TESTS=OFF -DSUBSPOT_BUILD_BENCHMARKS=ON
cmake --build engine/build-bench -j
engine/build-bench/subspot_bench --benchmark_repetitions=3 --benchmark_report_aggregates_only=true
```

## Backtest results

Walk-forward evaluation on Premier League seasons from football-data.co.uk. Before each matchweek,
every model is refitted only on matches played before that week, then forecasts it. Lower is better
for both log loss and Brier score. The closing odds are Pinnacle's, with the bookmaker margin
removed: the sharpest public forecast, and the bar the models are trying to reach.

<!-- backtest:start -->
| Season | Matches | Log loss: Poisson | Log loss: Dixon-Coles | Log loss: Closing odds | Brier: Poisson | Brier: Dixon-Coles | Brier: Closing odds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021-22 | 379 | 0.9664 | 0.9671 | 0.9355 | 0.5708 | 0.5712 | 0.5535 |
| 2022-23 | 378 | 1.0299 | 1.0126 | 0.9622 | 0.6101 | 0.5996 | 0.5713 |
| 2023-24 | 378 | 0.9346 | 0.9352 | 0.9015 | 0.5506 | 0.5506 | 0.5272 |
| 2024-25 | 379 | 0.9911 | 0.9792 | 0.9681 | 0.5940 | 0.5864 | 0.5763 |
| 2025-26 | 208 | 1.0532 | 1.0505 | 0.9865 | 0.6060 | 0.6059 | 0.5905 |
| **All** | 1722 | 0.9893 | 0.9828 | 0.9472 | 0.5844 | 0.5805 | 0.5611 |

Dixon-Coles time decay xi = 0.003 per day, chosen on 2020-21. 178 test matches are left out because Pinnacle closing odds are missing or a team had no matches in the training window.

Calibration (all three outcomes pooled, 10 bins):

| Forecast | Mean predicted | Observed | Count |
| --- | ---: | ---: | ---: |
| Dixon-Coles | 0.062 | 0.104 | 309 |
| Dixon-Coles | 0.158 | 0.178 | 903 |
| Dixon-Coles | 0.249 | 0.251 | 1699 |
| Dixon-Coles | 0.345 | 0.345 | 742 |
| Dixon-Coles | 0.449 | 0.430 | 526 |
| Dixon-Coles | 0.546 | 0.574 | 371 |
| Dixon-Coles | 0.647 | 0.597 | 315 |
| Dixon-Coles | 0.747 | 0.661 | 186 |
| Dixon-Coles | 0.844 | 0.853 | 95 |
| Dixon-Coles | 0.932 | 0.800 | 20 |
| Closing odds | 0.072 | 0.050 | 220 |
| Closing odds | 0.158 | 0.155 | 899 |
| Closing odds | 0.255 | 0.253 | 1860 |
| Closing odds | 0.343 | 0.332 | 711 |
| Closing odds | 0.447 | 0.463 | 521 |
| Closing odds | 0.552 | 0.568 | 414 |
| Closing odds | 0.647 | 0.632 | 269 |
| Closing odds | 0.744 | 0.766 | 188 |
| Closing odds | 0.836 | 0.887 | 80 |
| Closing odds | 0.906 | 1.000 | 4 |
<!-- backtest:end -->

Rebuild this section (downloads the CSVs into `ml/data/raw/` on first run):

```bash
python -m subspot_ml.backtest
```

### PyTorch model (Phase 3)

Each team gets learned attack and defence ratings plus small "style" embeddings whose dot product
lets a matchup score more or less than the ratings alone suggest, with a home-advantage term.
Probabilities come from the Poisson pmf of the predicted goal rates, so unlike Dixon-Coles it has
no low-score correction. Same walk-forward refits and scored matches as above.

<!-- neural:start -->
| Season | Matches | Log loss: PyTorch | Log loss: Dixon-Coles | Log loss: Closing odds | Brier: PyTorch | Brier: Dixon-Coles | Brier: Closing odds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021-22 | 379 | 0.9603 | 0.9671 | 0.9355 | 0.5689 | 0.5712 | 0.5535 |
| 2022-23 | 378 | 0.9898 | 1.0126 | 0.9622 | 0.5897 | 0.5996 | 0.5713 |
| 2023-24 | 378 | 0.9447 | 0.9352 | 0.9015 | 0.5571 | 0.5506 | 0.5272 |
| 2024-25 | 379 | 0.9846 | 0.9792 | 0.9681 | 0.5879 | 0.5864 | 0.5763 |
| 2025-26 | 208 | 0.9988 | 1.0505 | 0.9865 | 0.5949 | 0.6059 | 0.5905 |
| **All** | 1722 | 0.9734 | 0.9828 | 0.9472 | 0.5782 | 0.5805 | 0.5611 |

PyTorch model: style dimension 1, L2 10.0, time decay xi = 0.003 per day, all chosen on 2020-21. Same scored matches as the table above. In the saved model the largest style interaction is 8.7e-11 on the log-rate scale, against rating spreads of about 0.18, so at the chosen L2 the embeddings carry almost nothing and the model behaves like a heavily shrunk attack/defence Poisson model with time decay.
<!-- neural:end -->

Train, evaluate and save the model (`ml/artifacts/goal_rates.pt`, gitignored). The full run
takes about 20 minutes on an Apple M4, almost all of it in the walk-forward refits:

```bash
pip install -e "ml[torch]"
python -m subspot_ml.train
```

### Season odds from the C++ engine

The match tables above score single games. This one scores what the app shows: title, top-four
and relegation odds for a whole season. At three points in each test season, Dixon-Coles is fitted
on the matches before that point, every remaining fixture gets expected goals, and the C++ season
simulator (through its pybind11 module) plays out the rest of the season 20,000 times. The
baseline gives every remaining match league-average goal rates, so only the current table
separates the teams.

<!-- season-backtest:start -->
| After | Seasons | Title: model | Title: baseline | Top four: model | Top four: baseline | Relegation: model | Relegation: baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 rounds | 5 | 0.0148 | 0.0360 | 0.0900 | 0.0923 | 0.0639 | 0.0781 |
| 19 rounds | 5 | 0.0133 | 0.0250 | 0.0357 | 0.0417 | 0.0483 | 0.0502 |
| 28 rounds | 5 | 0.0166 | 0.0272 | 0.0460 | 0.0393 | 0.0283 | 0.0262 |

Brier score (lower is better), averaged over the 20 teams and the test seasons (2021-22, 2022-23, 2023-24, 2024-25, 2025-26). 20,000 simulated seasons per checkpoint; Dixon-Coles uses xi = 0.003.
<!-- season-backtest:end -->

The model's edge is largest early, when the table says little: after 10 rounds its title Brier
score is less than half the baseline's. By 28 rounds the table has done most of the work, and the
baseline is slightly better on top four and relegation, so late in a season the model's ratings add
noise rather than information for those races.

Build the engine's Python module, then run it:

```bash
cmake -S engine -B engine/build-py -DSUBSPOT_BUILD_TESTS=OFF -DSUBSPOT_BUILD_PYTHON=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build engine/build-py -j
PYTHONPATH=engine/build-py python -m subspot_ml.season_backtest
```

### Core ML export

The trained model converts to a Core ML program for the iOS app (`ml/artifacts/GoalRates.mlpackage`,
gitignored), traced with `torch.jit.trace` and converted with coremltools in float32. It takes
batches of `home` and `away` team indices and returns each side's expected goals; the team order
ships in the model's metadata. A parity test checks the Core ML outputs against PyTorch to a
relative tolerance of 1e-5. Core ML prediction only runs on macOS, so CI runs that test on a macOS
runner.

```bash
python -m subspot_ml.export_coreml
```

## Roadmap

- [x] C++ Monte Carlo engine, tested against closed-form Poisson
- [x] Team name canonicalization across data sources
- [x] Poisson attack/defence baseline with log loss and Brier score
- [x] **Phase 1:** Dixon-Coles baseline and walk-forward backtest vs Pinnacle closing odds
- [ ] **Phase 2:** Game-state effects in the engine (trailing teams push, leading teams sit deeper)
- [x] **Phase 3:** PyTorch model with learned team embeddings, walk-forward evaluated against Dixon-Coles
- [x] **Phase 4:** iOS app with Core ML forecasts and the C++ season simulator on device
- [ ] TestFlight distribution

## Data

- Results and bookmaker odds: [football-data.co.uk](https://www.football-data.co.uk/)
- Expected goals: [Understat](https://understat.com/)

## Disclaimer

Subspot is a forecasting and analytics project. It does not offer betting advice or facilitate
wagering.

## License

[MIT](LICENSE)
