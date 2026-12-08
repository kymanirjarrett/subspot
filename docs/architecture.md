# Architecture

## Components

| Component | Responsibility |
| --- | --- |
| Ingestion (Python) | Download results and closing odds from football-data.co.uk, and 2025-26 goal times from openfootball, into a local cache (`ml/data/raw`) |
| Walk-forward refits (Python) | Refit every model before each matchweek on matches played before it, so nothing after kickoff leaks in |
| Model (PyTorch) | Predict each side's expected goals from attack and defence ratings, style embeddings and home advantage |
| Engine (C++) | Turn expected goals into full distributions by simulating each match many times |
| Evaluation (Python) | Walk-forward backtests scored with log loss and Brier score vs Pinnacle closing odds |
| App (SwiftUI) | A fixtures tab with win, draw and loss probabilities, and a season tab with simulated title, top-four and relegation odds |

## Design decisions

### One simulation engine, two hosts

The engine is written once in C++ and exposed to Python with pybind11 and to Swift with C++
interoperability. The backtests in `docs/results.md` therefore run the same engine the app ships,
so their numbers describe the code that produces its forecasts.

### Why simulate instead of using closed-form Poisson

With constant scoring rates, the scoreline distribution has a closed form, and the engine's tests
check that it converges to it. The simulator exists for what closed form can't express: scoring
rates that change with game state (a leading side sitting deeper, a trailing side pushing, a red
card), and in-match re-simulation from the current minute and score.

### Point-in-time correctness

Every prediction uses only data available before kickoff. Leakage, such as season averages that
include future matches, inflates backtest scores and is the most common failure in sports models.
Every fit takes an `as_of` cutoff and sees only matches played before it, and the walk-forward
refits move that cutoff forward one matchweek at a time.

### Canonical team IDs

Sources spell clubs differently ("Man United" vs "Manchester United"). Every name is mapped to one
canonical ID, and unknown names raise an error instead of silently dropping rows from joins.

### The benchmark is the closing line

Pinnacle's closing odds, with the margin removed, are the strongest public forecast available.
Subspot reports how close it gets to them rather than claiming betting returns.
