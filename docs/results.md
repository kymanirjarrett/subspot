# Results

Every table between `<!-- ...:start -->` and `<!-- ...:end -->` markers is generated. Rebuild it
with the command under its section rather than editing it by hand.

## Match forecasts

Walk-forward evaluation on Premier League seasons from football-data.co.uk. Before each matchweek,
every model is refitted only on matches played before that week, then forecasts it. Lower is better
for both log loss and Brier score. The closing odds are Pinnacle's with the bookmaker margin
removed, the sharpest public forecast and the bar the models are trying to reach.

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

```bash
python -m subspot_ml.backtest   # downloads the CSVs into ml/data/raw/ on first run
```

## PyTorch model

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

Training writes `ml/artifacts/goal_rates.pt` (gitignored) and takes about 20 minutes on an Apple
M4, almost all of it in the walk-forward refits.

```bash
pip install -e "ml[torch]"
python -m subspot_ml.train
```

## Season odds

This scores what the app shows: title, top-four and relegation odds for a whole season. At three
points in each test season, Dixon-Coles is fitted on the matches before that point, every
remaining fixture gets expected goals, and the C++ season simulator (through its pybind11 module)
plays out the rest of the season 20,000 times. The baseline gives every remaining match
league-average goal rates, so only the current table separates the teams.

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
baseline is slightly better on top four and relegation.

```bash
cmake -S engine -B engine/build-py -DSUBSPOT_BUILD_TESTS=OFF -DSUBSPOT_BUILD_PYTHON=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build engine/build-py -j
PYTHONPATH=engine/build-py python -m subspot_ml.season_backtest
```

## Game state

The engine can make scoring rates depend on the minute and the score (see
[`match_sim.hpp`](../engine/include/subspot/match_sim.hpp)): six 15-minute bins for the time of
the match, and a multiplier for each side's own goal difference, capped at two either way. This
section fits those parameters by maximum likelihood on the goal times of 2025-26
([openfootball](https://github.com/openfootball/england)), given each match's walk-forward
pre-match expected goals, and checks whether they improve the forecasts. 2025-26 is the only
season with goal times, so every number here comes from one season.

The five forecasts separate two effects. "Constant rates" is what the engine plays by default.
Dixon-Coles' low-score correction raises draws without game state, so the game-state engine is
also run on plain Poisson base rates, where it has no such help.

<!-- game-state:start -->
Fitted on all 378 2025-26 matches (1041 goals) with Dixon-Coles pre-match rates. Each value has a 95% interval; 1 means no effect.

| Minutes | Scoring rate vs flat |
| --- | ---: |
| 0 to 15 | 0.69 (0.57 to 0.80) |
| 15 to 30 | 0.65 (0.53 to 0.76) |
| 30 to 45 | 1.23 (1.08 to 1.38) |
| 45 to 60 | 0.92 (0.79 to 1.05) |
| 60 to 75 | 0.95 (0.81 to 1.08) |
| 75 to 90 | 1.57 (1.41 to 1.74) |

| Own goal difference | Home multiplier | Away multiplier |
| --- | ---: | ---: |
| 2+ behind | 1.04 (0.74 to 1.47) | 1.03 (0.77 to 1.37) |
| 1 behind | 1.06 (0.86 to 1.31) | 1.30 (1.08 to 1.56) |
| level | 1.11 (0.99 to 1.26) | 0.99 (0.86 to 1.14) |
| 1 ahead | 0.95 (0.79 to 1.13) | 0.84 (0.66 to 1.07) |
| 2+ ahead | 0.73 (0.56 to 0.95) | 1.09 (0.78 to 1.53) |

Match forecasts for the 280 matches from the first week after 100 matches, with the game-state parameters refitted before each week. 0.296 of them were draws. Lower is better for every loss.

| Forecast | Log loss | Brier | Scoreline log loss | Mean P(draw) |
| --- | ---: | ---: | ---: | ---: |
| Poisson, constant rates | 1.0583 | 0.6402 | 2.9856 | 0.246 |
| Poisson + game state | 1.0700 | 0.6482 | 2.9861 | 0.234 |
| Dixon-Coles rates, constant | 1.0500 | 0.6342 | 2.9475 | 0.240 |
| Dixon-Coles rates + game state | 1.0593 | 0.6402 | 2.9502 | 0.232 |
| Dixon-Coles with low-score correction | 1.0471 | 0.6325 | 2.9425 | 0.261 |

Draw calibration: mean predicted P(draw) / observed draw rate (matches), by predicted P(draw).

| Forecast | below 0.22 | 0.22 to 0.25 | 0.25 to 0.28 | 0.28 and up |
| --- | ---: | ---: | ---: | ---: |
| Poisson, constant rates | 0.186 / 0.288 (73) | 0.237 / 0.307 (88) | 0.260 / 0.309 (68) | 0.332 / 0.275 (51) |
| Poisson + game state | 0.175 / 0.284 (102) | 0.234 / 0.276 (58) | 0.264 / 0.329 (73) | 0.318 / 0.298 (47) |
| Dixon-Coles rates, constant | 0.184 / 0.364 (66) | 0.236 / 0.277 (101) | 0.263 / 0.247 (73) | 0.303 / 0.325 (40) |
| Dixon-Coles rates + game state | 0.174 / 0.305 (95) | 0.236 / 0.250 (72) | 0.266 / 0.319 (69) | 0.298 / 0.318 (44) |
| Dixon-Coles with low-score correction | 0.184 / 0.391 (46) | 0.239 / 0.250 (48) | 0.266 / 0.304 (92) | 0.306 / 0.266 (94) |

Season-odds Brier for 2025-26 (20 teams, 20,000 simulated seasons per checkpoint, Dixon-Coles rates), with game-state parameters fitted on the goal times before each checkpoint.

| After | Title: constant | Title: game state | Top four: constant | Top four: game state | Relegation: constant | Relegation: game state |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 rounds | 0.0026 | 0.0019 | 0.1358 | 0.1368 | 0.0661 | 0.0682 |
| 19 rounds | 0.0075 | 0.0074 | 0.0693 | 0.0699 | 0.0028 | 0.0027 |
| 28 rounds | 0.0073 | 0.0072 | 0.0455 | 0.0476 | 0.0032 | 0.0028 |
<!-- game-state:end -->

The fitted parameters show a real time effect: about 57% more goals than a flat rate in the last
15 minutes, and 31 to 35% fewer in the first half hour. The score effects are weaker. Away sides
a goal behind score about 30% faster, and home sides two up slow down, but the other intervals
include 1.

None of it improves the forecasts. With game state, match log loss, Brier and scoreline log loss
are all slightly worse on both base models, and the predicted draw rate falls, when 29.6% of
these matches were draws and every model already predicted too few. The time profile alone
cannot change a final score: under constant multipliers it only moves goals around the clock.
So the forecasts depend on the score multipliers, which are noisy with one season of data
(each week's refit sees about 100 to 370 matches). Dixon-Coles' low-score correction, one extra
parameter fitted on two seasons of final scores, remains the best forecast on every loss.

Season odds are mixed and differ by far less than the noise of 20 teams in a single season: game
state is better on title odds and later relegation odds and worse on top four. Averaged over the
nine cells it is slightly worse (0.0383 against 0.0378), so the season simulator keeps its
constant-rate defaults. More seasons of goal times would be the way to revisit this.

```bash
PYTHONPATH=engine/build-py python -m subspot_ml.game_state_backtest
```

## Engine benchmarks

Seasons simulated per second for a full 20-team, 380-fixture season, from
[`engine/bench/bench_season.cpp`](../engine/bench/bench_season.cpp). Each call simulates 10,000
seasons; figures are the median of three repetitions on the wall clock.

| Threads | Constant rates: time | Seasons per second | Game state: time | Seasons per second |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 160 ms | 62,700 | 382 ms | 26,200 |
| 2 | 82 ms | 122,500 | 195 ms | 51,300 |
| 4 | 44 ms | 228,100 | 108 ms | 92,400 |
| 8 | 31 ms | 325,800 | 75 ms | 132,700 |

"Constant rates" uses the default `GameStateParams`, which keep one Poisson draw per side; before
game state was added the same benchmark ran at 62,700, 122,200, 237,200 and 331,800 seasons per
second, so the defaults cost nothing beyond run-to-run noise. "Game state" uses a non-flat time
profile and score-dependent multipliers, which switch every match to the event-driven path: about
2.4 times slower, because each match now draws a waiting time and a side for every goal instead
of two Poisson counts.

Apple M4 (4 performance and 6 efficiency cores), Apple clang 21, Release build. Scaling is close
to linear up to 4 threads; past that the extra threads land on the slower efficiency cores.

```bash
cmake -S engine -B engine/build-bench -DCMAKE_BUILD_TYPE=Release \
  -DSUBSPOT_BUILD_TESTS=OFF -DSUBSPOT_BUILD_BENCHMARKS=ON
cmake --build engine/build-bench -j
engine/build-bench/subspot_bench --benchmark_repetitions=3 --benchmark_report_aggregates_only=true
```

## Core ML parity

The trained model is traced with `torch.jit.trace` and converted with coremltools in float32
(`ml/artifacts/GoalRates.mlpackage`, gitignored). A parity test checks Core ML against PyTorch to
a relative tolerance of 1e-5. Core ML prediction only runs on macOS, so CI runs that test on a
macOS runner.

```bash
python -m subspot_ml.export_coreml
```
