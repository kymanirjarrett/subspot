"""Season-odds backtest: model rates fed to the C++ season simulator, scored on how seasons ended.

    python -m subspot_ml.season_backtest

Needs the engine's pybind11 module (``_engine``) on the path; see docs/results.md.

At three checkpoints in each test season (after 10, 19 and 28 rounds, that is 100, 190 and 280
matches), Dixon-Coles is fitted on the two years before the checkpoint, every remaining fixture
gets expected goals, and the same C++ simulator the iOS app ships plays out the rest of the season.
Title, top-four and relegation probabilities are then scored against the final table with the
Brier score, next to a baseline that gives every remaining match league-average rates, so only
the current table separates the teams.

The simulator draws independent Poisson goals, so Dixon-Coles' low-score correction is not used
here; it moves single-match draw odds slightly and season odds very little.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from subspot_ml.backtest import (
    REPO_ROOT,
    TEST_SEASONS,
    TRAIN_WINDOW,
    load_seasons,
    write_results_block,
)
from subspot_ml.data.table import league_table
from subspot_ml.models.dixon_coles import DixonColes

CHECKPOINTS = (100, 190, 280)  # matches played: after rounds 10, 19 and 28
SIMULATIONS = 20_000
XI = 0.003  # chosen on 2020-21 by `python -m subspot_ml.backtest`
TOP_SPOTS, RELEGATION_SPOTS = 4, 3
EVENTS = ("title", "top", "relegation")


def load_engine() -> ModuleType:
    try:
        import _engine
    except ImportError as error:
        raise ImportError(
            "The season backtest needs the engine's Python module. Build it (see docs/results.md) "
            "and put the build directory on PYTHONPATH."
        ) from error
    return _engine


def standings(played: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """Points, goals for and goals against per team, indexed by team in ``teams`` order."""
    table = pd.DataFrame(league_table(played, teams)).set_index("id")
    return table[["points", "goalsFor", "goalsAgainst"]].set_axis(
        ["points", "goals_for", "goals_against"], axis=1
    )


def final_positions(season: pd.DataFrame, teams: list[str]) -> pd.Series:
    """Each team's final position (0 = champions), ranked by points, goal difference, goals."""
    table = standings(season, teams)
    table["goal_diff"] = table["goals_for"] - table["goals_against"]
    order = table.sort_values(["points", "goal_diff", "goals_for"], ascending=False).index
    return pd.Series(range(len(order)), index=order).reindex(teams)


def outcomes(positions: pd.Series) -> dict[str, np.ndarray]:
    """1/0 per team for each event, in ``positions`` order."""
    n = len(positions)
    return {
        "title": (positions == 0).to_numpy(float),
        "top": (positions < TOP_SPOTS).to_numpy(float),
        "relegation": (positions >= n - RELEGATION_SPOTS).to_numpy(float),
    }


def simulate(
    engine: ModuleType,
    table: pd.DataFrame,
    fixtures: pd.DataFrame,
    rates: np.ndarray,
    params: object | None = None,
) -> dict[str, np.ndarray]:
    """Title, top-four and relegation probabilities per team from the C++ season simulator.

    ``params`` is an ``engine.GameStateParams``; the default plays constant scoring rates.
    """
    index = {team: i for i, team in enumerate(table.index)}
    result = engine.simulate_season(
        [tuple(int(v) for v in row) for row in table.to_numpy()],
        [
            (index[h], index[a], float(rh), float(ra))
            for h, a, (rh, ra) in zip(fixtures["home"], fixtures["away"], rates, strict=True)
        ],
        num_simulations=SIMULATIONS,
        num_threads=os.cpu_count() or 1,
        seed=2024,
        top_spots=TOP_SPOTS,
        relegation_spots=RELEGATION_SPOTS,
        params=params or engine.GameStateParams(),
    )
    return {event: np.asarray(getattr(result, event)) for event in EVENTS}


def checkpoint_forecasts(
    engine: ModuleType,
    matches: pd.DataFrame,
    season: str,
    played_count: int,
    params: object | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Model and baseline season odds after ``played_count`` matches, plus what happened.

    ``params`` (an ``engine.GameStateParams``) applies to the model's simulation only.
    """
    dates = pd.to_datetime(matches["date"])
    this = matches[matches["season"] == season].sort_values("date", kind="stable")
    # Cut on a date, so no match from the checkpoint's day leaks into the fit.
    cutoff = pd.to_datetime(this["date"]).iloc[played_count]
    this_dates = pd.to_datetime(this["date"])
    played, remaining = this[this_dates < cutoff], this[this_dates >= cutoff]
    teams = sorted(set(this["home"]) | set(this["away"]))

    train = matches[(dates < cutoff) & (dates >= cutoff - TRAIN_WINDOW)]
    model = DixonColes(xi=XI).fit(train, as_of=cutoff)
    model_rates = np.array(
        [
            model.expected_goals(h, a)
            for h, a in zip(remaining["home"], remaining["away"], strict=True)
        ]
    )
    average = (train["home_goals"].mean(), train["away_goals"].mean())
    baseline_rates = np.tile(average, (len(remaining), 1))

    table = standings(played, teams)
    return {
        "model": simulate(engine, table, remaining, model_rates, params),
        "baseline": simulate(engine, table, remaining, baseline_rates),
        "actual": outcomes(final_positions(this, teams)),
    }


def brier(probs: np.ndarray, happened: np.ndarray) -> float:
    return float(np.mean((probs - happened) ** 2))


def results_table(results: list[dict]) -> str:
    """Markdown table of mean Brier scores per checkpoint, model vs baseline, for each event."""
    labels = {"title": "Title", "top": "Top four", "relegation": "Relegation"}
    header = "| After | Seasons | " + " | ".join(
        f"{labels[e]}: model | {labels[e]}: baseline" for e in EVENTS
    )
    lines = [header + " |", "| --- | ---: |" + " ---: |" * (2 * len(EVENTS))]
    for played in CHECKPOINTS:
        rows = [r for r in results if r["played"] == played]
        cells = []
        for event in EVENTS:
            for kind in ("model", "baseline"):
                scores = [brier(r[kind][event], r["actual"][event]) for r in rows]
                cells.append(f"{np.mean(scores):.4f}")
        lines.append(f"| {played // 10} rounds | {len(rows)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "ml" / "data" / "raw")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "docs" / "results.md")
    args = parser.parse_args(argv)

    engine = load_engine()
    matches = load_seasons(args.data_dir)
    results = []
    for season in TEST_SEASONS:
        for played in CHECKPOINTS:
            results.append(
                {"played": played, **checkpoint_forecasts(engine, matches, season, played)}
            )
            print(f"{season}: after {played} matches done")

    seasons = ", ".join(f"20{s[:2]}-{s[2:]}" for s in TEST_SEASONS)
    body = "\n\n".join(
        [
            results_table(results),
            f"Brier score (lower is better), averaged over the 20 teams and the test seasons "
            f"({seasons}). {SIMULATIONS:,} simulated seasons per checkpoint; Dixon-Coles uses "
            f"xi = {XI}.",
        ]
    )
    print(body)
    write_results_block(args.results, body, block="season-backtest")
    print(f"Updated {args.results}")


if __name__ == "__main__":
    main()
