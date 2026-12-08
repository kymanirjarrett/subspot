"""Game-state backtest: do time- and score-dependent scoring rates beat constant rates?

    python -m subspot_ml.game_state_backtest

Needs the engine's pybind11 module (``_engine``) on the path for the season odds; see
docs/results.md.

Only 2025-26 has goal times (openfootball), so everything here is that one season:

1. Before each matchweek, Dixon-Coles and the plain Poisson model are fitted on the two years
   before it, as in the main backtest, giving every 2025-26 match its pre-match expected goals.
2. From the first week after 100 matches, the game-state parameters are refitted before each
   week on the goal times of every earlier 2025-26 match, given those matches' pre-match rates,
   once for each base model. The week is then scored with and without them.
3. Match forecasts are exact scoreline distributions (``models.game_state.scoreline_grid``),
   which the engine's simulation matches up to Monte Carlo noise (see the tests).
4. Season odds rerun the season backtest's 2025-26 checkpoints through the C++ simulator, with
   constant rates and with game-state parameters fitted on the goal times before each checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from subspot_ml.backtest import (
    REPO_ROOT,
    TRAIN_WINDOW,
    load_seasons,
    matchweek,
    write_results_block,
)
from subspot_ml.data.openfootball import load_goal_timelines
from subspot_ml.evaluation.metrics import brier_score, log_loss
from subspot_ml.models.dixon_coles import DixonColes
from subspot_ml.models.game_state import GameStateFit, fit_game_state, scoreline_grid
from subspot_ml.models.poisson import PoissonBaseline, outcomes, poisson_grid
from subspot_ml.season_backtest import (
    CHECKPOINTS,
    EVENTS,
    SIMULATIONS,
    XI,
    brier,
    checkpoint_forecasts,
    load_engine,
)

SEASON = "2526"
DRAW_BINS = (0.0, 0.22, 0.25, 0.28, 1.0)
FORECASTS = {
    "poisson": "Poisson, constant rates",
    "poisson_gs": "Poisson + game state",
    "dc": "Dixon-Coles rates, constant",
    "dc_gs": "Dixon-Coles rates + game state",
    "dc_tau": "Dixon-Coles with low-score correction",
}


def season_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """2025-26 matches with walk-forward pre-match rates from both models, in date order.

    Matches with a team missing from the training window (promoted teams in week one) are left
    out, as in the main backtest.
    """
    dates = pd.to_datetime(matches["date"])
    this = matches["season"] == SEASON
    rows = []
    for _, week in matches[this].groupby(matchweek(dates[this]), sort=True):
        fit_date = pd.to_datetime(week["date"]).min()
        train = matches[(dates < fit_date) & (dates >= fit_date - TRAIN_WINDOW)]
        dc, poisson = DixonColes(xi=XI).fit(train, as_of=fit_date), PoissonBaseline().fit(train)
        for match in week.itertuples():
            if not {match.home, match.away} <= set(dc.ratings.teams):
                continue
            rows.append(
                {
                    "date": match.date,
                    "home": match.home,
                    "away": match.away,
                    "home_goals": match.home_goals,
                    "away_goals": match.away_goals,
                    "fit_date": fit_date,
                    "dc": dc.expected_goals(match.home, match.away),
                    "poisson": poisson.expected_goals(match.home, match.away),
                    "dc_tau_grid": dc.scoreline_grid(match.home, match.away),
                }
            )
    return pd.DataFrame(rows).sort_values("date", kind="stable", ignore_index=True)


def fit_on(played: pd.DataFrame, goals: pd.DataFrame, base: str) -> GameStateFit:
    """Game-state fit on ``played`` with ``base`` ("dc" or "poisson") pre-match rates."""
    rates = pd.DataFrame(played[base].tolist(), columns=["home_xg", "away_xg"], index=played.index)
    return fit_game_state(played[["date", "home", "away"]].join(rates), goals)


def match_forecasts(season: pd.DataFrame, goals: pd.DataFrame, start: pd.Timestamp) -> dict:
    """Scoreline grids per forecast for every match in weeks starting on or after ``start``."""
    grids = {name: [] for name in FORECASTS}
    scored = season[season["fit_date"] >= start]
    for fit_date, week in scored.groupby("fit_date", sort=True):
        played = season[season["date"] < fit_date]
        params = {base: fit_on(played, goals, base).params for base in ("dc", "poisson")}
        for match in week.itertuples():
            grids["poisson"].append(poisson_grid(*match.poisson))
            grids["poisson_gs"].append(scoreline_grid(*match.poisson, params["poisson"]))
            grids["dc"].append(poisson_grid(*match.dc))
            grids["dc_gs"].append(scoreline_grid(*match.dc, params["dc"]))
            grids["dc_tau"].append(match.dc_tau_grid)
    return {"matches": scored, **{name: np.stack(g) for name, g in grids.items()}}


def match_table(f: dict) -> tuple[str, float]:
    scored = f["matches"]
    home, away = scored["home_goals"].to_numpy(), scored["away_goals"].to_numpy()
    result = np.where(home > away, "H", np.where(home == away, "D", "A"))
    lines = [
        "| Forecast | Log loss | Brier | Scoreline log loss | Mean P(draw) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, label in FORECASTS.items():
        grids = f[name]
        probs = np.array([outcomes(g) for g in grids])
        # Scores beyond the grid count in its last row or column (none in 2025-26 reach 10).
        exact = grids[np.arange(len(grids)), np.minimum(home, 10), np.minimum(away, 10)]
        lines.append(
            f"| {label} | {log_loss(probs, result):.4f} | {brier_score(probs, result):.4f} | "
            f"{-np.mean(np.log(np.maximum(exact, 1e-15))):.4f} | {probs[:, 1].mean():.3f} |"
        )
    return "\n".join(lines), float(np.mean(result == "D"))


def draw_table(f: dict) -> str:
    scored = f["matches"]
    drew = (scored["home_goals"] == scored["away_goals"]).to_numpy(float)
    labels = [f"{lo:.2f} to {hi:.2f}" for lo, hi in zip(DRAW_BINS, DRAW_BINS[1:], strict=False)]
    labels[0], labels[-1] = f"below {DRAW_BINS[1]:.2f}", f"{DRAW_BINS[-2]:.2f} and up"
    lines = ["| Forecast | " + " | ".join(labels) + " |", "| --- |" + " ---: |" * len(labels)]
    for name, label in FORECASTS.items():
        draw = np.array([np.trace(g) / g.sum() for g in f[name]])
        which = np.digitize(draw, DRAW_BINS[1:-1])
        cells = [
            f"{draw[which == b].mean():.3f} / {drew[which == b].mean():.3f} ({(which == b).sum()})"
            if (which == b).any()
            else "none"
            for b in range(len(labels))
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def params_table(fit: GameStateFit) -> str:
    bounds = fit.intervals()

    def cell(name: str, i: int) -> str:
        low, mid, high = bounds[name][:, i]
        return f"{mid:.2f} ({low:.2f} to {high:.2f})"

    lines = ["| Minutes | Scoring rate vs flat |", "| --- | ---: |"]
    lines += [f"| {15 * b} to {15 * (b + 1)} | {cell('time_profile', b)} |" for b in range(6)]
    states = ["2+ behind", "1 behind", "level", "1 ahead", "2+ ahead"]
    lines += ["", "| Own goal difference | Home multiplier | Away multiplier |"]
    lines += ["| --- | ---: | ---: |"]
    lines += [
        f"| {s} | {cell('home_multipliers', i)} | {cell('away_multipliers', i)} |"
        for i, s in enumerate(states)
    ]
    return "\n".join(lines)


def season_odds(engine, matches: pd.DataFrame, season: pd.DataFrame, goals: pd.DataFrame) -> str:
    """Season-odds Brier per checkpoint with constant and game-state rates (Dixon-Coles base)."""
    this = matches[matches["season"] == SEASON].sort_values("date", kind="stable")
    labels = {"title": "Title", "top": "Top four", "relegation": "Relegation"}
    header = " | ".join(f"{labels[e]}: constant | {labels[e]}: game state" for e in EVENTS)
    lines = [f"| After | {header} |", "| --- |" + " ---: |" * (2 * len(EVENTS))]
    for played_count in CHECKPOINTS:
        cutoff = pd.to_datetime(this["date"]).iloc[played_count]
        fit = fit_on(season[season["date"] < cutoff], goals, "dc")
        constant = checkpoint_forecasts(engine, matches, SEASON, played_count)
        state = checkpoint_forecasts(
            engine, matches, SEASON, played_count, params=fit.params.to_engine(engine)
        )
        cells = [
            f"{brier(run['model'][e], constant['actual'][e]):.4f}"
            for e in EVENTS
            for run in (constant, state)
        ]
        lines.append(f"| {played_count // 10} rounds | " + " | ".join(cells) + " |")
        print(f"season odds after {played_count} matches done")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "ml" / "data" / "raw")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "docs" / "results.md")
    args = parser.parse_args(argv)

    engine = load_engine()
    matches = load_seasons(args.data_dir)
    goals = load_goal_timelines(args.data_dir)
    season = season_matches(matches)
    this = matches[matches["season"] == SEASON].sort_values("date", kind="stable")
    start = pd.to_datetime(this["date"]).iloc[CHECKPOINTS[0]]

    full = fit_on(season, goals, "dc")
    f = match_forecasts(season, goals, start)
    table, draw_rate = match_table(f)
    body = "\n\n".join(
        [
            f"Fitted on all {full.matches} 2025-26 matches ({full.goals} goals) with Dixon-Coles "
            "pre-match rates. Each value has a 95% interval; 1 means no effect.",
            params_table(full),
            f"Match forecasts for the {len(f['matches'])} matches from the first week after "
            f"{CHECKPOINTS[0]} matches, with the game-state parameters refitted before each week. "
            f"{draw_rate:.3f} of them were draws. Lower is better for every loss.",
            table,
            "Draw calibration: mean predicted P(draw) / observed draw rate (matches), by "
            "predicted P(draw).",
            draw_table(f),
            f"Season-odds Brier for 2025-26 (20 teams, {SIMULATIONS:,} simulated seasons per "
            "checkpoint, Dixon-Coles rates), with game-state parameters fitted on the goal times "
            "before each checkpoint.",
            season_odds(engine, matches, season, goals),
        ]
    )
    print(body)
    write_results_block(args.results, body, block="game-state")
    print(f"Updated {args.results}")


if __name__ == "__main__":
    main()
