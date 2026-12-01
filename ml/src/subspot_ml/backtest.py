"""Walk-forward backtest: Poisson baseline vs Dixon-Coles vs Pinnacle closing odds.

    python -m subspot_ml.backtest

Before each matchweek, every model is refitted on matches played strictly before that week
starts, then predicts the week. Nothing from the week being predicted, or after it, reaches the
fit, which is what keeps the scores honest.

Season roles:
- 2019-20: training data only (the first test week needs history to fit on).
- 2020-21: picks Dixon-Coles' time-decay rate xi by walk-forward log loss.
- 2021-22 onward: the reported results, scored with the xi chosen above.

Every forecast is scored on the same matches: those with Pinnacle closing odds and no team that
is missing from the training window.
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from subspot_ml.data.football_data import load_matches, season_url
from subspot_ml.evaluation.metrics import brier_score, calibration_table, log_loss
from subspot_ml.models.dixon_coles import DixonColes
from subspot_ml.models.poisson import PoissonBaseline

REPO_ROOT = Path(__file__).resolve().parents[3]
SEASONS = ("1920", "2021", "2122", "2223", "2324", "2425", "2526")
TUNING_SEASON = "2021"
TEST_SEASONS = SEASONS[2:]
XI_GRID = (0.0, 0.001, 0.002, 0.003, 0.005)
# Two seasons of history per fit. Older matches add little once decayed, and an unweighted
# Poisson fit on five years would be judged on stale ratings rather than on the model.
TRAIN_WINDOW = pd.Timedelta(days=730)
OUTCOME_COLUMNS = ("H", "D", "A")


class Model(Protocol):
    ratings: Any  # fitted ratings with a .teams tuple

    def predict_outcomes(self, home: str, away: str) -> np.ndarray: ...


# Given the training matches and the first day of the week being predicted, return a fitted model.
ModelFactory = Callable[[pd.DataFrame, pd.Timestamp], Model]


def load_seasons(data_dir: Path, seasons: tuple[str, ...] = SEASONS) -> pd.DataFrame:
    """Load each season's CSV from ``data_dir``, downloading any that are not cached yet."""
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        path = data_dir / f"{season}.csv"
        if not path.exists():
            urllib.request.urlretrieve(season_url(season), path)
        frames.append(load_matches(path).assign(season=season))
    return pd.concat(frames, ignore_index=True)


def matchweek(dates: pd.Series) -> pd.Series:
    """Tuesday-to-Monday weeks, so a weekend round and its Monday game share one refit."""
    return pd.to_datetime(dates).dt.to_period("W-MON")


def walk_forward(
    matches: pd.DataFrame, test: pd.Series, factories: dict[str, ModelFactory]
) -> pd.DataFrame:
    """Predict every ``test`` row, refitting each model once per matchweek on earlier matches.

    Returns one row per predicted match: its date, the ``fit_date`` the models were fitted
    before, and H/D/A probabilities per model. A model that has never seen one of the teams
    leaves NaN, so callers can score every forecast on the same matches.
    """
    dates = pd.to_datetime(matches["date"])
    rows = []
    for _, week in matches[test].groupby(matchweek(dates[test]), sort=True):
        fit_date = pd.to_datetime(week["date"]).min()
        train = matches[(dates < fit_date) & (dates >= fit_date - TRAIN_WINDOW)]
        models = {name: factory(train, fit_date) for name, factory in factories.items()}
        for idx, match in week.iterrows():
            row = {"index": idx, "date": match["date"], "fit_date": fit_date}
            for name, model in models.items():
                known = {match["home"], match["away"]} <= set(model.ratings.teams)
                probs = (
                    model.predict_outcomes(match["home"], match["away"]) if known else [np.nan] * 3
                )
                for outcome, p in zip(OUTCOME_COLUMNS, probs, strict=True):
                    row[f"{name}_{outcome}"] = p
            rows.append(row)
    return pd.DataFrame(rows).set_index("index")


def market_probabilities(matches: pd.DataFrame) -> np.ndarray:
    """De-margined Pinnacle closing probabilities: inverse odds scaled to sum to 1."""
    inverse = 1.0 / matches[["close_home", "close_draw", "close_away"]].to_numpy(dtype=float)
    return inverse / inverse.sum(axis=1, keepdims=True)


def forecasts(matches: pd.DataFrame, predictions: pd.DataFrame, names: list[str]) -> dict:
    """Probability arrays per forecast plus results, restricted to matches all of them cover."""
    scored = matches.loc[predictions.index].copy()
    market = market_probabilities(scored)
    for i, outcome in enumerate(OUTCOME_COLUMNS):
        scored[f"market_{outcome}"] = market[:, i]
    for name in names:
        for outcome in OUTCOME_COLUMNS:
            scored[f"{name}_{outcome}"] = predictions[f"{name}_{outcome}"]
    scored = scored.dropna(subset=[f"{n}_{o}" for n in [*names, "market"] for o in OUTCOME_COLUMNS])
    return {
        "season": scored["season"].to_numpy(),
        "result": scored["result"].to_numpy(),
        **{n: scored[[f"{n}_{o}" for o in OUTCOME_COLUMNS]].to_numpy() for n in [*names, "market"]},
    }


def dixon_coles_factory(xi: float) -> ModelFactory:
    return lambda train, fit_date: DixonColes(xi=xi).fit(train, as_of=fit_date)


def poisson_factory(train: pd.DataFrame, fit_date: pd.Timestamp) -> Model:
    return PoissonBaseline().fit(train)


def tune_xi(matches: pd.DataFrame) -> tuple[float, dict[float, float]]:
    """Choose xi by walk-forward log loss on the tuning season only."""
    test = matches["season"] == TUNING_SEASON
    losses = {}
    for xi in XI_GRID:
        f = forecasts(matches, walk_forward(matches, test, {"dc": dixon_coles_factory(xi)}), ["dc"])
        losses[xi] = log_loss(f["dc"], f["result"])
    return min(losses, key=losses.get), losses


def results_table(f: dict, names: dict[str, str]) -> str:
    """Markdown table of log loss and Brier score per season and overall."""
    labels = list(names.values())
    header = (
        "| Season | Matches | "
        + " | ".join(f"Log loss: {lab}" for lab in labels)
        + " | "
        + " | ".join(f"Brier: {lab}" for lab in labels)
        + " |"
    )
    lines = [header, "| --- | ---: |" + " ---: |" * (2 * len(labels))]
    seasons = [*sorted(set(f["season"])), "All"]
    for season in seasons:
        mask = np.ones(len(f["result"]), bool) if season == "All" else f["season"] == season
        cells_ll = [f"{log_loss(f[k][mask], f['result'][mask]):.4f}" for k in names]
        cells_br = [f"{brier_score(f[k][mask], f['result'][mask]):.4f}" for k in names]
        label = "**All**" if season == "All" else f"20{season[:2]}-{season[2:]}"
        lines.append(f"| {label} | {mask.sum()} | " + " | ".join(cells_ll + cells_br) + " |")
    return "\n".join(lines)


def calibration_markdown(f: dict, names: dict[str, str]) -> str:
    tables = {label: calibration_table(f[key], f["result"]) for key, label in names.items()}
    lines = ["| Forecast | Mean predicted | Observed | Count |", "| --- | ---: | ---: | ---: |"]
    for label, rows in tables.items():
        lines += [f"| {label} | {p:.3f} | {o:.3f} | {n} |" for p, o, n in rows]
    return "\n".join(lines)


def write_readme(readme: Path, body: str, block: str = "backtest") -> None:
    """Replace the text between ``<!-- {block}:start -->`` and ``<!-- {block}:end -->``."""
    start, end = f"<!-- {block}:start -->", f"<!-- {block}:end -->"
    text = readme.read_text()
    pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise ValueError(f"{readme} has no {start} ... {end} block to replace")
    readme.write_text(pattern.sub(lambda _: f"{start}\n{body}\n{end}", text))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "ml" / "data" / "raw")
    parser.add_argument("--readme", type=Path, default=REPO_ROOT / "README.md")
    args = parser.parse_args(argv)

    matches = load_seasons(args.data_dir)
    xi, tuning = tune_xi(matches)
    print("xi tuning on 2020-21 (log loss):", {k: round(v, 4) for k, v in tuning.items()})

    test = matches["season"].isin(TEST_SEASONS)
    factories = {"poisson": poisson_factory, "dixon_coles": dixon_coles_factory(xi)}
    predictions = walk_forward(matches, test, factories)
    f = forecasts(matches, predictions, list(factories))
    names = {"poisson": "Poisson", "dixon_coles": "Dixon-Coles", "market": "Closing odds"}
    skipped = int(test.sum()) - len(f["result"])

    body = "\n\n".join(
        [
            results_table(f, names),
            f"Dixon-Coles time decay xi = {xi} per day, chosen on 2020-21. "
            f"{skipped} test matches are left out because Pinnacle closing odds are missing or a "
            "team had no matches in the training window.",
            "Calibration (all three outcomes pooled, 10 bins):",
            calibration_markdown(f, {"dixon_coles": "Dixon-Coles", "market": "Closing odds"}),
        ]
    )
    print(body)
    write_readme(args.readme, body)
    print(f"Updated {args.readme}")


if __name__ == "__main__":
    main()
