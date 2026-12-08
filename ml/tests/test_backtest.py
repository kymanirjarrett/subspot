from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from subspot_ml import backtest
from subspot_ml.evaluation.metrics import calibration_table

TEAMS = ["a", "b", "c", "d"]


@pytest.fixture
def matches() -> pd.DataFrame:
    """Two 'seasons' of weekly round robins with closing odds."""
    rng = np.random.default_rng(1)
    rows = []
    date = pd.Timestamp("2022-08-06")  # a Saturday
    for season in ("2223", "2324"):
        for _ in range(12):
            for home, away in [("a", "b"), ("c", "d"), ("a", "c"), ("b", "d")]:
                hg, ag = rng.poisson(1.5), rng.poisson(1.1)
                result = "H" if hg > ag else "A" if hg < ag else "D"
                rows.append((date, home, away, hg, ag, result, 2.1, 3.4, 3.6, season))
            date += pd.Timedelta(days=7)
    cols = [
        "date",
        "home",
        "away",
        "home_goals",
        "away_goals",
        "result",
        "close_home",
        "close_draw",
        "close_away",
        "season",
    ]
    return pd.DataFrame(rows, columns=cols)


class Spy:
    """A model that records what it was trained on and predicts uniformly."""

    def __init__(self, train: pd.DataFrame, fit_date: pd.Timestamp, calls: list) -> None:
        self.ratings = type("R", (), {"teams": tuple(TEAMS)})
        calls.append((pd.to_datetime(train["date"]).max(), fit_date))

    def predict_outcomes(self, home: str, away: str) -> np.ndarray:
        return np.full(3, 1 / 3)


def test_no_fit_sees_a_match_on_or_after_its_prediction_date(matches) -> None:
    calls: list = []
    test = matches["season"] == "2324"
    preds = backtest.walk_forward(matches, test, {"spy": lambda tr, d: Spy(tr, d, calls)})
    assert len(preds) == test.sum()
    assert all(train_max < fit_date for train_max, fit_date in calls)
    assert (pd.to_datetime(preds["date"]) >= preds["fit_date"]).all()
    # The last test week is trained on everything before it, including earlier test weeks.
    assert calls[-1][0] == pd.to_datetime(matches["date"]).iloc[-5]


def test_unseen_team_is_left_out_of_scoring(matches) -> None:
    extra = matches.iloc[[-1]].assign(
        home="newcomer", date=matches["date"].max() + pd.Timedelta(days=7)
    )
    df = pd.concat([matches, extra], ignore_index=True)
    test = df["season"] == "2324"
    preds = backtest.walk_forward(df, test, {"poisson": backtest.poisson_factory})
    f = backtest.forecasts(df, preds, ["poisson"])
    assert len(f["result"]) == test.sum() - 1


def test_market_probabilities_remove_margin(matches) -> None:
    probs = backtest.market_probabilities(matches.head(3))
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_calibration_table_bins_cover_every_probability() -> None:
    probs = np.array([[0.5, 0.3, 0.2], [0.7, 0.2, 0.1]])
    rows = calibration_table(probs, ["H", "A"])
    assert sum(n for _, _, n in rows) == probs.size


def test_write_results_block_replaces_only_the_marked_block(tmp_path: Path) -> None:
    results = tmp_path / "results.md"
    results.write_text("intro\n<!-- x:start -->\nold\n<!-- x:end -->\noutro\n")
    backtest.write_results_block(results, "new", block="x")
    assert results.read_text() == "intro\n<!-- x:start -->\nnew\n<!-- x:end -->\noutro\n"


def test_write_results_block_without_markers_raises(tmp_path: Path) -> None:
    results = tmp_path / "results.md"
    results.write_text("no markers")
    with pytest.raises(ValueError, match="backtest:start"):
        backtest.write_results_block(results, "new")
