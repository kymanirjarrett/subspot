import os

import numpy as np
import pandas as pd
import pytest

from subspot_ml.season_backtest import (
    brier,
    checkpoint_forecasts,
    final_positions,
    outcomes,
    standings,
)

TEAMS = ["a", "b", "c", "d"]


def _match(date: str, home: str, away: str, hg: int, ag: int, season: str = "2425") -> dict:
    return {
        "date": pd.Timestamp(date),
        "home": home,
        "away": away,
        "home_goals": hg,
        "away_goals": ag,
        "season": season,
    }


def test_standings_count_points_and_goals() -> None:
    played = pd.DataFrame(
        [_match("2024-08-10", "a", "b", 2, 0), _match("2024-08-11", "c", "d", 1, 1)]
    )
    table = standings(played, TEAMS)
    assert table.loc["a"].tolist() == [3, 2, 0]
    assert table.loc["b"].tolist() == [0, 0, 2]
    assert table.loc[["c", "d"], "points"].tolist() == [1, 1]


def test_final_positions_break_ties_on_goal_difference_then_goals() -> None:
    season = pd.DataFrame(
        [
            _match("2024-08-10", "a", "b", 3, 0),  # a +3
            _match("2024-08-11", "c", "d", 4, 2),  # c +2, level with a on points
            _match("2024-08-12", "b", "d", 2, 2),
        ]
    )
    positions = final_positions(season, TEAMS)
    assert positions["a"] == 0 and positions["c"] == 1
    # b and d are level on points and goal difference; d scored more.
    assert positions["d"] == 2 and positions["b"] == 3


def test_outcomes_mark_the_right_teams() -> None:
    positions = pd.Series(range(20), index=[f"t{i}" for i in range(20)])
    events = outcomes(positions)
    assert events["title"].sum() == 1 and events["title"][0] == 1
    assert events["top"][:4].sum() == 4 and events["top"].sum() == 4
    assert events["relegation"][-3:].sum() == 3 and events["relegation"].sum() == 3


def test_brier() -> None:
    assert brier(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.0
    assert brier(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == pytest.approx(0.25)


def test_checkpoint_uses_the_engine_and_only_earlier_matches() -> None:
    if os.environ.get("SUBSPOT_REQUIRE_ENGINE"):  # CI builds the module, so never skip there
        import _engine as engine
    else:
        engine = pytest.importorskip("_engine")
    rng = np.random.default_rng(1)
    rows, date = [], pd.Timestamp("2023-08-12")
    strength = {"a": 2.2, "b": 1.4, "c": 1.0, "d": 0.6}
    for season in ("2324", "2425"):
        for _ in range(6):  # six rounds of the full double round robin per season
            for home in TEAMS:
                for away in TEAMS:
                    if home != away:
                        hg, ag = rng.poisson(strength[home] * 1.2), rng.poisson(strength[away])
                        rows.append(_match(str(date.date()), home, away, hg, ag, season))
                        date += pd.Timedelta(days=1)
    matches = pd.DataFrame(rows)

    played = 36  # half of this season's 72 matches
    result = checkpoint_forecasts(engine, matches, "2425", played)
    for kind in ("model", "baseline"):
        assert result[kind]["title"].sum() == pytest.approx(1.0)
        assert result[kind]["top"].sum() == pytest.approx(4.0)
    # The model has seen a's strength; the baseline only sees the table at the cutoff.
    assert result["model"]["title"][0] == max(result["model"]["title"])
    assert result["actual"]["title"].sum() == 1
