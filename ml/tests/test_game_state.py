import os

import numpy as np
import pandas as pd
import pytest

from subspot_ml.game_state_backtest import FORECASTS, match_table
from subspot_ml.models.game_state import (
    GameState,
    fit_game_state,
    scoreline_grid,
    timeline_events,
)
from subspot_ml.models.poisson import poisson_grid

TRUE = GameState(
    np.array([0.7, 0.9, 1.0, 1.0, 1.1, 1.3]),
    np.array([1.4, 1.2, 1.0, 0.85, 0.8]),
    np.array([1.5, 1.25, 1.0, 0.9, 0.75]),
)


def _simulate(mu_h: float, mu_a: float, params: GameState, rng) -> list[tuple[str, float]]:
    """One match's goals as (side, time), drawn bin by bin with exponential waits."""
    goals, home, away = [], 0, 0
    for b, share in enumerate(params.time_profile / 6):
        t, end = 15.0 * b, 15.0 * (b + 1)
        while True:
            rate_h = mu_h * share / 15 * params.home_multipliers[np.clip(home - away, -2, 2) + 2]
            rate_a = mu_a * share / 15 * params.away_multipliers[np.clip(away - home, -2, 2) + 2]
            t += rng.exponential(1 / (rate_h + rate_a))
            if t >= end:
                break
            if rng.uniform() * (rate_h + rate_a) < rate_h:
                home += 1
                goals.append(("home", t))
            else:
                away += 1
                goals.append(("away", t))
    return goals


def _season(n: int, params: GameState, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    matches, goals = [], []
    for i in range(n):
        mu_h, mu_a = rng.uniform(0.8, 2.2), rng.uniform(0.6, 1.8)
        date, home, away = pd.Timestamp("2025-08-01") + pd.Timedelta(days=i), f"h{i}", f"a{i}"
        matches.append((date, home, away, mu_h, mu_a))
        for side, t in _simulate(mu_h, mu_a, params, rng):
            # Store as a listed minute, which the loader places back at minute - 0.5.
            goals.append((date, home, away, side, int(t) + 1, 0, False))
    return (
        pd.DataFrame(matches, columns=["date", "home", "away", "home_xg", "away_xg"]),
        pd.DataFrame(
            goals, columns=["date", "home", "away", "side", "minute", "stoppage", "own_goal"]
        ),
    )


def test_flat_grid_is_independent_poisson() -> None:
    grid = scoreline_grid(1.6, 1.1)
    assert grid.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(grid[:10, :10], poisson_grid(1.6, 1.1, 9), atol=1e-12)


def test_trailing_boost_raises_draws_and_keeps_a_distribution() -> None:
    trailing = np.array([1.5, 1.5, 1, 1, 1])
    chase = GameState(home_multipliers=trailing, away_multipliers=trailing)
    grid = scoreline_grid(1.4, 1.2, chase)
    assert grid.sum() == pytest.approx(1.0)
    assert np.trace(grid) > np.trace(scoreline_grid(1.4, 1.2))


def test_events_order_goals_by_time_and_track_each_sides_state() -> None:
    matches = pd.DataFrame(
        [(pd.Timestamp("2025-08-16"), "x", "y", 1.5, 1.0)],
        columns=["date", "home", "away", "home_xg", "away_xg"],
    )
    goals = pd.DataFrame(
        # Listed home side first, as openfootball does, not in time order.
        [
            (pd.Timestamp("2025-08-16"), "x", "y", "home", 80, 0, False),
            (pd.Timestamp("2025-08-16"), "x", "y", "away", 45, 2, False),
        ],
        columns=["date", "home", "away", "side", "minute", "stoppage", "own_goal"],
    )
    events = timeline_events(matches, goals)
    assert events["goal_side"].tolist() == [1, 0]
    assert events["goal_bin"].tolist() == [2, 5]  # 45+2 stays in the first half
    assert events["goal_state"].tolist() == [2, 1]  # level, then home trailing 0-1
    np.testing.assert_allclose(events["bin_fraction"].sum(), 6.0)
    assert events["states"].tolist() == [[2, 2], [1, 3], [2, 2]]


def test_fit_recovers_known_parameters() -> None:
    matches, goals = _season(6000, TRUE)
    fit = fit_game_state(matches, goals)
    bounds = fit.intervals(z=3.0)
    for name in ("time_profile", "home_multipliers", "away_multipliers"):
        low, _, high = bounds[name]
        truth = getattr(TRUE, name)
        assert np.all((low < truth) & (truth < high)), name
    assert fit.params.time_profile.mean() == pytest.approx(1.0)


def test_fit_on_constant_rates_stays_near_one() -> None:
    matches, goals = _season(3000, GameState(), seed=1)
    fit = fit_game_state(matches, goals)
    np.testing.assert_allclose(fit.params.home_multipliers[1:4], 1.0, atol=0.12)
    np.testing.assert_allclose(fit.params.time_profile, 1.0, atol=0.12)


def test_exact_grid_matches_the_engine() -> None:
    if os.environ.get("SUBSPOT_REQUIRE_ENGINE"):  # CI builds the module, so never skip there
        import _engine as engine
    else:
        engine = pytest.importorskip("_engine")
    result = engine.simulate_match(
        1.5, 1.1, num_simulations=400_000, num_threads=4, seed=7, params=TRUE.to_engine(engine)
    )
    simulated = np.asarray(result.scoreline_grid).reshape(11, 11)
    exact = scoreline_grid(1.5, 1.1, TRUE)
    # 400,000 draws: about 0.0005 standard error on the commonest scorelines.
    np.testing.assert_allclose(simulated[:6, :6], exact[:6, :6], atol=0.002)


def test_match_table_scores_the_actual_scoreline() -> None:
    scored = pd.DataFrame({"home_goals": [2, 0], "away_goals": [1, 0]})
    sure = np.zeros((2, 11, 11))
    sure[0, 2, 1] = sure[1, 0, 0] = 1.0
    table, draw_rate = match_table({"matches": scored, **dict.fromkeys(FORECASTS, sure)})
    assert draw_rate == 0.5
    # A forecast certain of both scores has zero loss everywhere and P(draw) 0.5 on average.
    cells = [float(c) for c in table.splitlines()[2].strip("| ").split(" | ")[1:]]
    assert cells == pytest.approx([0.0, 0.0, 0.0, 0.5])
