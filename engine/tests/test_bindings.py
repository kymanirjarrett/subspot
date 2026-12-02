"""Checks the pybind11 module the ML backtests will call. Run with the built module on the path:
PYTHONPATH=engine/build-py pytest engine/tests/test_bindings.py
"""

import math

import _engine as engine
import pytest


def test_match_simulation_matches_closed_form():
    sim = engine.simulate_match(1.5, 1.2, 50_000, 2)
    exact = engine.exact_poisson_outcomes(1.5, 1.2)
    assert sim.outcomes.home_win == pytest.approx(exact.home_win, abs=0.01)


def test_two_team_season_matches_hand_computed_answer():
    # One match left between level teams: A is champion on a win, or on a draw half the time.
    exact = engine.exact_poisson_outcomes(1.4, 1.1)
    result = engine.simulate_season(
        [(0, 0, 0), (0, 0, 0)],
        [(0, 1, 1.4, 1.1)],
        num_simulations=100_000,
        num_threads=2,
        top_spots=1,
        relegation_spots=1,
    )
    assert result.title[0] == pytest.approx(exact.home_win + exact.draw / 2, abs=0.006)
    assert math.fsum(result.title) == pytest.approx(1.0)
    assert len(result.position_probs) == result.num_teams**2


def test_season_is_deterministic_for_a_seed():
    args = ([(3, 2, 1), (1, 1, 1), (0, 0, 1)], [(0, 1, 1.3, 1.0), (2, 0, 1.1, 1.2)])
    a = engine.simulate_season(
        *args, num_simulations=5_000, seed=9, top_spots=1, relegation_spots=1
    )
    b = engine.simulate_season(
        *args, num_simulations=5_000, seed=9, top_spots=1, relegation_spots=1
    )
    assert a.position_probs == b.position_probs


def test_invalid_fixture_raises_value_error():
    with pytest.raises(ValueError):
        engine.simulate_season(
            [(0, 0, 0), (0, 0, 0)], [(0, 5, 1.0, 1.0)], top_spots=1, relegation_spots=1
        )


@pytest.mark.parametrize(
    ("table", "fixtures", "sims"),
    [
        ([(0, 0, 0), (0, 0, 0)], [(0, 1, 0.0, 1.0)], 100),
        ([(0, 0, 0), (0, 0, 0)], [(0, 1, 1.0, 1.0)], 0),
        # Used to overflow int and write past the points histogram.
        ([(2_147_483_646, 0, 0), (0, 0, 0)], [(0, 1, 1.0, 1.0)], 100),
    ],
)
def test_invalid_season_input_raises_value_error(table, fixtures, sims):
    with pytest.raises(ValueError):
        engine.simulate_season(
            table, fixtures, num_simulations=sims, top_spots=1, relegation_spots=1
        )


def test_oversized_scoreline_grid_raises_value_error():
    with pytest.raises(ValueError):
        engine.simulate_match(1.0, 1.0, 100, 1, max_goals=46_341)
