import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult
from scipy.stats import poisson

from subspot_ml.models import dixon_coles
from subspot_ml.models.dixon_coles import DixonColes, low_score_correction

TRUE_ATTACK = {"a": 0.4, "b": 0.1, "c": -0.1, "d": -0.4}
TRUE_DEFENCE = {"a": 0.3, "b": 0.0, "c": 0.0, "d": -0.3}
TRUE_HOME_ADV = 0.25
TRUE_RHO = -0.1


def _sample_dixon_coles(rng: np.random.Generator, mu_h: float, mu_a: float) -> tuple[int, int]:
    """Draw a scoreline from the Dixon-Coles distribution by rejection from independent Poissons."""
    tau_max = max(
        1.0,
        *low_score_correction(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), mu_h, mu_a, TRUE_RHO),
    )
    while True:
        h, a = rng.poisson(mu_h), rng.poisson(mu_a)
        if rng.random() * tau_max < low_score_correction(
            np.array(h), np.array(a), mu_h, mu_a, TRUE_RHO
        ):
            return h, a


@pytest.fixture(scope="module")
def synthetic_matches() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    date = pd.Timestamp("2020-01-01")
    for _ in range(150):
        for home in TRUE_ATTACK:
            for away in TRUE_ATTACK:
                if home == away:
                    continue
                mu_h = np.exp(TRUE_HOME_ADV + TRUE_ATTACK[home] - TRUE_DEFENCE[away])
                mu_a = np.exp(TRUE_ATTACK[away] - TRUE_DEFENCE[home])
                rows.append((date, home, away, *_sample_dixon_coles(rng, mu_h, mu_a)))
        date += pd.Timedelta(days=1)
    return pd.DataFrame(rows, columns=["date", "home", "away", "home_goals", "away_goals"])


def test_correction_only_touches_four_low_scorelines() -> None:
    goals = np.arange(5)
    tau = low_score_correction(goals[:, None], goals[None, :], 1.5, 1.2, -0.1)
    low = np.zeros((5, 5), bool)
    low[:2, :2] = True
    assert np.all(tau[~low] == 1.0)
    assert np.all(tau[low] != 1.0)


def test_predicted_grid_differs_from_poisson_only_at_low_scores(synthetic_matches) -> None:
    model = DixonColes(xi=0.0).fit(synthetic_matches)
    grid = model.scoreline_grid("b", "c", max_goals=12)
    mu_h, mu_a = model.expected_goals("b", "c")
    goals = np.arange(13)
    independent = np.outer(poisson.pmf(goals, mu_h), poisson.pmf(goals, mu_a))
    ratio = grid / independent
    # Outside the 2x2 corner, each scoreline is the Poisson one times one renormalizing constant.
    outside = ratio[2:, :].ravel().tolist() + ratio[:2, 2:].ravel().tolist()
    assert np.allclose(outside, outside[0])
    assert not np.isclose(ratio[0, 0], outside[0])
    assert grid.sum() == pytest.approx(1.0)


def test_fit_recovers_known_parameters(synthetic_matches) -> None:
    r = DixonColes(xi=0.0).fit(synthetic_matches).ratings
    assert r is not None
    assert r.home_advantage == pytest.approx(TRUE_HOME_ADV, abs=0.05)
    assert r.rho == pytest.approx(TRUE_RHO, abs=0.05)
    fitted = dict(zip(r.teams, r.attack, strict=True))
    for team, true_value in TRUE_ATTACK.items():
        assert fitted[team] == pytest.approx(true_value, abs=0.07)


def test_time_decay_favours_recent_form() -> None:
    # "a" lost every old match and won every recent one; decay should rate it above "b".
    old = [(pd.Timestamp("2020-01-01") + pd.Timedelta(days=i), "a", "b", 0, 2) for i in range(20)]
    new = [(pd.Timestamp("2021-06-01") + pd.Timedelta(days=i), "a", "b", 2, 0) for i in range(10)]
    df = pd.DataFrame(old + new, columns=["date", "home", "away", "home_goals", "away_goals"])
    flat = DixonColes(xi=0.0).fit(df).predict_outcomes("a", "b")
    decayed = DixonColes(xi=0.01).fit(df).predict_outcomes("a", "b")
    assert decayed[0] > flat[0]


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        DixonColes().predict_outcomes("a", "b")


def test_fit_raises_when_the_optimizer_fails(
    synthetic_matches: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(fun, x0, **kwargs):
        return OptimizeResult(success=False, message="stub failure", x=x0)

    monkeypatch.setattr(dixon_coles, "minimize", failed)
    with pytest.raises(RuntimeError, match="Dixon-Coles fit did not converge: stub failure"):
        dixon_coles.DixonColes().fit(synthetic_matches)
