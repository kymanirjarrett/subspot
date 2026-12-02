from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from subspot_ml.backtest import forecasts, walk_forward  # noqa: E402
from subspot_ml.models.neural import NeuralGoals  # noqa: E402
from subspot_ml.models.poisson import PoissonBaseline  # noqa: E402

TRUE_ATTACK = {"a": 0.4, "b": 0.1, "c": -0.1, "d": -0.4}
TRUE_DEFENCE = {"a": 0.3, "b": 0.0, "c": 0.0, "d": -0.3}
TRUE_HOME_ADV = 0.25


def _true_rates(home: str, away: str) -> tuple[float, float]:
    mu_h = np.exp(TRUE_HOME_ADV + TRUE_ATTACK[home] - TRUE_DEFENCE[away])
    mu_a = np.exp(TRUE_ATTACK[away] - TRUE_DEFENCE[home])
    return float(mu_h), float(mu_a)


@pytest.fixture(scope="module")
def synthetic_matches() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    date = pd.Timestamp("2022-08-06")
    for _ in range(150):
        for home in TRUE_ATTACK:
            for away in TRUE_ATTACK:
                if home != away:
                    mu_h, mu_a = _true_rates(home, away)
                    hg, ag = rng.poisson(mu_h), rng.poisson(mu_a)
                    result = "H" if hg > ag else "A" if hg < ag else "D"
                    rows.append((date, home, away, hg, ag, result, 2.1, 3.4, 3.6, "2223"))
        date += pd.Timedelta(days=1)
    cols = ["date", "home", "away", "home_goals", "away_goals", "result"]
    return pd.DataFrame(rows, columns=[*cols, "close_home", "close_draw", "close_away", "season"])


def test_fit_matches_the_poisson_maximum_likelihood(synthetic_matches) -> None:
    # With the style term small and no decay, the model is the Maher Poisson model, so its rates
    # should match the classical fit (the sample is too noisy to pin them to the true rates).
    model = NeuralGoals(dim=1, l2=0.1, xi=0.0).fit(synthetic_matches)
    baseline = PoissonBaseline().fit(synthetic_matches)
    for home, away in [("a", "d"), ("d", "a"), ("b", "c")]:
        expected = baseline.expected_goals(home, away)
        assert model.expected_goals(home, away) == pytest.approx(expected, rel=0.05)
        assert model.expected_goals(home, away) == pytest.approx(_true_rates(home, away), rel=0.15)


def test_predictions_are_probabilities_and_ordered(synthetic_matches) -> None:
    probs = NeuralGoals(xi=0.0).fit(synthetic_matches).predict_outcomes("a", "d")
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0] > probs[2]


def test_same_seed_is_deterministic(synthetic_matches) -> None:
    a = NeuralGoals(seed=3).fit(synthetic_matches).predict_outcomes("b", "c")
    b = NeuralGoals(seed=3).fit(synthetic_matches).predict_outcomes("b", "c")
    assert np.array_equal(a, b)


def test_save_and_load_round_trip(synthetic_matches, tmp_path: Path) -> None:
    model = NeuralGoals().fit(synthetic_matches)
    model.save(tmp_path / "model.pt")
    loaded = NeuralGoals.load(tmp_path / "model.pt")
    assert loaded.ratings == model.ratings
    assert loaded.expected_goals("a", "b") == model.expected_goals("a", "b")


def test_runs_in_the_walk_forward_backtest(synthetic_matches) -> None:
    df = synthetic_matches.iloc[:600]  # 50 days of games
    test = pd.to_datetime(df["date"]) >= pd.Timestamp("2022-08-26")
    factory = {"nn": lambda train, d: NeuralGoals().fit(train, as_of=d)}
    f = forecasts(df, walk_forward(df, test, factory), ["nn"])
    assert len(f["result"]) == test.sum()
    assert np.allclose(f["nn"].sum(axis=1), 1.0)


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        NeuralGoals().predict_outcomes("a", "b")


def test_fit_leaves_the_global_random_state_alone(synthetic_matches) -> None:
    import torch

    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    NeuralGoals(dim=1, seed=7).fit(synthetic_matches)
    assert torch.equal(torch.rand(3), expected)


def test_diverged_fit_raises(synthetic_matches, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    def diverge(self, closure):
        for group in self.param_groups:
            for p in group["params"]:
                p.data.fill_(float("nan"))

    monkeypatch.setattr(torch.optim.LBFGS, "step", diverge)
    with pytest.raises(RuntimeError, match="diverged"):
        NeuralGoals(dim=1).fit(synthetic_matches)
