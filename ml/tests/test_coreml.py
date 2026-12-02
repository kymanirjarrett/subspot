import json
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
ct = pytest.importorskip("coremltools")

from subspot_ml.export_coreml import MAX_BATCH, to_coreml  # noqa: E402
from subspot_ml.models.neural import NeuralGoals  # noqa: E402

# Core ML holds the weights in float32 and the trained model is float64. Rates are around 0.5 to
# 3 goals, so 1e-5 relative is float32 rounding plus a few operations, far below anything that
# would move a match probability in the third decimal place.
RTOL = 1e-5

macos_only = pytest.mark.skipif(
    sys.platform != "darwin", reason="Core ML prediction runs only on macOS"
)


@pytest.fixture(scope="module")
def model() -> NeuralGoals:
    """A fitted model with a non-trivial style term, so every part of the graph is exercised."""
    rng = np.random.default_rng(4)
    teams = [f"t{i}" for i in range(6)]
    rows = []
    date = pd.Timestamp("2024-08-10")
    for _ in range(20):
        for home in teams:
            for away in teams:
                if home != away:
                    rows.append((date, home, away, rng.poisson(1.5), rng.poisson(1.1)))
        date += pd.Timedelta(days=7)
    df = pd.DataFrame(rows, columns=["date", "home", "away", "home_goals", "away_goals"])
    return NeuralGoals(dim=2, l2=0.01, xi=0.0).fit(df)


def test_conversion_stores_team_order(model) -> None:
    mlmodel = to_coreml(model)
    assert json.loads(mlmodel.user_defined_metadata["teams"]) == list(model.ratings.teams)
    assert mlmodel.user_defined_metadata["maxBatch"] == str(MAX_BATCH)


@macos_only
def test_core_ml_matches_pytorch(model) -> None:
    mlmodel = to_coreml(model)
    n = len(model.ratings.teams)
    home, away = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = home != away
    home, away = home[keep].astype(np.int32), away[keep].astype(np.int32)

    rates = mlmodel.predict({"home": home, "away": away})["rates"]
    teams = model.ratings.teams
    expected = np.array(
        [model.expected_goals(teams[h], teams[a]) for h, a in zip(home, away, strict=True)]
    )
    np.testing.assert_allclose(rates, expected, rtol=RTOL)


@macos_only
def test_single_match_batch(model) -> None:
    rates = to_coreml(model).predict(
        {"home": np.array([0], np.int32), "away": np.array([1], np.int32)}
    )["rates"]
    teams = model.ratings.teams
    np.testing.assert_allclose(rates[0], model.expected_goals(teams[0], teams[1]), rtol=RTOL)
