"""Phase 3: walk-forward evaluation of the PyTorch model against Dixon-Coles, then train it.

    pip install -e "ml[torch]"
    python -m subspot_ml.train

Uses the same seasons, matchweek refits and scored matches as ``subspot_ml.backtest``:
2020-21 picks the hyperparameters, 2021-22 onward is reported. Afterwards the model is trained
on the latest two years of matches and saved to ``ml/artifacts/goal_rates.pt`` (gitignored).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd
import torch

from subspot_ml.backtest import (
    REPO_ROOT,
    TEST_SEASONS,
    TRAIN_WINDOW,
    TUNING_SEASON,
    ModelFactory,
    dixon_coles_factory,
    forecasts,
    load_seasons,
    results_table,
    tune_xi,
    walk_forward,
    write_results_block,
)
from subspot_ml.evaluation.metrics import log_loss
from subspot_ml.models.neural import NeuralGoals

DIMS = (1, 3)
L2S = (0.1, 1.0, 10.0, 30.0)


def neural_factory(dim: int, l2: float, xi: float) -> ModelFactory:
    return lambda train, fit_date: NeuralGoals(dim=dim, l2=l2, xi=xi).fit(train, as_of=fit_date)


def tune_neural(matches: pd.DataFrame, xi: float) -> tuple[tuple[int, float], dict]:
    """Pick (dim, l2) by walk-forward log loss on the tuning season only.

    shortcut: reuses Dixon-Coles' decay rate instead of tuning xi jointly; tune it too if the
    model ever looks sensitive to recency.
    """
    test = matches["season"] == TUNING_SEASON
    losses = {}
    for dim, l2 in itertools.product(DIMS, L2S):
        factory = {"nn": neural_factory(dim, l2, xi)}
        f = forecasts(matches, walk_forward(matches, test, factory), ["nn"])
        losses[(dim, l2)] = log_loss(f["nn"], f["result"])
    return min(losses, key=losses.get), losses


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "ml" / "data" / "raw")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "docs" / "results.md")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "ml" / "artifacts" / "goal_rates.pt"
    )
    args = parser.parse_args(argv)

    # Each fit is tiny; torch's thread pool spends far longer coordinating than computing.
    torch.set_num_threads(1)
    matches = load_seasons(args.data_dir)
    xi, _ = tune_xi(matches)
    (dim, l2), tuning = tune_neural(matches, xi)
    print("neural tuning on 2020-21 (log loss):", {k: round(v, 4) for k, v in tuning.items()})

    dates = pd.to_datetime(matches["date"])
    final = NeuralGoals(dim=dim, l2=l2, xi=xi).fit(matches[dates >= dates.max() - TRAIN_WINDOW])
    final.save(args.out)
    net = final.net
    interaction = float((net.style_attack.weight @ net.style_defence.weight.T).abs().max())

    test = matches["season"].isin(TEST_SEASONS)
    factories = {"neural": neural_factory(dim, l2, xi), "dixon_coles": dixon_coles_factory(xi)}
    f = forecasts(matches, walk_forward(matches, test, factories), list(factories))
    names = {"neural": "PyTorch", "dixon_coles": "Dixon-Coles", "market": "Closing odds"}
    body = "\n\n".join(
        [
            results_table(f, names),
            f"PyTorch model: style dimension {dim}, L2 {l2}, time decay xi = {xi} per day, all "
            "chosen on 2020-21. Same scored matches as the table above. In the saved model the "
            f"largest style interaction is {interaction:.1e} on the log-rate scale, against rating "
            f"spreads of about {float(net.attack.weight.std()):.2f}, so at the chosen L2 the "
            "embeddings carry almost nothing and the model behaves like a heavily shrunk "
            "attack/defence Poisson model with time decay.",
        ]
    )
    print(body)
    write_results_block(args.results, body, block="neural")
    print(f"Updated {args.results}; saved model to {args.out}")


if __name__ == "__main__":
    main()
