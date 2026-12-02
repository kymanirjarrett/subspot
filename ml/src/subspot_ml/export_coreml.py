"""Phase 4: convert the trained PyTorch goal-rate model to Core ML for the iOS app.

    python -m subspot_ml.export_coreml

Reads ``ml/artifacts/goal_rates.pt`` (from ``python -m subspot_ml.train``) and writes
``ml/artifacts/GoalRates.mlpackage``. Follows the coremltools PyTorch workflow: capture the graph
with ``torch.jit.trace`` (the stable path; ``torch.export`` is still beta), then ``ct.convert``.

The Core ML model takes int32 team indices ``home`` and ``away`` (batches of 1 to 400 matches)
and returns ``rates``, each side's expected goals, shape (n, 2). The team order is stored in the
model metadata under ``teams`` as JSON, so the app can map names to indices, and the batch limit
under ``maxBatch``, so the app splits larger requests without its own copy of the number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import nn

from subspot_ml.backtest import REPO_ROOT
from subspot_ml.models.neural import GoalRateNet, NeuralGoals

MAX_BATCH = 400  # a full Premier League season is 380 matches


class ExpectedGoals(nn.Module):
    """GoalRateNet with int32 inputs and rates (not log rates) out: what the app needs."""

    def __init__(self, net: GoalRateNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, home: torch.Tensor, away: torch.Tensor) -> torch.Tensor:
        return self.net(home.long(), away.long()).exp()


def to_coreml(model: NeuralGoals) -> ct.models.MLModel:
    net, teams = model._require_fit()
    # Core ML runs float32; a copy keeps the trained float64 model untouched.
    wrapper = ExpectedGoals(GoalRateNet(len(teams), model.dim)).eval()
    wrapper.net.load_state_dict(net.state_dict())
    wrapper.net.float()

    example = torch.zeros(1, dtype=torch.int32)
    traced = torch.jit.trace(wrapper, (example, example))
    batch = ct.RangeDim(1, MAX_BATCH, default=1)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType("home", shape=(batch,), dtype=np.int32),
            ct.TensorType("away", shape=(batch,), dtype=np.int32),
        ],
        outputs=[ct.TensorType("rates")],
        convert_to="mlprogram",
        # The default float16 would cost ~3 significant digits on rates the app compounds into
        # season odds; the model is tiny, so float32 is free.
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.short_description = "Expected goals for each side of a Premier League match"
    mlmodel.user_defined_metadata["teams"] = json.dumps(list(teams))
    mlmodel.user_defined_metadata["maxBatch"] = str(MAX_BATCH)
    return mlmodel


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    artifacts = REPO_ROOT / "ml" / "artifacts"
    parser.add_argument("--model", type=Path, default=artifacts / "goal_rates.pt")
    parser.add_argument("--out", type=Path, default=artifacts / "GoalRates.mlpackage")
    args = parser.parse_args(argv)

    to_coreml(NeuralGoals.load(args.model)).save(str(args.out))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
