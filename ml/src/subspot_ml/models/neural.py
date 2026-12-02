"""Phase 3: expected goals from learned team embeddings, in PyTorch.

Each team gets a scalar attack and defence rating (as in the Poisson baseline) plus two small
"style" vectors. The dot product of one side's attacking style with the other side's defensive
style lets a matchup score more or less than the two ratings alone suggest:

    log(home_rate) = bias + home_adv + attack[h] - defence[a] + style_attack[h] . style_defence[a]
    log(away_rate) = bias            + attack[a] - defence[h] + style_attack[a] . style_defence[h]

Goals are independent Poissons with those rates, so the match probabilities come from the Poisson
pmf. Training minimizes the time-decayed Poisson negative log likelihood with an L2 penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from subspot_ml.models.poisson import outcomes, poisson_grid


class GoalRateNet(nn.Module):
    """Maps (home index, away index) to log expected goals for each side, shape (n, 2)."""

    def __init__(self, n_teams: int, dim: int) -> None:
        super().__init__()
        self.attack = nn.Embedding(n_teams, 1)
        self.defence = nn.Embedding(n_teams, 1)
        self.style_attack = nn.Embedding(n_teams, dim)
        self.style_defence = nn.Embedding(n_teams, dim)
        self.bias = nn.Parameter(torch.zeros(()))
        self.home_advantage = nn.Parameter(torch.tensor(0.25))
        for table in (self.attack, self.defence):
            nn.init.zeros_(table.weight)
        for table in (self.style_attack, self.style_defence):
            nn.init.normal_(table.weight, std=0.05)

    def forward(self, home: torch.Tensor, away: torch.Tensor) -> torch.Tensor:
        att, dfn = self.attack.weight[:, 0], self.defence.weight[:, 0]
        sa, sd = self.style_attack(home), self.style_defence(away)
        sa_away, sd_home = self.style_attack(away), self.style_defence(home)
        log_home = self.bias + self.home_advantage + att[home] - dfn[away] + (sa * sd).sum(-1)
        log_away = self.bias + att[away] - dfn[home] + (sa_away * sd_home).sum(-1)
        return torch.stack([log_home, log_away], dim=-1)

    def penalty(self) -> torch.Tensor:
        tables = (self.attack, self.defence, self.style_attack, self.style_defence)
        return sum(t.weight.pow(2).sum() for t in tables)


@dataclass(frozen=True)
class NeuralRatings:
    teams: tuple[str, ...]


class NeuralGoals:
    def __init__(self, dim: int = 2, l2: float = 1e-2, xi: float = 0.003, seed: int = 0) -> None:
        self.dim = dim
        self.l2 = l2
        self.xi = xi
        self.seed = seed
        self.ratings: NeuralRatings | None = None
        self.net: GoalRateNet | None = None

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> NeuralGoals:
        """Fit on ``matches``, weighting each by exp(-xi * age in days before ``as_of``)."""
        teams = tuple(sorted(set(matches["home"]) | set(matches["away"])))
        index = {t: i for i, t in enumerate(teams)}
        home = torch.tensor(matches["home"].map(index).to_numpy())
        away = torch.tensor(matches["away"].map(index).to_numpy())
        goals = torch.tensor(matches[["home_goals", "away_goals"]].to_numpy(dtype=float))

        dates = pd.to_datetime(matches["date"])
        as_of = dates.max() + pd.Timedelta(days=1) if as_of is None else as_of
        age = (as_of - dates).dt.days.to_numpy(dtype=float)
        weights = torch.tensor(np.exp(-self.xi * age))
        weights = (weights / weights.mean()).unsqueeze(-1)

        # fork_rng restores torch's global generator afterwards, so seeding here does not change
        # the random state of whoever called fit.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            net = GoalRateNet(len(teams), self.dim).double()
        # Full-batch L-BFGS: a few hundred matches and ~100 parameters, so no minibatching.
        optimizer = torch.optim.LBFGS(
            net.parameters(), max_iter=500, tolerance_grad=1e-9, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            log_rates = net(home, away)
            # Poisson NLL without the constant log(k!) term.
            nll = (weights * (log_rates.exp() - goals * log_rates)).sum()
            loss = nll + self.l2 * net.penalty()
            loss.backward()
            return loss

        optimizer.step(closure)
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise RuntimeError("PyTorch fit diverged: a parameter is not finite")
        self.net, self.ratings = net.eval(), NeuralRatings(teams)
        return self

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        net, teams = self.fitted()
        i, j = torch.tensor([teams.index(home)]), torch.tensor([teams.index(away)])
        with torch.no_grad():
            rates = net(i, j).exp()[0]
        return float(rates[0]), float(rates[1])

    def predict_outcomes(self, home: str, away: str, max_goals: int = 10) -> np.ndarray:
        """[P(home win), P(draw), P(away win)] from independent Poisson goals."""
        mu_h, mu_a = self.expected_goals(home, away)
        return outcomes(poisson_grid(mu_h, mu_a, max_goals))

    def save(self, path: Path) -> None:
        net, teams = self.fitted()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "teams": teams, "dim": self.dim}, path)

    @classmethod
    def load(cls, path: Path) -> NeuralGoals:
        checkpoint = torch.load(path, weights_only=True)
        model = cls(dim=checkpoint["dim"])
        teams = tuple(checkpoint["teams"])
        net = GoalRateNet(len(teams), model.dim).double()
        net.load_state_dict(checkpoint["state_dict"])
        model.net, model.ratings = net.eval(), NeuralRatings(teams)
        return model

    def fitted(self) -> tuple[GoalRateNet, tuple[str, ...]]:
        """The trained network and its team order; raises if ``fit`` has not run."""
        if self.net is None or self.ratings is None:
            raise RuntimeError("Call fit() before predicting.")
        return self.net, self.ratings.teams
