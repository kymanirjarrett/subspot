"""Dixon-Coles (1997): the Poisson baseline plus a low-score correction and time decay.

Two fixes to independent Poisson goals:

1. Low scores. Real matches end 0-0 and 1-1 more often, and 1-0 and 0-1 less often, than two
   independent Poissons predict. tau(h, a) rescales those four scorelines, controlled by rho:

       tau(0, 0) = 1 - mu_h * mu_a * rho     tau(0, 1) = 1 + mu_h * rho
       tau(1, 0) = 1 + mu_a * rho            tau(1, 1) = 1 - rho

   Every other scoreline keeps tau = 1. rho is fitted by maximum likelihood with the ratings.

2. Time decay. A match played t days before the fit date gets weight exp(-xi * t), so recent
   form counts more. xi is not fitted by likelihood here: a larger xi always lets the model fit
   recent matches better, so it is chosen by out-of-sample log loss in the backtest instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

RHO_BOUNDS = (-0.3, 0.3)


@dataclass(frozen=True)
class DixonColesRatings:
    teams: tuple[str, ...]
    attack: np.ndarray
    defence: np.ndarray
    home_advantage: float
    rho: float


def low_score_correction(
    home_goals: np.ndarray, away_goals: np.ndarray, mu_h: np.ndarray, mu_a: np.ndarray, rho: float
) -> np.ndarray:
    """tau for each (home_goals, away_goals) pair; 1 outside the four low scorelines."""
    tau = np.ones(np.broadcast(home_goals, away_goals, mu_h, mu_a).shape)
    tau = np.where((home_goals == 0) & (away_goals == 0), 1 - mu_h * mu_a * rho, tau)
    tau = np.where((home_goals == 0) & (away_goals == 1), 1 + mu_h * rho, tau)
    tau = np.where((home_goals == 1) & (away_goals == 0), 1 + mu_a * rho, tau)
    return np.where((home_goals == 1) & (away_goals == 1), 1 - rho, tau)


class DixonColes:
    def __init__(self, xi: float = 0.002, l2: float = 1e-3) -> None:
        # xi is per day: 0.002 halves a match's weight in about a year.
        self.xi = xi
        self.l2 = l2
        self.ratings: DixonColesRatings | None = None

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> DixonColes:
        """Fit on ``matches``, weighting each by its age in days before ``as_of``.

        ``as_of`` defaults to the day after the last match. Weights are scaled to average 1 so the
        ridge penalty means the same thing whatever the decay rate.
        """
        teams = tuple(sorted(set(matches["home"]) | set(matches["away"])))
        index = {t: i for i, t in enumerate(teams)}
        h = matches["home"].map(index).to_numpy()
        a = matches["away"].map(index).to_numpy()
        hg = matches["home_goals"].to_numpy(dtype=float)
        ag = matches["away_goals"].to_numpy(dtype=float)
        n = len(teams)

        dates = pd.to_datetime(matches["date"])
        as_of = dates.max() + pd.Timedelta(days=1) if as_of is None else as_of
        age_days = (as_of - dates).dt.days.to_numpy(dtype=float)
        weights = np.exp(-self.xi * age_days)
        weights /= weights.mean()

        def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
            attack = theta[:n] - theta[:n].mean()  # identifiability: ratings centred on 0
            defence = theta[n : 2 * n] - theta[n : 2 * n].mean()
            return attack, defence, theta[-2], theta[-1]

        def neg_log_likelihood(theta: np.ndarray) -> float:
            attack, defence, home_adv, rho = unpack(theta)
            log_mu_h = home_adv + attack[h] - defence[a]
            log_mu_a = attack[a] - defence[h]
            mu_h, mu_a = np.exp(log_mu_h), np.exp(log_mu_a)
            tau = low_score_correction(hg, ag, mu_h, mu_a, rho)
            # log(k!) terms are constant in theta, so they are left out.
            ll = np.log(np.maximum(tau, 1e-12)) + hg * log_mu_h - mu_h + ag * log_mu_a - mu_a
            return -float(weights @ ll) + self.l2 * float(theta[:-2] @ theta[:-2])

        theta0 = np.zeros(2 * n + 2)
        theta0[-2] = 0.25
        bounds = [(None, None)] * (2 * n + 1) + [RHO_BOUNDS]
        result = minimize(neg_log_likelihood, theta0, method="L-BFGS-B", bounds=bounds)
        if not result.success:
            raise RuntimeError(f"Dixon-Coles fit did not converge: {result.message}")

        attack, defence, home_adv, rho = unpack(result.x)
        self.ratings = DixonColesRatings(teams, attack, defence, float(home_adv), float(rho))
        return self

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        r = self._require_fit()
        i, j = r.teams.index(home), r.teams.index(away)
        mu_h = np.exp(r.home_advantage + r.attack[i] - r.defence[j])
        mu_a = np.exp(r.attack[j] - r.defence[i])
        return float(mu_h), float(mu_a)

    def scoreline_grid(self, home: str, away: str, max_goals: int = 10) -> np.ndarray:
        """grid[h, a] = P(home scores h, away scores a), with the low-score correction."""
        mu_h, mu_a = self.expected_goals(home, away)
        goals = np.arange(max_goals + 1)
        grid = np.outer(poisson.pmf(goals, mu_h), poisson.pmf(goals, mu_a))
        rho = self._require_fit().rho
        tau = low_score_correction(goals[:, None], goals[None, :], mu_h, mu_a, rho)
        grid *= tau
        return grid / grid.sum()

    def predict_outcomes(self, home: str, away: str, max_goals: int = 10) -> np.ndarray:
        """[P(home win), P(draw), P(away win)]."""
        grid = self.scoreline_grid(home, away, max_goals)
        return np.array([np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()])

    def _require_fit(self) -> DixonColesRatings:
        if self.ratings is None:
            raise RuntimeError("Call fit() before predicting.")
        return self.ratings
