"""Game-state scoring rates: fit the engine's parameters to goal times, and score exact forecasts.

The C++ engine (engine/include/subspot/match_sim.hpp) lets each side score at

    rate(t) = pre-match expected goals × share(bin of t) / 15 × multiplier(side, own goal diff)

where ``share`` splits the match into six 15-minute bins and sums to 1, and the multiplier
depends on that side's goal difference, capped to -2..+2. With every value at 1 this is the
constant-rate model.

Fit. Goals are a Poisson process with that rate, so one match's log-likelihood is

    sum over goals of log rate(goal time)  -  integral over 0..90 of (home rate + away rate)

Pre-match expected goals come from another model and stay fixed; only the 15 log-parameters
below are fitted (5 bin weights relative to the first bin, 5 home and 5 away multipliers). A
normal prior with sd 1 on each log-parameter keeps rare states (two goals up or down) near 1
until the data says otherwise. Standard errors come from the inverse Hessian at the optimum.

A goal listed at minute m happened during that minute, so it is placed at m - 0.5. Stoppage
time is folded into the minute it extends (45+2 is placed at 44.5, 90+4 at 89.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

BINS, BIN_MINUTES, MATCH_MINUTES = 6, 15, 90
STATES = 5  # own goal difference: -2 or worse, -1, 0, +1, +2 or better
PRIOR_SD = 1.0
LOG_BOUND = float(np.log(10.0))  # the engine accepts values in (0, 10]


@dataclass(frozen=True)
class GameState:
    """The engine's GameStateParams. The defaults are the constant-rate model."""

    time_profile: np.ndarray = field(default_factory=lambda: np.ones(BINS))  # mean 1 = flat
    home_multipliers: np.ndarray = field(default_factory=lambda: np.ones(STATES))
    away_multipliers: np.ndarray = field(default_factory=lambda: np.ones(STATES))

    def to_engine(self, engine) -> object:
        return engine.GameStateParams(
            list(self.time_profile), list(self.home_multipliers), list(self.away_multipliers)
        )


@dataclass(frozen=True)
class GameStateFit:
    params: GameState
    theta: np.ndarray  # the fitted log-parameters
    covariance: np.ndarray  # of theta
    matches: int
    goals: int

    def intervals(self, z: float = 1.96) -> dict[str, np.ndarray]:
        """(lower, estimate, upper) rows for the time profile and both multiplier sets."""
        se = np.sqrt(np.diag(self.covariance))
        bounds = {}
        for name, part in (("home_multipliers", slice(5, 10)), ("away_multipliers", slice(10, 15))):
            t, s = self.theta[part], se[part]
            bounds[name] = np.exp(np.stack([t - z * s, t, t + z * s]))
        # Delta method: d profile_b / d theta_k = 6 share_b (1[b = k] - share_k).
        share = self.params.time_profile / BINS
        jacobian = BINS * share[:, None] * (np.eye(BINS) - share[None, :])[:, 1:]
        profile_se = np.sqrt(np.diag(jacobian @ self.covariance[:5, :5] @ jacobian.T))
        profile = self.params.time_profile
        spread = z * profile_se
        bounds["time_profile"] = np.stack([profile - spread, profile, profile + spread])
        return bounds


def unpack(theta: np.ndarray) -> GameState:
    weights = np.exp(np.concatenate([[0.0], theta[:5]]))
    return GameState(BINS * weights / weights.sum(), np.exp(theta[5:10]), np.exp(theta[10:15]))


def _state(goal_diff: np.ndarray) -> np.ndarray:
    return np.clip(goal_diff, -2, 2) + 2


def timeline_events(matches: pd.DataFrame, goals: pd.DataFrame) -> dict[str, np.ndarray]:
    """Flatten matches and their goals into arrays for the likelihood.

    ``matches`` has date, home, away, home_xg, away_xg; ``goals`` is openfootball's goal rows.
    Goals of matches not in ``matches`` are ignored. Returns each goal's bin, side (0 home,
    1 away) and the scorer's state before it, and each stretch between goals with its pre-match
    rates, both sides' states and how much of every bin it covers.
    """
    keys = ["date", "home", "away"]
    matches = matches.reset_index(drop=True)
    goals = goals.merge(matches[keys].reset_index(names="match"), on=keys)
    goals = goals.assign(time=(goals["minute"] - 0.5).clip(0, MATCH_MINUTES - 1e-9))
    goals = goals.sort_values(["match", "minute", "stoppage"], kind="stable")
    by_match = {m: g for m, g in goals.groupby("match")}

    goal_rows, stretches = [], []
    for m in range(len(matches)):
        home_goals = away_goals = 0
        start = 0.0
        for goal in by_match.get(m, goals.iloc[:0]).itertuples():
            stretches.append((m, start, goal.time, home_goals - away_goals))
            home = goal.side == "home"
            own_diff = home_goals - away_goals if home else away_goals - home_goals
            goal_rows.append((goal.time, 0 if home else 1, own_diff))
            home_goals, away_goals, start = home_goals + home, away_goals + (not home), goal.time
        stretches.append((m, start, float(MATCH_MINUTES), home_goals - away_goals))

    time, side, own_diff = np.array(goal_rows, dtype=float).reshape(-1, 3).T
    match, start, end, diff = np.array(stretches, dtype=float).T
    match, diff = match.astype(int), diff.astype(int)
    edges = np.arange(BINS) * BIN_MINUTES
    covered = np.minimum(end[:, None], edges + BIN_MINUTES) - np.maximum(start[:, None], edges)
    return {
        "goal_bin": (time // BIN_MINUTES).astype(int),
        "goal_side": side.astype(int),
        "goal_state": _state(own_diff.astype(int)),
        "rates": matches[["home_xg", "away_xg"]].to_numpy(float)[match],
        "states": np.stack([_state(diff), _state(-diff)], axis=1),
        "bin_fraction": np.clip(covered, 0, None) / BIN_MINUTES,
    }


def negative_log_likelihood(theta: np.ndarray, events: dict[str, np.ndarray]) -> float:
    """Minus the log-likelihood plus the prior, leaving out terms that do not depend on theta."""
    params = unpack(theta)
    share = params.time_profile / BINS
    multipliers = np.stack([params.home_multipliers, params.away_multipliers])
    goals = np.log(share[events["goal_bin"]]) + np.log(
        multipliers[events["goal_side"], events["goal_state"]]
    )
    states = events["states"]
    rate = (
        events["rates"][:, 0] * multipliers[0, states[:, 0]]
        + events["rates"][:, 1] * multipliers[1, states[:, 1]]
    )
    expected = rate @ (events["bin_fraction"] @ share)
    return -goals.sum() + expected + 0.5 * float(theta @ theta) / PRIOR_SD**2


def _hessian(f, x: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of a scalar function."""
    n = len(x)
    hessian = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            total = 0.0
            for si, sj, sign in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                shifted = x.copy()
                shifted[i] += si * step
                shifted[j] += sj * step
                total += sign * f(shifted)
            hessian[i, j] = hessian[j, i] = total / (4 * step * step)
    return hessian


def fit_game_state(matches: pd.DataFrame, goals: pd.DataFrame) -> GameStateFit:
    """Maximum a posteriori game-state parameters for ``matches`` (see the module docstring)."""
    events = timeline_events(matches, goals)

    def objective(theta: np.ndarray) -> float:
        return negative_log_likelihood(theta, events)

    bounds = [(-LOG_BOUND, LOG_BOUND)] * 15
    result = minimize(objective, np.zeros(15), method="L-BFGS-B", bounds=bounds)
    if not result.success:
        raise RuntimeError(f"game-state fit did not converge: {result.message}")
    covariance = np.linalg.inv(_hessian(objective, result.x))
    return GameStateFit(
        unpack(result.x), result.x, covariance, len(matches), len(events["goal_side"])
    )


def scoreline_grid(
    mu_h: float, mu_a: float, params: GameState | None = None, max_goals: int = 10
) -> np.ndarray:
    """grid[h, a] = exact P(final score h-a) under game-state rates.

    The score is a Markov chain whose rates are constant inside each bin, so each bin moves the
    score distribution by a matrix exponential. A side stops scoring at ``max_goals``, so that
    row or column holds the probability of ``max_goals`` or more.
    """
    params = params or GameState()
    size = max_goals + 1
    home_goals, away_goals = np.divmod(np.arange(size * size), size)
    diff = home_goals - away_goals
    home = mu_h * params.home_multipliers[_state(diff)] * (home_goals < max_goals)
    away = mu_a * params.away_multipliers[_state(-diff)] * (away_goals < max_goals)

    generator = np.diag(-(home + away))
    index = np.arange(size * size)
    generator[index[home > 0], index[home > 0] + size] = home[home > 0]
    generator[index[away > 0], index[away > 0] + 1] = away[away > 0]

    dist = np.zeros(size * size)
    dist[0] = 1.0
    for share in params.time_profile / BINS:
        dist = dist @ expm(generator * share)
    return dist.reshape(size, size)
