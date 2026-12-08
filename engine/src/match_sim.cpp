#include "subspot/match_sim.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "game_state.hpp"
#include "subspot/random.hpp"
#include "threads.hpp"

namespace subspot {
namespace {

struct Tally {
  std::size_t home_wins = 0;
  std::size_t draws = 0;
  std::size_t away_wins = 0;
  std::uint64_t home_goals = 0;
  std::uint64_t away_goals = 0;
  std::vector<std::size_t> grid;
};

void run_batch(const MatchRates& rates, const MatchSampler& sample, const MatchState& start,
               std::size_t n, std::uint64_t seed, int max_goals, Tally& tally) {
  std::mt19937_64 rng(seed);
  const auto width = static_cast<std::size_t>(max_goals) + 1;
  // Count in locals and write once: the tallies sit next to each other in one vector, so
  // incrementing them in the loop would make threads fight over shared cache lines.
  Tally local;
  local.grid = std::move(tally.grid);

  for (std::size_t i = 0; i < n; ++i) {
    const auto [home, away] = sample(rates, start, rng);
    if (home > away) {
      ++local.home_wins;
    } else if (home == away) {
      ++local.draws;
    } else {
      ++local.away_wins;
    }
    local.home_goals += static_cast<std::uint64_t>(home);
    local.away_goals += static_cast<std::uint64_t>(away);
    const auto h = static_cast<std::size_t>(std::min(home, max_goals));
    const auto a = static_cast<std::size_t>(std::min(away, max_goals));
    ++local.grid[h * width + a];
  }
  tally = std::move(local);
}

double poisson_pmf(int k, double lambda) {
  return std::exp(k * std::log(lambda) - lambda - std::lgamma(k + 1.0));
}

void validate(const MatchRates& rates) {
  const auto valid = [](double xg) { return xg > 0.0 && xg <= kMaxExpectedGoals; };
  if (!valid(rates.home_xg) || !valid(rates.away_xg)) {
    throw std::invalid_argument("expected goals must be in (0, kMaxExpectedGoals]");
  }
}

}  // namespace

SimulationResult simulate_match(const MatchRates& rates, const SimulationConfig& config) {
  return simulate_match(rates, config, GameStateParams{}, MatchState{});
}

SimulationResult simulate_match(const MatchRates& rates, const SimulationConfig& config,
                                const GameStateParams& params, const MatchState& start) {
  validate(rates);
  validate(params);
  validate(start);
  if (config.num_simulations == 0) {
    throw std::invalid_argument("num_simulations must be positive");
  }
  if (config.max_goals < 1 || config.max_goals > kMaxGridGoals) {
    throw std::invalid_argument("max_goals must be between 1 and kMaxGridGoals");
  }

  const auto width = static_cast<std::size_t>(config.max_goals) + 1;
  const std::size_t threads = thread_count(config.num_threads, config.num_simulations);
  // Allocated here, not in the workers, so a bad_alloc propagates instead of calling terminate.
  std::vector<Tally> tallies(threads);
  for (auto& tally : tallies) {
    tally.grid.assign(width * width, 0);
  }
  const std::size_t base = config.num_simulations / threads;
  const std::size_t remainder = config.num_simulations % threads;
  const MatchSampler sample(params);
  run_on_threads(threads, [&](std::size_t t) {
    const std::size_t n = base + (t < remainder ? 1 : 0);
    run_batch(rates, sample, start, n, split_mix(config.seed + t), config.max_goals, tallies[t]);
  });

  Tally total;
  total.grid.assign(width * width, 0);
  for (const auto& t : tallies) {
    total.home_wins += t.home_wins;
    total.draws += t.draws;
    total.away_wins += t.away_wins;
    total.home_goals += t.home_goals;
    total.away_goals += t.away_goals;
    for (std::size_t i = 0; i < total.grid.size(); ++i) {
      total.grid[i] += t.grid[i];
    }
  }

  const auto n = static_cast<double>(config.num_simulations);
  SimulationResult result;
  result.outcomes = {static_cast<double>(total.home_wins) / n, static_cast<double>(total.draws) / n,
                     static_cast<double>(total.away_wins) / n};
  result.mean_home_goals = static_cast<double>(total.home_goals) / n;
  result.mean_away_goals = static_cast<double>(total.away_goals) / n;
  result.max_goals = config.max_goals;
  result.scoreline_grid.reserve(total.grid.size());
  for (const auto count : total.grid) {
    result.scoreline_grid.push_back(static_cast<double>(count) / n);
  }
  return result;
}

OutcomeProbabilities exact_poisson_outcomes(const MatchRates& rates, int max_goals) {
  validate(rates);
  if (max_goals < 0) {
    throw std::invalid_argument("max_goals must not be negative");
  }
  OutcomeProbabilities p{0.0, 0.0, 0.0};
  for (int h = 0; h <= max_goals; ++h) {
    const double ph = poisson_pmf(h, rates.home_xg);
    for (int a = 0; a <= max_goals; ++a) {
      const double joint = ph * poisson_pmf(a, rates.away_xg);
      if (h > a) {
        p.home_win += joint;
      } else if (h == a) {
        p.draw += joint;
      } else {
        p.away_win += joint;
      }
    }
  }
  return p;
}

}  // namespace subspot
