#include "subspot/season_sim.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>

#include "game_state.hpp"
#include "subspot/random.hpp"
#include "threads.hpp"

namespace subspot {
namespace {

struct Tally {
  std::vector<std::uint64_t> positions;
  std::vector<std::uint64_t> points;
};

// Checks the input and returns the highest total any team can reach: current points plus a win
// in every remaining match.
int validate(const std::vector<TeamStanding>& table, const std::vector<Fixture>& fixtures,
             const SeasonConfig& config) {
  const std::size_t n = table.size();
  if (n == 0) {
    throw std::invalid_argument("table must contain at least one team");
  }
  if (config.num_simulations == 0) {
    throw std::invalid_argument("num_simulations must be positive");
  }
  if (config.top_spots > n || config.relegation_spots > n) {
    throw std::invalid_argument("top_spots and relegation_spots must not exceed the team count");
  }
  for (const auto& row : table) {
    // Negative points would index below the start of the points histogram.
    if (row.points < 0) {
      throw std::invalid_argument("points must not be negative");
    }
    if (row.goals_for < 0 || row.goals_against < 0 || row.goals_for > kMaxTableGoals ||
        row.goals_against > kMaxTableGoals) {
      throw std::invalid_argument("goals must be between 0 and kMaxTableGoals");
    }
  }
  // Each team's ceiling in 64 bits, so a huge points value cannot overflow before the check.
  std::vector<std::int64_t> ceiling(n);
  for (std::size_t t = 0; t < n; ++t) {
    ceiling[t] = table[t].points;
  }
  for (const auto& f : fixtures) {
    if (f.home >= n || f.away >= n || f.home == f.away) {
      throw std::invalid_argument("fixture teams must be two different indices into the table");
    }
    const auto valid = [](double xg) { return xg > 0.0 && xg <= kMaxExpectedGoals; };
    if (!valid(f.rates.home_xg) || !valid(f.rates.away_xg)) {
      throw std::invalid_argument("expected goals must be in (0, kMaxExpectedGoals]");
    }
    ceiling[f.home] += 3;
    ceiling[f.away] += 3;
  }
  const std::int64_t max_points = *std::max_element(ceiling.begin(), ceiling.end());
  if (max_points > kMaxSeasonPoints) {
    throw std::invalid_argument("points plus 3 per remaining match must not exceed the cap");
  }
  return static_cast<int>(max_points);
}

void run_batch(const std::vector<TeamStanding>& table, const std::vector<Fixture>& fixtures,
               const MatchSampler& sample, std::size_t sims, std::uint64_t seed, int max_points,
               Tally& tally) {
  const std::size_t n = table.size();
  const auto width = static_cast<std::size_t>(max_points) + 1;

  std::mt19937_64 rng(seed);
  std::vector<int> points(n);
  std::vector<int> goal_diff(n);
  std::vector<int> goals_for(n);
  std::vector<std::uint64_t> tiebreak(n);
  std::vector<std::size_t> order(n);

  for (std::size_t s = 0; s < sims; ++s) {
    for (std::size_t t = 0; t < n; ++t) {
      points[t] = table[t].points;
      goal_diff[t] = table[t].goals_for - table[t].goals_against;
      goals_for[t] = table[t].goals_for;
    }
    for (const auto& f : fixtures) {
      const auto [home, away] = sample(f.rates, MatchState{}, rng);
      goals_for[f.home] += home;
      goals_for[f.away] += away;
      goal_diff[f.home] += home - away;
      goal_diff[f.away] += away - home;
      if (home > away) {
        points[f.home] += 3;
      } else if (home == away) {
        points[f.home] += 1;
        points[f.away] += 1;
      } else {
        points[f.away] += 3;
      }
    }
    for (auto& key : tiebreak) {
      key = rng();
    }
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      if (points[a] != points[b]) return points[a] > points[b];
      if (goal_diff[a] != goal_diff[b]) return goal_diff[a] > goal_diff[b];
      if (goals_for[a] != goals_for[b]) return goals_for[a] > goals_for[b];
      return tiebreak[a] > tiebreak[b];
    });
    for (std::size_t pos = 0; pos < n; ++pos) {
      const std::size_t team = order[pos];
      ++tally.positions[team * n + pos];
      ++tally.points[team * width + static_cast<std::size_t>(points[team])];
    }
  }
}

}  // namespace

SeasonResult simulate_season(const std::vector<TeamStanding>& table,
                             const std::vector<Fixture>& fixtures, const SeasonConfig& config) {
  return simulate_season(table, fixtures, config, GameStateParams{});
}

SeasonResult simulate_season(const std::vector<TeamStanding>& table,
                             const std::vector<Fixture>& fixtures, const SeasonConfig& config,
                             const GameStateParams& params) {
  const int max_points = validate(table, fixtures, config);
  validate(params);
  const std::size_t n = table.size();

  const auto width = static_cast<std::size_t>(max_points) + 1;
  const std::size_t threads = thread_count(config.num_threads, config.num_simulations);
  // Allocated here, not in the workers, so a bad_alloc propagates instead of calling terminate.
  std::vector<Tally> tallies(threads);
  for (auto& tally : tallies) {
    tally.positions.assign(n * n, 0);
    tally.points.assign(n * width, 0);
  }
  const std::size_t base = config.num_simulations / threads;
  const std::size_t remainder = config.num_simulations % threads;
  const MatchSampler sample(params);
  run_on_threads(threads, [&](std::size_t t) {
    const std::size_t sims = base + (t < remainder ? 1 : 0);
    run_batch(table, fixtures, sample, sims, split_mix(config.seed + t), max_points, tallies[t]);
  });

  const auto total = static_cast<double>(config.num_simulations);
  SeasonResult result;
  result.num_teams = n;
  result.max_points = max_points;
  result.position_probs.assign(n * n, 0.0);
  result.points_probs.assign(n * width, 0.0);
  for (const auto& tally : tallies) {
    for (std::size_t i = 0; i < tally.positions.size(); ++i) {
      result.position_probs[i] += static_cast<double>(tally.positions[i]) / total;
    }
    for (std::size_t i = 0; i < tally.points.size(); ++i) {
      result.points_probs[i] += static_cast<double>(tally.points[i]) / total;
    }
  }

  result.mean_points.assign(n, 0.0);
  result.title.assign(n, 0.0);
  result.top.assign(n, 0.0);
  result.relegation.assign(n, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t p = 0; p < width; ++p) {
      result.mean_points[t] += static_cast<double>(p) * result.points_probs[t * width + p];
    }
    for (std::size_t pos = 0; pos < n; ++pos) {
      const double prob = result.position_probs[t * n + pos];
      if (pos == 0) result.title[t] += prob;
      if (pos < config.top_spots) result.top[t] += prob;
      if (pos >= n - config.relegation_spots) result.relegation[t] += prob;
    }
  }
  return result;
}

}  // namespace subspot
