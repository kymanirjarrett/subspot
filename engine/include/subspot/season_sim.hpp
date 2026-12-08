#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "subspot/match_sim.hpp"

namespace subspot {

// Largest final points total simulate_season accepts (current points plus 3 per remaining match),
// which bounds the points histogram and keeps every total far from int overflow.
inline constexpr int kMaxSeasonPoints = 10'000;

// Largest goals_for or goals_against accepted in a table row.
inline constexpr int kMaxTableGoals = 1'000'000;

// The limits as functions for Swift: Swift 6.1's C++ interop does not import constexpr variables.
constexpr int max_season_points() { return kMaxSeasonPoints; }
constexpr int max_table_goals() { return kMaxTableGoals; }

// One row of the current league table.
struct TeamStanding {
  int points;
  int goals_for;
  int goals_against;
};

// A match still to be played. Teams are indices into the table passed to simulate_season.
struct Fixture {
  std::size_t home;
  std::size_t away;
  MatchRates rates;
};

struct SeasonConfig {
  std::size_t num_simulations = 10'000;
  std::size_t num_threads = 1;
  std::uint64_t seed = 42;
  std::size_t top_spots = 4;
  std::size_t relegation_spots = 3;
};

struct SeasonResult {
  std::size_t num_teams;
  int max_points;
  // position_probs[team * num_teams + pos] = P(team finishes in pos), pos 0 = champions.
  std::vector<double> position_probs;
  // points_probs[team * (max_points + 1) + p] = P(team ends on p points).
  std::vector<double> points_probs;
  std::vector<double> mean_points;
  std::vector<double> title;
  std::vector<double> top;
  std::vector<double> relegation;
};

// Named vector types: Swift can only use a C++ template instantiation that has a name.
using Table = std::vector<TeamStanding>;
using Fixtures = std::vector<Fixture>;

// Plays every remaining fixture num_simulations times and ranks each final table by points,
// then goal difference, then goals scored. Deterministic for a given seed and thread count.
// shortcut: remaining ties are broken at random rather than by head-to-head record, which only
// matters for exact ties on all three; add head-to-head if those odds ever need to be exact.
SeasonResult simulate_season(const std::vector<TeamStanding>& table,
                             const std::vector<Fixture>& fixtures, const SeasonConfig& config);

// The same, with every remaining match played under game-state scoring rates from kickoff.
SeasonResult simulate_season(const std::vector<TeamStanding>& table,
                             const std::vector<Fixture>& fixtures, const SeasonConfig& config,
                             const GameStateParams& params);

}  // namespace subspot
