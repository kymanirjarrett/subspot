#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "subspot/match_sim.hpp"
#include "subspot/random.hpp"
#include "subspot/season_sim.hpp"

using subspot::exact_poisson_outcomes;
using subspot::GameStateParams;
using subspot::MatchRates;
using subspot::MatchState;
using subspot::simulate_match;
using subspot::SimulationConfig;

namespace {

constexpr MatchRates kRates{1.6, 1.1};

SimulationConfig run(std::size_t sims = 200'000, std::size_t threads = 4) {
  SimulationConfig config;
  config.num_simulations = sims;
  config.num_threads = threads;
  config.seed = 11;
  return config;
}

// A late-scoring profile: the last bin weighs three times the first. Multipliers stay at 1.
GameStateParams late_goals() {
  GameStateParams params;
  params.time_profile = {1.0, 1.2, 1.4, 1.8, 2.4, 3.0};
  return params;
}

}  // namespace

// The defaults must keep the engine's original draws: one Poisson per side, home first, from the
// seed's first thread stream. Replaying that by hand catches any change to the fast path.
TEST(GameState, DefaultsReplayTheOriginalOneDrawPerSide) {
  const auto config = run(5'000, 1);
  std::mt19937_64 rng(subspot::split_mix(config.seed));
  const auto width = static_cast<std::size_t>(config.max_goals) + 1;
  std::vector<double> expected(width * width, 0.0);
  for (std::size_t i = 0; i < config.num_simulations; ++i) {
    const int home = std::min(subspot::poisson_knuth(kRates.home_xg, rng), config.max_goals);
    const int away = std::min(subspot::poisson_knuth(kRates.away_xg, rng), config.max_goals);
    expected[static_cast<std::size_t>(home) * width + static_cast<std::size_t>(away)] += 1.0;
  }
  for (auto& p : expected) p /= static_cast<double>(config.num_simulations);

  EXPECT_EQ(simulate_match(kRates, config).scoreline_grid, expected);
  EXPECT_EQ(simulate_match(kRates, config, GameStateParams{}, MatchState{}).scoreline_grid,
            expected);
}

// Any profile with multipliers of 1 still gives each side xg goals in total, so the event-driven
// path must converge to the same closed form as the one-draw path.
TEST(GameState, EventPathWithUnitMultipliersConvergesToPoisson) {
  const auto sim = simulate_match(kRates, run(), late_goals(), MatchState{});
  const auto exact = exact_poisson_outcomes(kRates);
  EXPECT_NEAR(sim.outcomes.home_win, exact.home_win, 0.005);
  EXPECT_NEAR(sim.outcomes.draw, exact.draw, 0.005);
  EXPECT_NEAR(sim.mean_home_goals, kRates.home_xg, 0.01);
  EXPECT_NEAR(sim.mean_away_goals, kRates.away_xg, 0.01);
}

TEST(GameState, StartingAtFullTimeReturnsTheStartingScore) {
  const MatchState full_time{90, 2, 1};
  for (const auto& params : {GameStateParams{}, late_goals()}) {
    const auto sim = simulate_match(kRates, run(1'000), params, full_time);
    const auto width = static_cast<std::size_t>(sim.max_goals) + 1;
    EXPECT_DOUBLE_EQ(sim.scoreline_grid[2 * width + 1], 1.0);
    EXPECT_DOUBLE_EQ(sim.outcomes.home_win, 1.0);
  }
}

// From half-time, a side adds its xg times the profile's share of the second half.
TEST(GameState, StartingAtHalfTimeAddsTheRemainingShare) {
  const MatchState half_time{45, 1, 0};
  const auto flat = simulate_match(kRates, run(), GameStateParams{}, half_time);
  EXPECT_NEAR(flat.mean_home_goals, 1.0 + kRates.home_xg / 2, 0.01);

  const double second_half = (1.8 + 2.4 + 3.0) / (1.0 + 1.2 + 1.4 + 1.8 + 2.4 + 3.0);
  const auto late = simulate_match(kRates, run(), late_goals(), half_time);
  EXPECT_NEAR(late.mean_home_goals, 1.0 + kRates.home_xg * second_half, 0.01);
  EXPECT_NEAR(late.mean_away_goals, kRates.away_xg * second_half, 0.01);
}

// A side that attacks harder when a goal behind pulls more games level.
TEST(GameState, TrailingSidePushingRaisesDraws) {
  GameStateParams chase;
  chase.home_multipliers[1] = 2.0;
  chase.away_multipliers[1] = 2.0;
  const auto base = simulate_match(kRates, run(), GameStateParams{}, MatchState{});
  const auto pushed = simulate_match(kRates, run(), chase, MatchState{});
  EXPECT_GT(pushed.outcomes.draw, base.outcomes.draw + 0.02);
}

TEST(GameState, DeterministicForASeedAndThreadCount) {
  GameStateParams params = late_goals();
  params.away_multipliers[3] = 0.7;
  const auto a = simulate_match(kRates, run(20'000, 3), params, MatchState{30, 0, 1});
  const auto b = simulate_match(kRates, run(20'000, 3), params, MatchState{30, 0, 1});
  EXPECT_EQ(a.scoreline_grid, b.scoreline_grid);
}

TEST(GameState, RejectsBadParameters) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (const double bad : {0.0, -1.0, nan, inf, subspot::kMaxGameStateFactor * 1.01}) {
    GameStateParams profile, home, away;
    profile.time_profile[2] = bad;
    home.home_multipliers[0] = bad;
    away.away_multipliers[4] = bad;
    for (const auto& params : {profile, home, away}) {
      EXPECT_THROW(simulate_match(kRates, run(10), params, MatchState{}), std::invalid_argument);
    }
  }
}

TEST(GameState, RejectsBadStartingStates) {
  for (const MatchState bad : {MatchState{-1, 0, 0}, MatchState{91, 0, 0}, MatchState{0, -1, 0},
                               MatchState{0, 0, subspot::kMaxGridGoals + 1}}) {
    EXPECT_THROW(simulate_match(kRates, run(10), GameStateParams{}, bad), std::invalid_argument);
  }
}

TEST(GameState, SeasonDefaultsMatchTheConstantRateOverload) {
  const std::vector<subspot::TeamStanding> table{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  const std::vector<subspot::Fixture> fixtures{
      {0, 1, {1.4, 1.0}}, {1, 2, {1.2, 1.2}}, {2, 0, {0.9, 1.5}}};
  subspot::SeasonConfig config;
  config.num_simulations = 5'000;
  config.top_spots = 1;
  config.relegation_spots = 1;
  const auto a = subspot::simulate_season(table, fixtures, config);
  const auto b = subspot::simulate_season(table, fixtures, config, GameStateParams{});
  EXPECT_EQ(a.position_probs, b.position_probs);

  const auto c = subspot::simulate_season(table, fixtures, config, late_goals());
  const auto d = subspot::simulate_season(table, fixtures, config, late_goals());
  EXPECT_EQ(c.position_probs, d.position_probs);

  GameStateParams bad;
  bad.home_multipliers[2] = 0.0;
  EXPECT_THROW(subspot::simulate_season(table, fixtures, config, bad), std::invalid_argument);
}
