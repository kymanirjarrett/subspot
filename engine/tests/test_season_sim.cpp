#include <gtest/gtest.h>

#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "subspot/match_sim.hpp"
#include "subspot/season_sim.hpp"

using subspot::exact_poisson_outcomes;
using subspot::Fixture;
using subspot::Fixtures;
using subspot::kMaxExpectedGoals;
using subspot::kMaxSeasonPoints;
using subspot::kMaxTableGoals;
using subspot::SeasonConfig;
using subspot::simulate_season;
using subspot::Table;
using subspot::TeamStanding;

namespace {

SeasonConfig config(std::size_t threads = 4, std::size_t sims = 100'000) {
  SeasonConfig c;
  c.num_simulations = sims;
  c.num_threads = threads;
  c.seed = 11;
  c.top_spots = 2;
  c.relegation_spots = 1;
  return c;
}

// Four teams, a double round robin still to play, uneven starting points.
std::vector<TeamStanding> small_table() { return {{10, 12, 4}, {8, 9, 6}, {8, 7, 7}, {3, 3, 14}}; }

std::vector<Fixture> round_robin(std::size_t n) {
  std::vector<Fixture> fixtures;
  for (std::size_t h = 0; h < n; ++h) {
    for (std::size_t a = 0; a < n; ++a) {
      if (h != a) {
        fixtures.push_back({h, a, {1.2 + 0.1 * static_cast<double>(n - h), 1.0}});
      }
    }
  }
  return fixtures;
}

}  // namespace

// Two level teams, one match left. A wins the league outright with a home win; a draw leaves
// them level on points, goal difference and goals, so the coin-flip tiebreak decides it.
// P(A champions) = P(home win) + P(draw) / 2, computed exactly from the Poisson pmf.
TEST(SeasonSim, TwoTeamLeagueMatchesHandComputedAnswer) {
  const subspot::MatchRates rates{1.4, 1.1};
  SeasonConfig c = config();
  c.top_spots = 1;
  const auto result = simulate_season({{0, 0, 0}, {0, 0, 0}}, {{0, 1, rates}}, c);
  const auto exact = exact_poisson_outcomes(rates);
  // 100k sims: standard error ~0.0016.
  EXPECT_NEAR(result.title[0], exact.home_win + exact.draw / 2, 0.006);
  EXPECT_NEAR(result.title[1], exact.away_win + exact.draw / 2, 0.006);
  EXPECT_NEAR(result.mean_points[0], 3 * exact.home_win + exact.draw, 0.01);
}

TEST(SeasonSim, UncatchableLeaderIsCertain) {
  const auto result = simulate_season({{20, 0, 0}, {0, 0, 0}}, {{0, 1, {1.0, 1.0}}}, config());
  EXPECT_DOUBLE_EQ(result.title[0], 1.0);
  EXPECT_DOUBLE_EQ(result.relegation[1], 1.0);
}

TEST(SeasonSim, NoFixturesLeftRanksTheCurrentTable) {
  const auto result = simulate_season(small_table(), {}, config());
  // Teams 1 and 2 are level on 8 points; team 1 has the better goal difference.
  EXPECT_DOUBLE_EQ(result.position_probs[0 * 4 + 0], 1.0);
  EXPECT_DOUBLE_EQ(result.position_probs[1 * 4 + 1], 1.0);
  EXPECT_DOUBLE_EQ(result.position_probs[2 * 4 + 2], 1.0);
  EXPECT_DOUBLE_EQ(result.position_probs[3 * 4 + 3], 1.0);
}

TEST(SeasonSim, PositionProbabilitiesSumToOne) {
  const auto result = simulate_season(small_table(), round_robin(4), config());
  const std::size_t n = result.num_teams;
  for (std::size_t i = 0; i < n; ++i) {
    double team_total = 0.0;
    double position_total = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      team_total += result.position_probs[i * n + j];      // team i over every position
      position_total += result.position_probs[j * n + i];  // position i over every team
    }
    EXPECT_NEAR(team_total, 1.0, 1e-9);
    EXPECT_NEAR(position_total, 1.0, 1e-9);
  }
}

TEST(SeasonSim, PointsDistributionSumsToOne) {
  const auto result = simulate_season(small_table(), round_robin(4), config());
  const auto width = static_cast<std::size_t>(result.max_points) + 1;
  for (std::size_t t = 0; t < result.num_teams; ++t) {
    const auto first = result.points_probs.begin() + static_cast<std::ptrdiff_t>(t * width);
    EXPECT_NEAR(std::accumulate(first, first + static_cast<std::ptrdiff_t>(width), 0.0), 1.0, 1e-9);
  }
}

TEST(SeasonSim, SummaryOddsMatchPositionProbabilities) {
  const auto r = simulate_season(small_table(), round_robin(4), config());
  for (std::size_t t = 0; t < 4; ++t) {
    EXPECT_DOUBLE_EQ(r.title[t], r.position_probs[t * 4]);
    EXPECT_NEAR(r.top[t], r.position_probs[t * 4] + r.position_probs[t * 4 + 1], 1e-12);
    EXPECT_DOUBLE_EQ(r.relegation[t], r.position_probs[t * 4 + 3]);
  }
}

TEST(SeasonSim, SameSeedIsDeterministic) {
  const auto a = simulate_season(small_table(), round_robin(4), config());
  const auto b = simulate_season(small_table(), round_robin(4), config());
  EXPECT_EQ(a.position_probs, b.position_probs);
  EXPECT_EQ(a.points_probs, b.points_probs);
}

TEST(SeasonSim, ThreadCountDoesNotBiasResults) {
  const auto single = simulate_season(small_table(), round_robin(4), config(1));
  const auto multi = simulate_season(small_table(), round_robin(4), config(8));
  for (std::size_t t = 0; t < 4; ++t) {
    EXPECT_NEAR(single.title[t], multi.title[t], 0.01);
  }
}

TEST(SeasonSim, RejectsInvalidInput) {
  const auto c = config();
  EXPECT_THROW(simulate_season({}, {}, c), std::invalid_argument);
  EXPECT_THROW(simulate_season({{0, 0, 0}, {0, 0, 0}}, {{1, 1, {1.0, 1.0}}}, c),
               std::invalid_argument);
  EXPECT_THROW(simulate_season({{0, 0, 0}, {0, 0, 0}}, {{0, 2, {1.0, 1.0}}}, c),
               std::invalid_argument);
  EXPECT_THROW(simulate_season({{0, 0, 0}, {0, 0, 0}}, {{0, 1, {0.0, 1.0}}}, c),
               std::invalid_argument);
  EXPECT_THROW(simulate_season({{-1, 0, 0}, {0, 0, 0}}, {}, c), std::invalid_argument);
  SeasonConfig zero = c;
  zero.num_simulations = 0;
  EXPECT_THROW(simulate_season(small_table(), {}, zero), std::invalid_argument);
  // Each half of the index and rate checks on its own.
  EXPECT_THROW(simulate_season({{0, 0, 0}, {0, 0, 0}}, {{2, 0, {1.0, 1.0}}}, c),
               std::invalid_argument);
  EXPECT_THROW(simulate_season({{0, 0, 0}, {0, 0, 0}}, {{0, 1, {1.0, 0.0}}}, c),
               std::invalid_argument);
}

TEST(SeasonSim, RejectsRatesThatAreNotFiniteOrTooLarge) {
  const auto c = config();
  const Table two{{0, 0, 0}, {0, 0, 0}};
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(simulate_season(two, {{0, 1, {inf, 1.0}}}, c), std::invalid_argument);
  EXPECT_THROW(simulate_season(two, {{0, 1, {1.0, nan}}}, c), std::invalid_argument);
  EXPECT_THROW(simulate_season(two, {{0, 1, {kMaxExpectedGoals + 1, 1.0}}}, c),
               std::invalid_argument);
  EXPECT_NO_THROW(simulate_season(two, {{0, 1, {kMaxExpectedGoals, 1.0}}}, c));
}

TEST(SeasonSim, RejectsTablesThatWouldOverflowThePointsHistogram) {
  const auto c = config();
  const Fixtures one{{0, 1, {1.0, 1.0}}};
  // Used to overflow int and write past the histogram (found with ASan/UBSan).
  EXPECT_THROW(simulate_season({{2147483646, 0, 0}, {0, 0, 0}}, one, c), std::invalid_argument);
  EXPECT_THROW(simulate_season({{kMaxSeasonPoints - 2, 0, 0}, {0, 0, 0}}, one, c),
               std::invalid_argument);
  EXPECT_NO_THROW(simulate_season({{kMaxSeasonPoints - 3, 0, 0}, {0, 0, 0}}, one, c));
  EXPECT_THROW(simulate_season({{0, -1, 0}, {0, 0, 0}}, {}, c), std::invalid_argument);
  EXPECT_THROW(simulate_season({{0, 0, kMaxTableGoals + 1}, {0, 0, 0}}, {}, c),
               std::invalid_argument);
}

TEST(SeasonSim, RejectsSpotsLargerThanTeamCount) {
  const auto table = small_table();
  SeasonConfig top = config();
  top.top_spots = table.size() + 1;
  EXPECT_THROW(simulate_season(table, {}, top), std::invalid_argument);
  SeasonConfig bottom = config();
  bottom.relegation_spots = table.size() + 1;
  EXPECT_THROW(simulate_season(table, {}, bottom), std::invalid_argument);
  SeasonConfig all = config();
  all.top_spots = table.size();
  all.relegation_spots = table.size();
  EXPECT_NO_THROW(simulate_season(table, {}, all));
}

TEST(SeasonSim, HugeThreadCountIsClamped) {
  SeasonConfig c = config();
  c.num_simulations = 10;
  c.num_threads = 1'000'000'000;
  const auto result = simulate_season(small_table(), round_robin(4), c);
  EXPECT_NEAR(std::accumulate(result.title.begin(), result.title.end(), 0.0), 1.0, 1e-9);
}
