#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace subspot {

// Expected goals for each side over 90 minutes. Produced upstream by the ML model.
struct MatchRates {
  double home_xg;
  double away_xg;
};

// Accepted expected goals per side are in (0, kMaxExpectedGoals]. Real rates sit well under 10;
// the cap keeps the Poisson sampler fast and rejects infinity and NaN.
inline constexpr double kMaxExpectedGoals = 30.0;

// For Swift, whose 6.1 C++ interop does not import constexpr variables.
constexpr double max_expected_goals() { return kMaxExpectedGoals; }

// Largest scoreline grid edge simulate_match accepts, so grid sizes cannot overflow.
inline constexpr int kMaxGridGoals = 100;

// Win / draw / loss probabilities from the home side's perspective.
struct OutcomeProbabilities {
  double home_win;
  double draw;
  double away_win;
};

struct SimulationConfig {
  std::size_t num_simulations = 10'000;
  std::size_t num_threads = 1;
  std::uint64_t seed = 42;
  // Scorelines above this are folded into the last bucket of the grid. Must be 1 to kMaxGridGoals.
  int max_goals = 10;
};

// Game state: each side's scoring intensity at minute t is
//   xg * time_profile share of t's bin / bin length * multiplier[that side's goal difference].
// The profile is normalized to integrate to 1 over 90 minutes, so with every multiplier at 1 a
// side still averages xg goals. The defaults (flat profile, multipliers of 1) are today's
// constant-rate model and keep its one-draw fast path.
inline constexpr int kMatchMinutes = 90;
inline constexpr int kTimeBins = 6;  // 15-minute bins
inline constexpr int kGoalDiffStates = 5;
// Bounds on every profile weight and multiplier, so no rate can be zero, negative or runaway.
inline constexpr double kMaxGameStateFactor = 10.0;

struct GameStateParams {
  // Relative weight of each 15-minute bin; only ratios matter. Each in (0, kMaxGameStateFactor].
  std::array<double, kTimeBins> time_profile{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  // Indexed by the side's own goal difference: [<= -2, -1, 0, +1, >= +2]. Each in
  // (0, kMaxGameStateFactor].
  std::array<double, kGoalDiffStates> home_multipliers{1.0, 1.0, 1.0, 1.0, 1.0};
  std::array<double, kGoalDiffStates> away_multipliers{1.0, 1.0, 1.0, 1.0, 1.0};
};

// Where a match starts from: a minute in [0, 90] and the goals so far (0 to kMaxGridGoals).
struct MatchState {
  int minute = 0;
  int home_goals = 0;
  int away_goals = 0;
};

struct SimulationResult {
  OutcomeProbabilities outcomes;
  double mean_home_goals;
  double mean_away_goals;
  // scoreline_grid[h * (max_goals + 1) + a] = P(home scores h, away scores a)
  std::vector<double> scoreline_grid;
  int max_goals;
};

// Monte Carlo simulation. Deterministic for a given seed and thread count, on any compiler.
// The scoring rate is constant across the match, so each side's goals are one Poisson draw.
SimulationResult simulate_match(const MatchRates& rates, const SimulationConfig& config);

// The same, with scoring rates that change with the minute and the score, starting from `start`.
// A separate overload rather than default arguments, which Swift's C++ interop does not import.
SimulationResult simulate_match(const MatchRates& rates, const SimulationConfig& config,
                                const GameStateParams& params, const MatchState& start);

// Closed-form answer for independent Poisson goals. The simulator must converge to this
// when rates are constant, which is how the engine is tested.
OutcomeProbabilities exact_poisson_outcomes(const MatchRates& rates, int max_goals = 20);

}  // namespace subspot
