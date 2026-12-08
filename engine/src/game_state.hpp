#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <utility>

#include "subspot/match_sim.hpp"
#include "subspot/random.hpp"

namespace subspot {

// Throws std::invalid_argument unless every weight and multiplier is in (0, kMaxGameStateFactor].
// The comparisons are written so NaN fails them too.
inline void validate(const GameStateParams& params) {
  const auto valid = [](double x) { return x > 0.0 && x <= kMaxGameStateFactor; };
  const auto all_valid = [&](const auto& values) {
    return std::all_of(values.begin(), values.end(), valid);
  };
  if (!all_valid(params.time_profile) || !all_valid(params.home_multipliers) ||
      !all_valid(params.away_multipliers)) {
    throw std::invalid_argument("game-state weights and multipliers must be in (0, 10]");
  }
}

inline void validate(const MatchState& start) {
  if (start.minute < 0 || start.minute > kMatchMinutes) {
    throw std::invalid_argument("start minute must be between 0 and 90");
  }
  if (start.home_goals < 0 || start.away_goals < 0 || start.home_goals > kMaxGridGoals ||
      start.away_goals > kMaxGridGoals) {
    throw std::invalid_argument("start goals must be between 0 and kMaxGridGoals");
  }
}

// Draws one match's final score. Built once per call from validated params, then shared
// read-only by every thread.
class MatchSampler {
 public:
  explicit MatchSampler(const GameStateParams& params) : params_(params) {
    double total = 0.0;
    for (const double w : params.time_profile) total += w;
    for (std::size_t b = 0; b < share_per_minute_.size(); ++b) {
      share_per_minute_[b] = params.time_profile[b] / total / kBinMinutes;
    }
    const auto flat = [](const auto& values) {
      return std::all_of(values.begin(), values.end(),
                         [&](double x) { return x == values.front(); });
    };
    const auto ones = [](const auto& values) {
      return std::all_of(values.begin(), values.end(), [](double x) { return x == 1.0; });
    };
    constant_rate_ =
        flat(params.time_profile) && ones(params.home_multipliers) && ones(params.away_multipliers);
  }

  std::pair<int, int> operator()(const MatchRates& rates, const MatchState& start,
                                 std::mt19937_64& rng) const {
    if (constant_rate_) {
      // A sum of independent Poissons is Poisson with the summed rate, so with constant rates
      // one draw per side covers the rest of the match. From kickoff this is the exact draw
      // sequence the engine has always made.
      const double left = static_cast<double>(kMatchMinutes - start.minute) / kMatchMinutes;
      return {start.home_goals + poisson_knuth(rates.home_xg * left, rng),
              start.away_goals + poisson_knuth(rates.away_xg * left, rng)};
    }
    return simulate_events(rates, start, rng);
  }

 private:
  static constexpr double kBinMinutes = static_cast<double>(kMatchMinutes) / kTimeBins;

  static std::size_t state_index(int goal_diff) {
    return static_cast<std::size_t>(std::clamp(goal_diff, -2, 2) + 2);
  }

  // Event-driven: inside each bin the combined rate is constant until a goal changes the score,
  // so the wait for the next goal is exponential. A wait that runs past the bin's end restarts
  // at the boundary with the next bin's rates, which is exact because the exponential is
  // memoryless.
  std::pair<int, int> simulate_events(const MatchRates& rates, const MatchState& start,
                                      std::mt19937_64& rng) const {
    int home = start.home_goals;
    int away = start.away_goals;
    double t = start.minute;
    for (int b = std::min(start.minute / static_cast<int>(kBinMinutes), kTimeBins - 1);
         b < kTimeBins && t < kMatchMinutes; ++b) {
      const double end = (b + 1) * kBinMinutes;
      const double share = share_per_minute_[static_cast<std::size_t>(b)];
      while (true) {
        const double home_rate =
            rates.home_xg * share * params_.home_multipliers[state_index(home - away)];
        const double away_rate =
            rates.away_xg * share * params_.away_multipliers[state_index(away - home)];
        const double total = home_rate + away_rate;
        // 1 - u is in (0, 1], so the log is finite.
        t += -std::log(1.0 - uniform01(rng)) / total;
        if (t >= end) {
          t = end;
          break;
        }
        if (uniform01(rng) * total < home_rate) {
          ++home;
        } else {
          ++away;
        }
      }
    }
    return {home, away};
  }

  GameStateParams params_;
  std::array<double, kTimeBins> share_per_minute_{};
  bool constant_rate_ = true;
};

}  // namespace subspot
