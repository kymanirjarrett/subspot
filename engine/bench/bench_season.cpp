// Seasons simulated per second for a full 20-team, 380-fixture Premier League season.
// Run: cmake -S engine -B engine/build-bench -DCMAKE_BUILD_TYPE=Release \
//        -DSUBSPOT_BUILD_TESTS=OFF -DSUBSPOT_BUILD_BENCHMARKS=ON
//      cmake --build engine/build-bench -j && engine/build-bench/subspot_bench
#include <benchmark/benchmark.h>

#include <vector>

#include "subspot/season_sim.hpp"

namespace {

constexpr std::size_t kTeams = 20;
constexpr std::size_t kSeasonsPerCall = 10'000;

// Every pairing home and away, with rates spread like a real league (strong sides score more).
std::vector<subspot::Fixture> full_season() {
  std::vector<subspot::Fixture> fixtures;
  for (std::size_t h = 0; h < kTeams; ++h) {
    for (std::size_t a = 0; a < kTeams; ++a) {
      if (h != a) {
        const double home_strength = 1.0 + 0.05 * static_cast<double>(kTeams - h);
        const double away_strength = 0.6 + 0.05 * static_cast<double>(kTeams - a);
        fixtures.push_back({h, a, {home_strength, away_strength}});
      }
    }
  }
  return fixtures;
}

void run(benchmark::State& state, const subspot::GameStateParams& params) {
  const std::vector<subspot::TeamStanding> table(kTeams, {0, 0, 0});
  const auto fixtures = full_season();
  subspot::SeasonConfig config;
  config.num_simulations = kSeasonsPerCall;
  config.num_threads = static_cast<std::size_t>(state.range(0));
  for (auto _ : state) {
    benchmark::DoNotOptimize(subspot::simulate_season(table, fixtures, config, params));
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(kSeasonsPerCall));
}

// Default parameters: constant rates, one Poisson draw per side.
void BM_SimulateSeason(benchmark::State& state) { run(state, subspot::GameStateParams{}); }

// Non-trivial parameters force the event-driven path: goals later in the match, a trailing side
// pushing and a leading side sitting deeper.
void BM_SimulateSeasonGameState(benchmark::State& state) {
  subspot::GameStateParams params;
  params.time_profile = {0.85, 0.95, 1.0, 1.0, 1.05, 1.15};
  params.home_multipliers = {1.2, 1.15, 1.0, 0.9, 0.85};
  params.away_multipliers = {1.2, 1.15, 1.0, 0.9, 0.85};
  run(state, params);
}

// Real (wall-clock) time, since the work is spread across threads.
BENCHMARK(BM_SimulateSeason)
    ->Arg(1)
    ->Arg(2)
    ->Arg(4)
    ->Arg(8)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SimulateSeasonGameState)
    ->Arg(1)
    ->Arg(2)
    ->Arg(4)
    ->Arg(8)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
