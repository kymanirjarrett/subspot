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

void BM_SimulateSeason(benchmark::State& state) {
  const std::vector<subspot::TeamStanding> table(kTeams, {0, 0, 0});
  const auto fixtures = full_season();
  subspot::SeasonConfig config;
  config.num_simulations = kSeasonsPerCall;
  config.num_threads = static_cast<std::size_t>(state.range(0));
  for (auto _ : state) {
    benchmark::DoNotOptimize(subspot::simulate_season(table, fixtures, config));
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(kSeasonsPerCall));
}

// Real (wall-clock) time, since the work is spread across threads.
BENCHMARK(BM_SimulateSeason)
    ->Arg(1)
    ->Arg(2)
    ->Arg(4)
    ->Arg(8)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
