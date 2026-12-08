// Python bindings so backtests in ml/ run the exact same simulator the iOS app ships.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <tuple>
#include <vector>

#include "subspot/match_sim.hpp"
#include "subspot/season_sim.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_engine, m) {
  m.doc() = "Subspot C++ match simulation engine";

  py::class_<subspot::OutcomeProbabilities>(m, "OutcomeProbabilities")
      .def_readonly("home_win", &subspot::OutcomeProbabilities::home_win)
      .def_readonly("draw", &subspot::OutcomeProbabilities::draw)
      .def_readonly("away_win", &subspot::OutcomeProbabilities::away_win);

  // Lists of the wrong length raise TypeError in pybind11's conversion; out-of-range values
  // raise ValueError from the engine's own validation.
  py::class_<subspot::GameStateParams>(m, "GameStateParams")
      .def(py::init([](const std::array<double, subspot::kTimeBins>& time_profile,
                       const std::array<double, subspot::kGoalDiffStates>& home_multipliers,
                       const std::array<double, subspot::kGoalDiffStates>& away_multipliers) {
             return subspot::GameStateParams{time_profile, home_multipliers, away_multipliers};
           }),
           py::arg("time_profile") = subspot::GameStateParams{}.time_profile,
           py::arg("home_multipliers") = subspot::GameStateParams{}.home_multipliers,
           py::arg("away_multipliers") = subspot::GameStateParams{}.away_multipliers)
      .def_readwrite("time_profile", &subspot::GameStateParams::time_profile)
      .def_readwrite("home_multipliers", &subspot::GameStateParams::home_multipliers)
      .def_readwrite("away_multipliers", &subspot::GameStateParams::away_multipliers);

  py::class_<subspot::MatchState>(m, "MatchState")
      .def(py::init([](int minute, int home_goals, int away_goals) {
             return subspot::MatchState{minute, home_goals, away_goals};
           }),
           py::arg("minute") = 0, py::arg("home_goals") = 0, py::arg("away_goals") = 0)
      .def_readwrite("minute", &subspot::MatchState::minute)
      .def_readwrite("home_goals", &subspot::MatchState::home_goals)
      .def_readwrite("away_goals", &subspot::MatchState::away_goals);

  py::class_<subspot::SimulationResult>(m, "SimulationResult")
      .def_readonly("outcomes", &subspot::SimulationResult::outcomes)
      .def_readonly("mean_home_goals", &subspot::SimulationResult::mean_home_goals)
      .def_readonly("mean_away_goals", &subspot::SimulationResult::mean_away_goals)
      .def_readonly("scoreline_grid", &subspot::SimulationResult::scoreline_grid)
      .def_readonly("max_goals", &subspot::SimulationResult::max_goals);

  m.def(
      "simulate_match",
      [](double home_xg, double away_xg, std::size_t num_simulations, std::size_t num_threads,
         std::uint64_t seed, int max_goals, const subspot::GameStateParams& params,
         const subspot::MatchState& start) {
        subspot::SimulationConfig config{num_simulations, num_threads, seed, max_goals};
        py::gil_scoped_release release;
        return subspot::simulate_match({home_xg, away_xg}, config, params, start);
      },
      py::arg("home_xg"), py::arg("away_xg"), py::arg("num_simulations") = 10'000,
      py::arg("num_threads") = 1, py::arg("seed") = 42, py::arg("max_goals") = 10,
      py::arg("params") = subspot::GameStateParams{}, py::arg("start") = subspot::MatchState{});

  m.def(
      "exact_poisson_outcomes",
      [](double home_xg, double away_xg) {
        return subspot::exact_poisson_outcomes({home_xg, away_xg});
      },
      py::arg("home_xg"), py::arg("away_xg"));

  py::class_<subspot::SeasonResult>(m, "SeasonResult")
      .def_readonly("num_teams", &subspot::SeasonResult::num_teams)
      .def_readonly("max_points", &subspot::SeasonResult::max_points)
      .def_readonly("position_probs", &subspot::SeasonResult::position_probs)
      .def_readonly("points_probs", &subspot::SeasonResult::points_probs)
      .def_readonly("mean_points", &subspot::SeasonResult::mean_points)
      .def_readonly("title", &subspot::SeasonResult::title)
      .def_readonly("top", &subspot::SeasonResult::top)
      .def_readonly("relegation", &subspot::SeasonResult::relegation);

  // table: [(points, goals_for, goals_against)], fixtures: [(home, away, home_xg, away_xg)].
  m.def(
      "simulate_season",
      [](const std::vector<std::tuple<int, int, int>>& table,
         const std::vector<std::tuple<std::size_t, std::size_t, double, double>>& fixtures,
         std::size_t num_simulations, std::size_t num_threads, std::uint64_t seed,
         std::size_t top_spots, std::size_t relegation_spots,
         const subspot::GameStateParams& params) {
        std::vector<subspot::TeamStanding> standings;
        standings.reserve(table.size());
        for (const auto& [points, goals_for, goals_against] : table) {
          standings.push_back({points, goals_for, goals_against});
        }
        std::vector<subspot::Fixture> games;
        games.reserve(fixtures.size());
        for (const auto& [home, away, home_xg, away_xg] : fixtures) {
          games.push_back({home, away, {home_xg, away_xg}});
        }
        subspot::SeasonConfig config{num_simulations, num_threads, seed, top_spots,
                                     relegation_spots};
        py::gil_scoped_release release;
        return subspot::simulate_season(standings, games, config, params);
      },
      py::arg("table"), py::arg("fixtures"), py::arg("num_simulations") = 10'000,
      py::arg("num_threads") = 1, py::arg("seed") = 42, py::arg("top_spots") = 4,
      py::arg("relegation_spots") = 3, py::arg("params") = subspot::GameStateParams{});
}
