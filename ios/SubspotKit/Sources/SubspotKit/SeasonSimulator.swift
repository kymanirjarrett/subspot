import Foundation
import SubspotEngine

/// One team's simulated end-of-season outcome.
public struct SeasonOdds: Equatable, Sendable {
    public let team: String
    public let meanPoints: Double
    public let title: Double
    public let topFour: Double
    public let relegation: Double
}

public enum SeasonSimulatorError: Error, Equatable {
    case tooFewTeams(Int)
    case unknownTeam(String)
    case teamPlaysItself(String)
    case invalidRates(home: String, away: String)
    case negativePoints(String)
    case invalidSimulationCount(Int)
    case duplicateTeam(String)
    case invalidGoals(String)
    case tooManyPoints(String)
}

/// Swift front end for the C++ season simulator (engine/src/season_sim.cpp), called through
/// Swift's C++ interoperability.
public enum SeasonSimulator {
    /// Validates in Swift before calling C++: the engine reports bad input by throwing a C++
    /// exception, and a C++ exception that reaches Swift terminates the app.
    public static func simulate(
        table: [SeasonSnapshot.Standing],
        fixtures: [(pairing: SeasonSnapshot.Pairing, rates: GoalRates)],
        simulations: Int = 20_000,
        threads: Int = ProcessInfo.processInfo.activeProcessorCount,
        seed: UInt64 = 42
    ) throws -> [SeasonOdds] {
        // Title, top four and bottom three must all exist.
        guard table.count >= 4 else { throw SeasonSimulatorError.tooFewTeams(table.count) }
        guard simulations > 0 else { throw SeasonSimulatorError.invalidSimulationCount(simulations) }
        // The same limits the C++ validator enforces (engine/include/subspot/*.hpp).
        let maxGoals = Int(subspot.max_table_goals()), maxPoints = Int(subspot.max_season_points())
        var index: [String: Int] = [:]
        var cxxTable = subspot.Table()
        for (i, row) in table.enumerated() {
            guard index.updateValue(i, forKey: row.id) == nil else {
                throw SeasonSimulatorError.duplicateTeam(row.id)
            }
            guard row.points >= 0 else { throw SeasonSimulatorError.negativePoints(row.id) }
            guard row.points <= maxPoints else { throw SeasonSimulatorError.tooManyPoints(row.id) }
            guard (0...maxGoals).contains(row.goalsFor), (0...maxGoals).contains(row.goalsAgainst) else {
                throw SeasonSimulatorError.invalidGoals(row.id)
            }
            // Every value is now within the C++ limits, so these conversions cannot trap.
            cxxTable.push_back(subspot.TeamStanding(
                points: Int32(row.points),
                goals_for: Int32(row.goalsFor),
                goals_against: Int32(row.goalsAgainst)
            ))
        }

        var ceiling = table.map(\.points)
        var cxxFixtures = subspot.Fixtures()
        for (fixture, r) in fixtures {
            guard let h = index[fixture.home] else { throw SeasonSimulatorError.unknownTeam(fixture.home) }
            guard let a = index[fixture.away] else { throw SeasonSimulatorError.unknownTeam(fixture.away) }
            guard h != a else { throw SeasonSimulatorError.teamPlaysItself(fixture.home) }
            let valid = 0.0...subspot.max_expected_goals()
            guard r.home > 0, r.away > 0, valid.contains(r.home), valid.contains(r.away) else {
                throw SeasonSimulatorError.invalidRates(home: fixture.home, away: fixture.away)
            }
            ceiling[h] += 3
            ceiling[a] += 3
            cxxFixtures.push_back(subspot.Fixture(
                home: h, away: a, rates: subspot.MatchRates(home_xg: r.home, away_xg: r.away)
            ))
        }

        // Points plus a win in every remaining match must fit the engine's points histogram.
        for (i, row) in table.enumerated() where ceiling[i] > maxPoints {
            throw SeasonSimulatorError.tooManyPoints(row.id)
        }

        var config = subspot.SeasonConfig()
        config.num_simulations = simulations
        config.num_threads = max(1, threads)
        config.seed = seed

        let result = subspot.simulate_season(cxxTable, cxxFixtures, config)
        return table.indices.map { i in
            SeasonOdds(
                team: table[i].id, meanPoints: result.mean_points[i], title: result.title[i],
                topFour: result.top[i], relegation: result.relegation[i]
            )
        }
    }
}
