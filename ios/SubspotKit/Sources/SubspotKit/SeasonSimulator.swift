import Foundation
import SubspotEngine

/// One team's simulated end-of-season outcome.
public struct SeasonOdds: Equatable, Sendable {
    public let team: String
    public let meanPoints: Double
    public let title: Double
    public let topFour: Double
    public let relegation: Double
    /// positions[i] = P(finishing in position i + 1).
    public let positions: [Double]
}

/// A match still to play, with the model's expected goals for it.
public struct RatedFixture: Equatable, Sendable {
    public let home: String
    public let away: String
    public let rates: GoalRates

    public init(home: String, away: String, rates: GoalRates) {
        self.home = home
        self.away = away
        self.rates = rates
    }
}

public enum SeasonSimulatorError: Error, Equatable {
    case tooFewTeams(Int)
    case unknownTeam(String)
    case teamPlaysItself(String)
    case invalidRates(home: String, away: String)
    case negativePoints(String)
    case invalidSimulationCount(Int)
}

/// Swift front end for the C++ season simulator (engine/src/season_sim.cpp), called through
/// Swift's C++ interoperability.
public enum SeasonSimulator {
    /// Validates in Swift before calling C++: the engine reports bad input by throwing a C++
    /// exception, and a C++ exception that reaches Swift terminates the app.
    public static func simulate(
        table: [SeasonSnapshot.Standing],
        fixtures: [RatedFixture],
        simulations: Int = 20_000,
        threads: Int = ProcessInfo.processInfo.activeProcessorCount,
        seed: UInt64 = 42
    ) throws -> [SeasonOdds] {
        // Title, top four and bottom three must all exist.
        guard table.count >= 4 else { throw SeasonSimulatorError.tooFewTeams(table.count) }
        guard simulations > 0 else { throw SeasonSimulatorError.invalidSimulationCount(simulations) }
        let index = Dictionary(uniqueKeysWithValues: table.enumerated().map { ($1.id, $0) })

        var cxxTable = subspot.Table()
        for row in table {
            guard row.points >= 0 else { throw SeasonSimulatorError.negativePoints(row.id) }
            cxxTable.push_back(subspot.TeamStanding(
                points: Int32(row.points),
                goals_for: Int32(row.goalsFor),
                goals_against: Int32(row.goalsAgainst)
            ))
        }

        var cxxFixtures = subspot.Fixtures()
        for fixture in fixtures {
            guard let h = index[fixture.home] else { throw SeasonSimulatorError.unknownTeam(fixture.home) }
            guard let a = index[fixture.away] else { throw SeasonSimulatorError.unknownTeam(fixture.away) }
            guard h != a else { throw SeasonSimulatorError.teamPlaysItself(fixture.home) }
            let r = fixture.rates
            guard r.home > 0, r.away > 0, r.home.isFinite, r.away.isFinite else {
                throw SeasonSimulatorError.invalidRates(home: fixture.home, away: fixture.away)
            }
            cxxFixtures.push_back(subspot.Fixture(
                home: h, away: a, rates: subspot.MatchRates(home_xg: r.home, away_xg: r.away)
            ))
        }

        var config = subspot.SeasonConfig()
        config.num_simulations = simulations
        config.num_threads = max(1, threads)
        config.seed = seed
        config.top_spots = 4
        config.relegation_spots = 3

        let result = subspot.simulate_season(cxxTable, cxxFixtures, config)
        let n = table.count
        let positions = Array(result.position_probs)
        let meanPoints = Array(result.mean_points)
        let title = Array(result.title)
        let top = Array(result.top)
        let relegation = Array(result.relegation)
        return table.enumerated().map { i, row in
            SeasonOdds(
                team: row.id, meanPoints: meanPoints[i], title: title[i], topFour: top[i],
                relegation: relegation[i], positions: Array(positions[(i * n)..<((i + 1) * n)])
            )
        }
    }
}
