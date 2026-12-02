import SubspotEngine
import XCTest
@testable import SubspotKit

private func standing(_ id: String, points: Int = 0, goalsFor: Int = 0, goalsAgainst: Int = 0)
    -> SeasonSnapshot.Standing {
    SeasonSnapshot.Standing(id: id, name: id.uppercased(), played: 0, points: points,
                            goalsFor: goalsFor, goalsAgainst: goalsAgainst)
}

private func fixture(_ home: String, _ away: String, _ rates: GoalRates)
    -> (pairing: SeasonSnapshot.Pairing, rates: GoalRates) {
    (SeasonSnapshot.Pairing(home: home, away: away), rates)
}

final class SeasonSimulatorTests: XCTestCase {
    private let level = ["a", "b", "c", "d"].map { standing($0) }

    // A and B level on everything with one match left, C and D far behind with nothing to play:
    // A finishes first on a home win, or on a draw half the time (seeded coin-flip tiebreak).
    // This crosses the bridge twice: C++ simulation vs the Swift Poisson calculation.
    func testTwoHorseRaceMatchesHandComputedAnswer() throws {
        let rates = GoalRates(home: 1.4, away: 1.1)
        let table = [standing("a", points: 50), standing("b", points: 50), standing("c"), standing("d")]
        let odds = try SeasonSimulator.simulate(
            table: table, fixtures: [fixture("a", "b", rates)],
            simulations: 100_000, threads: 4
        )
        let exact = try MatchForecast.poisson(homeTeam: "a", awayTeam: "b", rates: rates)
        XCTAssertEqual(odds[0].title, exact.homeWin + exact.draw / 2, accuracy: 0.006)
        XCTAssertEqual(odds[0].meanPoints, 50 + 3 * exact.homeWin + exact.draw, accuracy: 0.02)
        XCTAssertEqual(odds[3].relegation, 1.0)  // relegation is the bottom three of four
    }

    func testProbabilitiesAreConsistent() throws {
        let fixtures = [("a", "b"), ("c", "d"), ("b", "c"), ("d", "a")].map {
            fixture($0.0, $0.1, GoalRates(home: 1.5, away: 1.1))
        }
        let odds = try SeasonSimulator.simulate(table: level, fixtures: fixtures, simulations: 20_000)
        XCTAssertEqual(odds.map(\.title).reduce(0, +), 1.0, accuracy: 1e-9)
        XCTAssertEqual(odds.map(\.topFour).reduce(0, +), 4.0, accuracy: 1e-9)
        XCTAssertEqual(odds.map(\.relegation).reduce(0, +), 3.0, accuracy: 1e-9)
        for team in odds {
            XCTAssertLessThanOrEqual(team.title, team.topFour)
        }
    }

    func testSameSeedIsDeterministic() throws {
        let fixtures = [fixture("a", "b", GoalRates(home: 1.2, away: 1.0))]
        let first = try SeasonSimulator.simulate(table: level, fixtures: fixtures, simulations: 5_000, seed: 7)
        let second = try SeasonSimulator.simulate(table: level, fixtures: fixtures, simulations: 5_000, seed: 7)
        XCTAssertEqual(first, second)
    }

    func testInvalidInputThrowsInSwiftInsteadOfReachingCxx() {
        let ok = GoalRates(home: 1, away: 1)
        XCTAssertThrowsError(try SeasonSimulator.simulate(
            table: level, fixtures: [fixture("a", "zz", ok)]
        )) { XCTAssertEqual($0 as? SeasonSimulatorError, .unknownTeam("zz")) }
        XCTAssertThrowsError(try SeasonSimulator.simulate(
            table: level, fixtures: [fixture("a", "a", ok)]
        )) { XCTAssertEqual($0 as? SeasonSimulatorError, .teamPlaysItself("a")) }
        XCTAssertThrowsError(try SeasonSimulator.simulate(
            table: level, fixtures: [fixture("a", "b", GoalRates(home: 0, away: 1))]
        ))
        XCTAssertThrowsError(try SeasonSimulator.simulate(table: Array(level.prefix(3)), fixtures: []))
        XCTAssertThrowsError(try SeasonSimulator.simulate(table: level, fixtures: [], simulations: 0))
        XCTAssertThrowsError(try SeasonSimulator.simulate(
            table: level, fixtures: [fixture("zz", "a", ok)]
        )) { XCTAssertEqual($0 as? SeasonSimulatorError, .unknownTeam("zz")) }
    }

    func testEachRateCheckRejectsOnItsOwn() {
        for rates in [GoalRates(home: 1, away: 0), GoalRates(home: .infinity, away: 1),
                      GoalRates(home: 1, away: .nan), GoalRates(home: 31, away: 1)] {
            XCTAssertThrowsError(try SeasonSimulator.simulate(
                table: level, fixtures: [fixture("a", "b", rates)]
            )) {
                XCTAssertEqual($0 as? SeasonSimulatorError, .invalidRates(home: "a", away: "b"))
            }
        }
    }

    // Each of these used to trap (or, for huge points, overflow inside C++) instead of throwing.
    func testMalformedTablesThrowInsteadOfCrashing() {
        func rejects(_ table: [SeasonSnapshot.Standing], fixtures: [(pairing: SeasonSnapshot.Pairing, rates: GoalRates)] = [],
                     _ expected: SeasonSimulatorError) {
            XCTAssertThrowsError(try SeasonSimulator.simulate(table: table, fixtures: fixtures)) {
                XCTAssertEqual($0 as? SeasonSimulatorError, expected)
            }
        }
        rejects(level + [standing("a")], .duplicateTeam("a"))
        rejects([standing("a", points: -1)] + level.dropFirst(), .negativePoints("a"))
        rejects([standing("a", points: Int.max)] + level.dropFirst(), .tooManyPoints("a"))
        rejects([standing("a", goalsFor: -1)] + level.dropFirst(), .invalidGoals("a"))
        rejects([standing("a", goalsAgainst: Int(Int32.max) + 1)] + level.dropFirst(),
                .invalidGoals("a"))
        // At the cap now, one more match would take the leader past it.
        let max = Int(subspot.max_season_points())
        let fixture = fixture("a", "b", GoalRates(home: 1, away: 1))
        rejects([standing("a", points: max - 2)] + level.dropFirst(), fixtures: [fixture],
                .tooManyPoints("a"))
        XCTAssertNoThrow(try SeasonSimulator.simulate(
            table: [standing("a", points: max - 3)] + level.dropFirst(), fixtures: [fixture],
            simulations: 100
        ))
    }
}
