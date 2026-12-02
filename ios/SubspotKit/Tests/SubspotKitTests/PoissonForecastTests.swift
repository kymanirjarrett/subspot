import XCTest
@testable import SubspotKit

final class PoissonForecastTests: XCTestCase {
    // Reference values from scipy.stats.poisson with the same 0-10 goal grid as the Python models.
    func testMatchesPythonReference() throws {
        let cases: [(GoalRates, [Double])] = [
            (GoalRates(home: 1.5, away: 1.2), [0.44146489, 0.25481693, 0.30371817]),
            (GoalRates(home: 2.6, away: 0.7), [0.78107569, 0.14149862, 0.07742569]),
        ]
        for (rates, expected) in cases {
            let f = try MatchForecast.poisson(homeTeam: "h", awayTeam: "a", rates: rates)
            XCTAssertEqual(f.homeWin, expected[0], accuracy: 1e-7)
            XCTAssertEqual(f.draw, expected[1], accuracy: 1e-7)
            XCTAssertEqual(f.awayWin, expected[2], accuracy: 1e-7)
        }
    }

    func testEqualRatesAreSymmetric() throws {
        let f = try MatchForecast.poisson(homeTeam: "h", awayTeam: "a", rates: GoalRates(home: 1.3, away: 1.3))
        XCTAssertEqual(f.homeWin, f.awayWin, accuracy: 1e-12)
    }

    func testNegativeMaxGoalsThrowsInsteadOfTrapping() {
        XCTAssertThrowsError(try MatchForecast.poisson(
            homeTeam: "h", awayTeam: "a", rates: GoalRates(home: 1, away: 1), maxGoals: -1
        )) { XCTAssertEqual($0 as? MatchForecast.ValidationError, .invalidMaxGoals(-1)) }
    }
}
