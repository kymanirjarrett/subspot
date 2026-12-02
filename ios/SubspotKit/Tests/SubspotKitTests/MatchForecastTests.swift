import XCTest
@testable import SubspotKit

final class MatchForecastTests: XCTestCase {
    func testValidForecastKeepsItsProbabilities() throws {
        let forecast = try MatchForecast(
            homeTeam: "arsenal", awayTeam: "wolves", homeWin: 0.72, draw: 0.18, awayWin: 0.10
        )
        XCTAssertEqual(forecast.draw, 0.18, accuracy: 1e-12)
    }

    func testRejectsProbabilitiesThatDoNotSumToOne() {
        XCTAssertThrowsError(
            try MatchForecast(homeTeam: "a", awayTeam: "b", homeWin: 0.5, draw: 0.5, awayWin: 0.5)
        ) { error in
            guard let validationError = error as? MatchForecast.ValidationError,
                  case .probabilitiesDoNotSumToOne = validationError else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }

    func testRejectsNegativeProbability() {
        XCTAssertThrowsError(
            try MatchForecast(homeTeam: "a", awayTeam: "b", homeWin: 1.1, draw: -0.1, awayWin: 0.0)
        )
    }
}
