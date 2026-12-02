import Foundation

/// A win/draw/loss forecast for one Premier League match.
public struct MatchForecast: Equatable, Sendable {
    public let homeTeam: String
    public let awayTeam: String
    public let homeWin: Double
    public let draw: Double
    public let awayWin: Double

    public enum ValidationError: Error, Equatable {
        case probabilityOutOfRange(Double)
        case probabilitiesDoNotSumToOne(Double)
        case invalidMaxGoals(Int)
    }

    /// Tolerance for floating-point rounding in the three probabilities.
    public static let sumTolerance = 1e-6

    public init(homeTeam: String, awayTeam: String, homeWin: Double, draw: Double, awayWin: Double) throws {
        self.homeTeam = homeTeam
        self.awayTeam = awayTeam
        self.homeWin = homeWin
        self.draw = draw
        self.awayWin = awayWin
        try validate()
    }

    private func validate() throws {
        for p in [homeWin, draw, awayWin] where !(0.0...1.0).contains(p) {
            throw ValidationError.probabilityOutOfRange(p)
        }
        let total = homeWin + draw + awayWin
        // Qualified: with C++ interop on, C++'s std abs is also visible and Swift 6.1 calls it ambiguous.
        if Swift.abs(total - 1.0) > Self.sumTolerance {
            throw ValidationError.probabilitiesDoNotSumToOne(total)
        }
    }
}
