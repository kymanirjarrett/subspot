import Foundation

/// Expected goals for each side of one match, as produced by the goal-rate model.
public struct GoalRates: Equatable, Sendable {
    public let home: Double
    public let away: Double

    public init(home: Double, away: Double) {
        self.home = home
        self.away = away
    }
}

extension MatchForecast {
    /// Win/draw/loss probabilities when each side's goals are an independent Poisson count,
    /// the same calculation the Python models use (scorelines up to `maxGoals`, renormalized).
    public static func poisson(
        homeTeam: String, awayTeam: String, rates: GoalRates, maxGoals: Int = 10
    ) throws -> MatchForecast {
        guard maxGoals >= 0 else { throw MatchForecast.ValidationError.invalidMaxGoals(maxGoals) }
        let home = (0...maxGoals).map { poissonPMF($0, rates.home) }
        let away = (0...maxGoals).map { poissonPMF($0, rates.away) }
        var homeWin = 0.0, draw = 0.0, awayWin = 0.0
        for h in 0...maxGoals {
            for a in 0...maxGoals {
                let p = home[h] * away[a]
                if h > a { homeWin += p } else if h == a { draw += p } else { awayWin += p }
            }
        }
        let total = homeWin + draw + awayWin
        return try MatchForecast(
            homeTeam: homeTeam, awayTeam: awayTeam,
            homeWin: homeWin / total, draw: draw / total, awayWin: awayWin / total
        )
    }
}

/// P(K = k) for K ~ Poisson(lambda), computed in log space so large k cannot overflow.
func poissonPMF(_ k: Int, _ lambda: Double) -> Double {
    exp(Double(k) * log(lambda) - lambda - lgamma(Double(k) + 1))
}
