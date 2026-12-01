import Foundation
import Observation

/// One upcoming match with its forecast, ready to display.
public struct FixtureForecast: Identifiable, Equatable, Sendable {
    public var id: String { "\(home)-\(away)-\(kickoff.timeIntervalSince1970)" }
    public let kickoff: Date
    public let home: String
    public let away: String
    public let homeName: String
    public let awayName: String
    public let rates: GoalRates
    public let forecast: MatchForecast
}

/// Upcoming fixtures screen: Core ML goal rates, then Poisson win/draw/loss probabilities.
@MainActor
@Observable
public final class FixturesViewModel {
    public private(set) var fixtures: [FixtureForecast] = []
    public private(set) var errorMessage: String?

    private let snapshot: SeasonSnapshot
    private let model: GoalRateProviding

    public init(snapshot: SeasonSnapshot, model: GoalRateProviding) {
        self.snapshot = snapshot
        self.model = model
    }

    public func load() {
        do {
            let upcoming = snapshot.upcoming.sorted { $0.kickoff < $1.kickoff }
            let rates = try model.rates(for: upcoming.map { ($0.home, $0.away) })
            fixtures = try zip(upcoming, rates).map { fixture, rate in
                let homeName = snapshot.name(of: fixture.home)
                let awayName = snapshot.name(of: fixture.away)
                return FixtureForecast(
                    kickoff: fixture.kickoff, home: fixture.home, away: fixture.away,
                    homeName: homeName, awayName: awayName, rates: rate,
                    forecast: try .poisson(homeTeam: homeName, awayTeam: awayName, rates: rate)
                )
            }
            errorMessage = nil
        } catch {
            fixtures = []
            errorMessage = "Could not forecast fixtures: \(error)"
        }
    }
}

/// One row of the simulated final table.
public struct SeasonRow: Identifiable, Equatable, Sendable {
    public var id: String { team }
    public let team: String
    public let name: String
    public let points: Int
    public let odds: SeasonOdds
}

/// Season simulator screen: rates every remaining fixture with Core ML, then runs the C++
/// season simulator off the main thread.
@MainActor
@Observable
public final class SeasonViewModel {
    public private(set) var rows: [SeasonRow] = []
    public private(set) var isRunning = false
    public private(set) var errorMessage: String?

    public let simulations: Int
    private let snapshot: SeasonSnapshot
    private let model: GoalRateProviding

    public init(snapshot: SeasonSnapshot, model: GoalRateProviding, simulations: Int = 20_000) {
        self.snapshot = snapshot
        self.model = model
        self.simulations = simulations
    }

    public func run() async {
        guard !isRunning else { return }
        isRunning = true
        defer { isRunning = false }
        let snapshot = self.snapshot, model = self.model, simulations = self.simulations
        do {
            let odds = try await Task.detached(priority: .userInitiated) {
                let pairings = snapshot.remaining.map { ($0.home, $0.away) }
                let rates = try model.rates(for: pairings)
                let fixtures = zip(snapshot.remaining, rates).map {
                    RatedFixture(home: $0.home, away: $0.away, rates: $1)
                }
                return try SeasonSimulator.simulate(
                    table: snapshot.table, fixtures: fixtures, simulations: simulations
                )
            }.value
            let points = Dictionary(uniqueKeysWithValues: snapshot.table.map { ($0.id, $0.points) })
            rows = odds
                .map { SeasonRow(team: $0.team, name: snapshot.name(of: $0.team),
                                 points: points[$0.team] ?? 0, odds: $0) }
                .sorted { $0.odds.meanPoints > $1.odds.meanPoints }
            errorMessage = nil
        } catch {
            rows = []
            errorMessage = "Could not simulate the season: \(error)"
        }
    }
}
