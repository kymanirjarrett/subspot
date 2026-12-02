import Foundation
import Observation
import os

/// Failures go to the unified log (Console.app, `log stream`) with the full error; the screen
/// shows a fixed message. The errors are this app's own types and decoding errors, so they carry
/// no personal data and can be logged as public.
let logger = Logger(subsystem: "io.github.kymanirjarrett.subspot", category: "forecasts")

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

    /// Forecasts the upcoming fixtures once; later calls (the view reappearing) do nothing.
    public func load() async {
        guard fixtures.isEmpty else { return }
        let snapshot = self.snapshot, model = self.model
        do {
            // Core ML runs off the main actor so the first screen stays responsive.
            let forecasts = try await Task.detached(priority: .userInitiated) {
                let upcoming = snapshot.upcoming.sorted { $0.kickoff < $1.kickoff }
                let rates = try model.checkedRates(for: upcoming.map { ($0.home, $0.away) })
                return try zip(upcoming, rates).map { fixture, rate in
                    let homeName = snapshot.name(of: fixture.home)
                    let awayName = snapshot.name(of: fixture.away)
                    return FixtureForecast(
                        kickoff: fixture.kickoff, home: fixture.home, away: fixture.away,
                        homeName: homeName, awayName: awayName, rates: rate,
                        forecast: try .poisson(homeTeam: homeName, awayTeam: awayName, rates: rate)
                    )
                }
            }.value
            guard !Task.isCancelled else { return }
            fixtures = forecasts
            errorMessage = nil
        } catch {
            logger.error("Fixture forecasts failed: \(String(describing: error), privacy: .public)")
            fixtures = []
            errorMessage = "The forecasts could not be calculated. Reinstalling the app may fix this."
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
    private let seed: UInt64?

    /// `seed` fixes the simulation for tests; by default each run draws a new one, so
    /// "Simulate again" gives a fresh sample rather than the same numbers.
    public init(
        snapshot: SeasonSnapshot, model: GoalRateProviding, simulations: Int = 20_000,
        seed: UInt64? = nil
    ) {
        self.snapshot = snapshot
        self.model = model
        self.simulations = simulations
        self.seed = seed
    }

    public func run() async {
        guard !isRunning else { return }
        isRunning = true
        defer { isRunning = false }
        let snapshot = self.snapshot, model = self.model, simulations = self.simulations
        let seed = self.seed ?? UInt64.random(in: .min ... .max)
        do {
            let odds = try await Task.detached(priority: .userInitiated) {
                let pairings = snapshot.remaining.map { ($0.home, $0.away) }
                let rates = try model.checkedRates(for: pairings)
                return try SeasonSimulator.simulate(
                    table: snapshot.table, fixtures: Array(zip(snapshot.remaining, rates)),
                    simulations: simulations, seed: seed
                )
            }.value
            // The detached work cannot be interrupted; drop its result if the view went away.
            guard !Task.isCancelled else { return }
            let points = Dictionary(uniqueKeysWithValues: snapshot.table.map { ($0.id, $0.points) })
            rows = odds
                .map { SeasonRow(team: $0.team, name: snapshot.name(of: $0.team),
                                 points: points[$0.team] ?? 0, odds: $0) }
                .sorted { $0.odds.meanPoints > $1.odds.meanPoints }
            errorMessage = nil
        } catch {
            logger.error("Season simulation failed: \(String(describing: error), privacy: .public)")
            rows = []
            errorMessage = "The season could not be simulated. Try again, or reinstall the app."
        }
    }
}
