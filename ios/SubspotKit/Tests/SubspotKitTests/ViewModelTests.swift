import XCTest
@testable import SubspotKit

/// Gives the home side a fixed edge, so tests know the answer without a Core ML model.
private struct StubRates: GoalRateProviding {
    func rates(for pairings: [(home: String, away: String)]) throws -> [GoalRates] {
        pairings.map { $0.home == "a" ? GoalRates(home: 2.5, away: 0.5) : GoalRates(home: 1.3, away: 1.1) }
    }
}

private struct FailingRates: GoalRateProviding {
    func rates(for pairings: [(home: String, away: String)]) throws -> [GoalRates] {
        throw GoalRateError.unknownTeam("x")
    }
}

/// Answers one pairing short, as a broken model might.
private struct ShortRates: GoalRateProviding {
    func rates(for pairings: [(home: String, away: String)]) throws -> [GoalRates] {
        Array(try StubRates().rates(for: pairings).dropLast())
    }
}

/// Slow, and counts its calls, so a test can overlap two runs and see how many reached the model.
private final class CountingRates: GoalRateProviding, @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var calls: Int { lock.withLock { count } }

    func rates(for pairings: [(home: String, away: String)]) throws -> [GoalRates] {
        lock.withLock { count += 1 }
        Thread.sleep(forTimeInterval: 0.2)
        return try StubRates().rates(for: pairings)
    }
}

private let json = """
{
  "asOf": "2026-11-29", "season": "2026-27",
  "table": [
    {"id": "a", "name": "Alpha", "played": 2, "points": 6, "goalsFor": 4, "goalsAgainst": 1},
    {"id": "b", "name": "Bravo", "played": 2, "points": 3, "goalsFor": 2, "goalsAgainst": 2},
    {"id": "c", "name": "Charlie", "played": 2, "points": 1, "goalsFor": 1, "goalsAgainst": 2},
    {"id": "d", "name": "Delta", "played": 2, "points": 1, "goalsFor": 1, "goalsAgainst": 3}
  ],
  "remaining": [{"home": "a", "away": "b"}, {"home": "c", "away": "d"}, {"home": "b", "away": "a"}],
  "upcoming": [
    {"kickoff": "2026-12-02T19:30:00", "home": "c", "away": "d"},
    {"kickoff": "2026-12-01T20:00:00", "home": "a", "away": "b"}
  ]
}
"""

@MainActor
final class ViewModelTests: XCTestCase {
    private func snapshot() throws -> SeasonSnapshot {
        try SeasonSnapshot.decode(from: Data(json.utf8))
    }

    func testFixturesAreForecastInKickoffOrderWithDisplayNames() async throws {
        let vm = FixturesViewModel(snapshot: try snapshot(), model: StubRates())
        await vm.load()
        XCTAssertNil(vm.errorMessage)
        XCTAssertEqual(vm.fixtures.map(\.homeName), ["Alpha", "Charlie"])
        let favourite = vm.fixtures[0].forecast
        XCTAssertEqual(favourite.homeWin + favourite.draw + favourite.awayWin, 1.0, accuracy: 1e-9)
        XCTAssertGreaterThan(favourite.homeWin, max(favourite.draw, favourite.awayWin))
    }

    func testFixturesReportModelFailure() async throws {
        let vm = FixturesViewModel(snapshot: try snapshot(), model: FailingRates())
        await vm.load()
        XCTAssertTrue(vm.fixtures.isEmpty)
        XCTAssertNotNil(vm.errorMessage)
    }

    func testShortModelAnswerIsAnErrorNotAPartialList() async throws {
        let fixtures = FixturesViewModel(snapshot: try snapshot(), model: ShortRates())
        await fixtures.load()
        XCTAssertTrue(fixtures.fixtures.isEmpty)
        XCTAssertNotNil(fixtures.errorMessage)
        let season = SeasonViewModel(snapshot: try snapshot(), model: ShortRates(), simulations: 100)
        await season.run()
        XCTAssertTrue(season.rows.isEmpty)
        XCTAssertNotNil(season.errorMessage)
    }

    func testSimulateAgainDrawsAFreshSampleUnlessSeeded() async throws {
        func odds(seed: UInt64?) async throws -> [[Double]] {
            let vm = SeasonViewModel(snapshot: try snapshot(), model: StubRates(),
                                     simulations: 5_000, seed: seed)
            await vm.run()
            let first = vm.rows.map(\.odds.meanPoints)
            await vm.run()
            return [first, vm.rows.map(\.odds.meanPoints)]
        }
        let seeded = try await odds(seed: 3)
        XCTAssertEqual(seeded[0], seeded[1])
        let fresh = try await odds(seed: nil)
        XCTAssertNotEqual(fresh[0], fresh[1])
    }

    func testSecondRunWhileRunningIsIgnored() async throws {
        let model = CountingRates()
        let vm = SeasonViewModel(snapshot: try snapshot(), model: model, simulations: 100, seed: 1)
        async let first: Void = vm.run()
        async let second: Void = vm.run()
        _ = await (first, second)
        XCTAssertEqual(model.calls, 1)
        XCTAssertFalse(vm.isRunning)
        XCTAssertEqual(vm.rows.count, 4)
    }

    func testSeasonRowsAreSortedAndOddsAreConsistent() async throws {
        let vm = SeasonViewModel(snapshot: try snapshot(), model: StubRates(), simulations: 5_000)
        await vm.run()
        XCTAssertNil(vm.errorMessage)
        XCTAssertFalse(vm.isRunning)
        XCTAssertEqual(vm.rows.count, 4)
        XCTAssertEqual(vm.rows.first?.name, "Alpha")
        let means = vm.rows.map(\.odds.meanPoints)
        XCTAssertEqual(means, means.sorted(by: >))
        XCTAssertEqual(vm.rows.map(\.odds.title).reduce(0, +), 1.0, accuracy: 1e-9)
    }

    func testBundledSnapshotDecodes() throws {
        let url = GoalRateModelTests.packageURL.deletingLastPathComponent()
            .appendingPathComponent("season.json")
        let real = try SeasonSnapshot.decode(from: Data(contentsOf: url))
        XCTAssertEqual(real.table.count, 20)
        let played = real.table.map(\.played).reduce(0, +) / 2
        XCTAssertEqual(played + real.remaining.count, 380)
    }
}
