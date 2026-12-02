import CoreML
import XCTest
@testable import SubspotKit

/// Runs the model the app actually ships, compiled on the fly the way Xcode does at build time.
final class GoalRateModelTests: XCTestCase {
    static let packageURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // SubspotKitTests
        .deletingLastPathComponent()  // Tests
        .deletingLastPathComponent()  // SubspotKit
        .deletingLastPathComponent()  // ios
        .appendingPathComponent("Subspot/Resources/GoalRates.mlpackage")

    private func loadModel() async throws -> CoreMLGoalRates {
        let compiled = try await MLModel.compileModel(at: Self.packageURL)
        return try CoreMLGoalRates(compiledModelURL: compiled)
    }

    func testPredictsPlausibleRatesForKnownTeams() async throws {
        let model = try await loadModel()
        XCTAssertTrue(model.teams.contains("arsenal"))
        let rates = try model.rates(for: [("arsenal", "chelsea"), ("chelsea", "arsenal")])
        XCTAssertEqual(rates.count, 2)
        for r in rates {
            XCTAssert((0.2...4.0).contains(r.home), "home rate \(r.home)")
            XCTAssert((0.2...4.0).contains(r.away), "away rate \(r.away)")
        }
        // Home advantage: Arsenal at home should outscore Arsenal away against the same side.
        XCTAssertGreaterThan(rates[0].home, rates[1].away)
    }

    func testBatchesLargerThanTheModelLimit() async throws {
        let model = try await loadModel()
        let pairings = Array(repeating: (home: "arsenal", away: "chelsea"), count: model.maxBatch + 5)
        XCTAssertEqual(model.maxBatch, 400)  // read from the bundled model's metadata
        let rates = try model.rates(for: pairings)
        XCTAssertEqual(rates.count, pairings.count)
        XCTAssertEqual(rates.first, rates.last)
    }

    func testUnknownTeamThrows() async throws {
        let model = try await loadModel()
        XCTAssertThrowsError(try model.rates(for: [("arsenal", "real_madrid")])) {
            XCTAssertEqual($0 as? GoalRateError, .unknownTeam("real_madrid"))
        }
        XCTAssertThrowsError(try model.rates(for: [("real_madrid", "arsenal")])) {
            XCTAssertEqual($0 as? GoalRateError, .unknownTeam("real_madrid"))
        }
    }
}
