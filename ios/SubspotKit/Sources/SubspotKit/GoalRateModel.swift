import CoreML
import Foundation

/// Anything that can turn pairings into expected goals. The view models depend on this, so tests
/// can stub it without a Core ML model.
public protocol GoalRateProviding: Sendable {
    func rates(for pairings: [(home: String, away: String)]) throws -> [GoalRates]
}

extension GoalRateProviding {
    /// `rates(for:)`, but throws unless there is exactly one result per pairing, so a short
    /// answer cannot silently drop fixtures when zipped back onto them.
    func checkedRates(for pairings: [(home: String, away: String)]) throws -> [GoalRates] {
        let rates = try rates(for: pairings)
        guard rates.count == pairings.count else { throw GoalRateError.invalidOutput }
        return rates
    }
}

public enum GoalRateError: Error, Equatable {
    /// The model lacks a metadata key the export writes (`teams` or `maxBatch`).
    case missingMetadata(String)
    case duplicateTeam(String)
    case unknownTeam(String)
    case invalidOutput
}

/// The PyTorch goal-rate model converted to Core ML (`python -m subspot_ml.export_coreml`).
/// Inputs are int32 team indices; the team order travels in the model's metadata.
public final class CoreMLGoalRates: GoalRateProviding, @unchecked Sendable {
    // MLModel.prediction is thread-safe, and nothing here mutates after init.
    private let model: MLModel
    public let teams: [String]
    private let index: [String: Int32]
    /// Largest batch the converted model accepts, from its metadata.
    let maxBatch: Int

    /// Loads a compiled model (`.mlmodelc`). Xcode compiles a bundled `.mlpackage` at build time.
    public init(compiledModelURL: URL) throws {
        model = try MLModel(contentsOf: compiledModelURL)
        let metadata = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        guard let json = metadata?["teams"]?.data(using: .utf8) else {
            throw GoalRateError.missingMetadata("teams")
        }
        guard let maxBatch = metadata?["maxBatch"].flatMap(Int.init), maxBatch > 0 else {
            throw GoalRateError.missingMetadata("maxBatch")
        }
        self.maxBatch = maxBatch
        let teams = try JSONDecoder().decode([String].self, from: json)
        var index: [String: Int32] = [:]
        for (i, team) in teams.enumerated() {
            guard index.updateValue(Int32(i), forKey: team) == nil else {
                throw GoalRateError.duplicateTeam(team)
            }
        }
        self.teams = teams
        self.index = index
    }

    public func rates(for pairings: [(home: String, away: String)]) throws -> [GoalRates] {
        var result: [GoalRates] = []
        result.reserveCapacity(pairings.count)
        for start in stride(from: 0, to: pairings.count, by: maxBatch) {
            let batch = pairings[start..<min(start + maxBatch, pairings.count)]
            result += try predict(Array(batch))
        }
        return result
    }

    private func predict(_ batch: [(home: String, away: String)]) throws -> [GoalRates] {
        let n = NSNumber(value: batch.count)
        let home = try MLMultiArray(shape: [n], dataType: .int32)
        let away = try MLMultiArray(shape: [n], dataType: .int32)
        for (i, pairing) in batch.enumerated() {
            guard let h = index[pairing.home] else { throw GoalRateError.unknownTeam(pairing.home) }
            guard let a = index[pairing.away] else { throw GoalRateError.unknownTeam(pairing.away) }
            home[i] = NSNumber(value: h)
            away[i] = NSNumber(value: a)
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["home": home, "away": away])
        guard let rates = try model.prediction(from: input).featureValue(for: "rates")?.multiArrayValue,
              rates.count == batch.count * 2 else {
            throw GoalRateError.invalidOutput
        }
        return (0..<batch.count).map {
            GoalRates(home: rates[[$0, 0] as [NSNumber]].doubleValue,
                      away: rates[[$0, 1] as [NSNumber]].doubleValue)
        }
    }
}
