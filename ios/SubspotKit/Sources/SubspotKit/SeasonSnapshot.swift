import Foundation

/// The bundled `season.json` written by `python -m subspot_ml.snapshot`.
public struct SeasonSnapshot: Decodable, Sendable {
    public struct Standing: Decodable, Equatable, Sendable {
        public let id: String
        public let name: String
        public let played: Int
        public let points: Int
        public let goalsFor: Int
        public let goalsAgainst: Int
    }

    public struct Pairing: Decodable, Equatable, Sendable {
        public let home: String
        public let away: String
    }

    public struct Upcoming: Decodable, Equatable, Sendable {
        public let kickoff: Date
        public let home: String
        public let away: String
    }

    public let asOf: String
    public let season: String
    public let table: [Standing]
    public let remaining: [Pairing]
    public let upcoming: [Upcoming]

    /// Display name for a team id, falling back to the id itself.
    public func name(of id: String) -> String {
        table.first { $0.id == id }?.name ?? id
    }

    public static func decode(from data: Data) throws -> SeasonSnapshot {
        let decoder = JSONDecoder()
        // Kickoffs are written as local UK times without an offset, e.g. 2026-12-02T19:30:00.
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(identifier: "Europe/London")
        formatter.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        decoder.dateDecodingStrategy = .formatted(formatter)
        return try decoder.decode(SeasonSnapshot.self, from: data)
    }
}
