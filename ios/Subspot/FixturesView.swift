import SubspotKit
import SwiftUI

struct FixturesView: View {
    @State var model: FixturesViewModel

    var body: some View {
        NavigationStack {
            Group {
                if let message = model.errorMessage {
                    ContentUnavailableView("No forecasts", systemImage: "exclamationmark.triangle",
                                           description: Text(message))
                } else if model.fixtures.isEmpty {
                    ContentUnavailableView("No upcoming fixtures", systemImage: "calendar")
                } else {
                    List(model.fixtures) { FixtureRow(fixture: $0) }
                }
            }
            .navigationTitle("Upcoming")
        }
        .task { await model.load() }
    }
}

private struct FixtureRow: View {
    let fixture: FixtureForecast

    var body: some View {
        let f = fixture.forecast
        VStack(alignment: .leading, spacing: 8) {
            Text(fixture.kickoff, format: .dateTime.weekday().day().month().hour().minute())
                .font(.caption)
                .foregroundStyle(.secondary)
            HStack {
                Text(fixture.homeName).bold()
                Spacer()
                Text(fixture.awayName).bold()
            }
            ProbabilityBar(home: f.homeWin, draw: f.draw, away: f.awayWin)
            HStack {
                Text(f.homeWin, format: .percent.precision(.fractionLength(0)))
                Spacer()
                Text("Draw \(f.draw, format: .percent.precision(.fractionLength(0)))")
                Spacer()
                Text(f.awayWin, format: .percent.precision(.fractionLength(0)))
            }
            .font(.caption.monospacedDigit())
        }
        .padding(.vertical, 4)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(
            "\(fixture.homeName) against \(fixture.awayName). "
                + "\(fixture.homeName) win \(percent(f.homeWin)), draw \(percent(f.draw)), "
                + "\(fixture.awayName) win \(percent(f.awayWin))."
        )
    }

    private func percent(_ p: Double) -> String {
        p.formatted(.percent.precision(.fractionLength(0)))
    }
}

/// Win, draw and loss as one bar split in proportion.
private struct ProbabilityBar: View {
    let home: Double
    let draw: Double
    let away: Double

    var body: some View {
        GeometryReader { geo in
            // The two 2pt gaps come out of the width first, so the segments stay in proportion.
            let width = max(0, geo.size.width - 4)
            HStack(spacing: 2) {
                Rectangle().fill(.blue).frame(width: width * home)
                Rectangle().fill(.gray.opacity(0.5)).frame(width: width * draw)
                Rectangle().fill(.orange).frame(width: width * away)
            }
        }
        .frame(height: 8)
        .clipShape(Capsule())
    }
}
