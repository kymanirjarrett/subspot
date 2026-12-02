import SubspotKit
import SwiftUI

struct SeasonView: View {
    @State var model: SeasonViewModel
    let snapshot: SeasonSnapshot
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    /// Column width that grows with the user's text size.
    @ScaledMetric(relativeTo: .callout) private var column: CGFloat = 42

    var body: some View {
        NavigationStack {
            Group {
                if let message = model.errorMessage {
                    ContentUnavailableView("Simulation failed", systemImage: "exclamationmark.triangle",
                                           description: Text(message))
                } else if model.rows.isEmpty {
                    ProgressView("Simulating \(model.simulations.formatted()) seasons…")
                } else {
                    table
                }
            }
            .navigationTitle(snapshot.season)  // the tab already says Season; this fits large text
            .toolbar {
                Button("Simulate again") { Task { await model.run() } }
                    .disabled(model.isRunning)
            }
        }
        .task { await model.run() }
    }

    private var table: some View {
        List {
            Section {
                ForEach(Array(model.rows.enumerated()), id: \.element.id) { position, row in
                    SeasonRowView(position: position + 1, row: row)
                }
            } header: {
                // At accessibility text sizes each row labels its own numbers instead.
                if !dynamicTypeSize.isAccessibilitySize {
                    HStack {
                        Text("Team")
                        Spacer()
                        Group {
                            Text("Pts")
                            Text("Title")
                            Text("Top 4")
                            Text("Down")
                        }
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                        .frame(width: column, alignment: .trailing)
                    }
                }
            } footer: {
                Text("Ordered by expected final points. \(model.simulations.formatted()) simulated "
                     + "seasons on device, results as of \(snapshot.asOf).")
            }
        }
    }
}

private struct SeasonRowView: View {
    let position: Int
    let row: SeasonRow
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @ScaledMetric(relativeTo: .callout) private var column: CGFloat = 42
    @ScaledMetric(relativeTo: .callout) private var rank: CGFloat = 22

    var body: some View {
        Group {
            if dynamicTypeSize.isAccessibilitySize {
                // Four fixed columns cannot fit at these sizes: stack labelled values instead.
                VStack(alignment: .leading, spacing: 4) {
                    Text("\(position). \(row.name)").bold()
                    Text("\(row.points) pts")
                    // Words, not "Top 4": next to a number the digit reads as part of it.
                    HStack(spacing: 4) { Text("Title:"); odds(row.odds.title) }
                    HStack(spacing: 4) { Text("Top four:"); odds(row.odds.topFour) }
                    HStack(spacing: 4) { Text("Relegation:"); odds(row.odds.relegation) }
                }
            } else {
                HStack {
                    Text("\(position)").frame(width: rank, alignment: .leading)
                        .foregroundStyle(.secondary)
                    Text(row.name).lineLimit(1).minimumScaleFactor(0.8)
                    Spacer()
                    Group {
                        Text("\(row.points)")
                        odds(row.odds.title)
                        odds(row.odds.topFour)
                        odds(row.odds.relegation)
                    }
                    .frame(width: column, alignment: .trailing)
                }
            }
        }
        .font(.callout.monospacedDigit())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(
            "\(position). \(row.name), \(row.points) points. Title \(text(row.odds.title)), "
                + "top four \(text(row.odds.topFour)), relegation \(text(row.odds.relegation))."
        )
    }

    private func odds(_ p: Double) -> Text {
        Text(text(p)).foregroundStyle(p < 0.005 ? .secondary : .primary)
    }

    /// Whole percentages, but never round a real chance down to a flat 0% or up to 100%.
    private func text(_ p: Double) -> String {
        if p == 0 { return "0%" }
        if p < 0.005 { return "<1%" }
        if p == 1 { return "100%" }
        if p > 0.995 { return ">99%" }
        return p.formatted(.percent.precision(.fractionLength(0)))
    }
}
