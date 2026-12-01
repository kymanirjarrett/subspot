import SubspotKit
import SwiftUI

struct SeasonView: View {
    @State var model: SeasonViewModel
    let snapshot: SeasonSnapshot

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
            .navigationTitle("Season \(snapshot.season)")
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
                    .frame(width: 42, alignment: .trailing)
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

    var body: some View {
        HStack {
            Text("\(position)").frame(width: 22, alignment: .leading).foregroundStyle(.secondary)
            Text(row.name).lineLimit(1).minimumScaleFactor(0.8)
            Spacer()
            Group {
                Text("\(row.points)")
                odds(row.odds.title)
                odds(row.odds.topFour)
                odds(row.odds.relegation)
            }
            .frame(width: 42, alignment: .trailing)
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
