import SubspotKit
import SwiftUI

@main
struct SubspotApp: App {
    private let loaded = Result { try AppData.load() }

    var body: some Scene {
        WindowGroup {
            switch loaded {
            case .success(let data):
                TabView {
                    FixturesView(model: FixturesViewModel(snapshot: data.snapshot, model: data.model))
                        .tabItem { Label("Fixtures", systemImage: "sportscourt") }
                    SeasonView(model: SeasonViewModel(snapshot: data.snapshot, model: data.model),
                               snapshot: data.snapshot)
                        .tabItem { Label("Season", systemImage: "list.number") }
                }
            case .failure(let error):
                ContentUnavailableView(
                    "Forecasts unavailable", systemImage: "exclamationmark.triangle",
                    description: Text(String(describing: error))
                )
            }
        }
    }
}

/// The bundled season snapshot and the compiled Core ML model (Xcode compiles the .mlpackage).
struct AppData {
    let snapshot: SeasonSnapshot
    let model: CoreMLGoalRates

    enum LoadError: Error { case missingResource(String) }

    static func load(bundle: Bundle = .main) throws -> AppData {
        guard let json = bundle.url(forResource: "season", withExtension: "json") else {
            throw LoadError.missingResource("season.json")
        }
        guard let model = bundle.url(forResource: "GoalRates", withExtension: "mlmodelc") else {
            throw LoadError.missingResource("GoalRates.mlmodelc")
        }
        return AppData(
            snapshot: try SeasonSnapshot.decode(from: Data(contentsOf: json)),
            model: try CoreMLGoalRates(compiledModelURL: model)
        )
    }
}
