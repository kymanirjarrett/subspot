import os
import SubspotKit
import SwiftUI

@main
struct SubspotApp: App {
    private let loaded: Result<AppData, Error> = {
        let result = Result { try AppData.load() }
        if case .failure(let error) = result {
            Logger(subsystem: "io.github.kymanirjarrett.subspot", category: "launch")
                .fault("Bundled data failed to load: \(String(describing: error), privacy: .public)")
        }
        return result
    }()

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
            case .failure:
                ContentUnavailableView(
                    "Forecasts unavailable", systemImage: "exclamationmark.triangle",
                    description: Text("The app's bundled data could not be loaded. Reinstall the app.")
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
