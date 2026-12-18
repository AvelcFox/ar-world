import Combine
import Foundation
import SwiftUI

/// Persistent user settings for the AR World Core iPhone test client.
final class WorldSettings: ObservableObject {
    // MARK: - Overlay toggles
    @AppStorage("showSurfaces") var showSurfaces: Bool = true
    @AppStorage("showWalls") var showWalls: Bool = true
    @AppStorage("showBreadcrumbs") var showBreadcrumbs: Bool = true
    @AppStorage("showDynamicObstacles") var showDynamicObstacles: Bool = true
    @AppStorage("showSafeStepCursor") var showSafeStepCursor: Bool = true
    @AppStorage("showARKitPlanes") var showARKitPlanes: Bool = false
    @AppStorage("showStatsHUD") var showStatsHUD: Bool = true
    @AppStorage("overlayOpacity") var overlayOpacity: Double = 0.55

    // MARK: - Core engine config (applied on engine reset)
    @AppStorage("mapSizeM") var mapSizeM: Double = 12.0
    @AppStorage("cellResolutionM") var cellResolutionM: Double = 0.10
    @AppStorage("minFloorConfidence") var minFloorConfidence: Double = 0.35
    @AppStorage("eyeHeightM") var eyeHeightM: Double = 1.55
    @AppStorage("perceptionIntervalMs") var perceptionIntervalMs: Double = 80.0

    // MARK: - Safe-step avatar constraints
    @AppStorage("maxStepUpM") var maxStepUpM: Double = 0.30
    @AppStorage("agentRadiusM") var agentRadiusM: Double = 0.25

    // MARK: - Surface sampling radius around user (meters)
    @AppStorage("renderRadiusM") var renderRadiusM: Double = 3.5

    func toCoreConfig() -> WorldConfig {
        WorldConfig(
            map_size_m: Float(mapSizeM),
            cell_resolution_m: Float(cellResolutionM),
            min_floor_confidence: Float(minFloorConfidence),
            eye_height_m: Float(eyeHeightM),
            perception_interval_s: perceptionIntervalMs / 1000.0
        )
    }

    func resetDefaults() {
        showSurfaces = true
        showWalls = true
        showBreadcrumbs = true
        showDynamicObstacles = true
        showSafeStepCursor = true
        showARKitPlanes = false
        showStatsHUD = true
        overlayOpacity = 0.55
        mapSizeM = 12.0
        cellResolutionM = 0.10
        minFloorConfidence = 0.35
        eyeHeightM = 1.55
        perceptionIntervalMs = 80.0
        maxStepUpM = 0.30
        agentRadiusM = 0.25
        renderRadiusM = 3.5
    }
}

/// Live telemetry shown in the top HUD pill.
final class WorldTelemetry: ObservableObject {
    @Published var fps: Int = 0
    @Published var floorCells: UInt32 = 0
    @Published var multiLayerCells: UInt32 = 0
    @Published var wallCells: UInt32 = 0
    @Published var dynamicCount: Int = 0
    @Published var breadcrumbCount: Int = 0
    @Published var lastStepStatus: String = "Allowed"
    @Published var lastFloorY: Float = 0.0
    @Published var isRecording: Bool = false
    @Published var recordedFrames: Int = 0
    @Published var lastSessionPath: String = ""
}
