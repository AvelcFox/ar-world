import ARKit
import CoreMotion
import SceneKit
import SwiftUI
import UIKit

/// SwiftUI wrapper around `ARSCNView` streaming ARKit poses + CoreMotion IMU
/// into the universal Rust `WorldCoreBridge` and rendering live toggleable 3D overlays.
struct ARWorldView: UIViewRepresentable {
    @ObservedObject var settings: WorldSettings
    @ObservedObject var telemetry: WorldTelemetry
    let controller: ARWorldController

    func makeCoordinator() -> Coordinator {
        Coordinator(settings: settings, telemetry: telemetry, controller: controller)
    }

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.delegate = context.coordinator
        view.session.delegate = context.coordinator
        view.automaticallyUpdatesLighting = true
        view.scene = SCNScene()

        let root = view.scene.rootNode
        root.addChildNode(context.coordinator.surfacesNode)
        root.addChildNode(context.coordinator.wallsNode)
        root.addChildNode(context.coordinator.breadcrumbsNode)
        root.addChildNode(context.coordinator.dynamicNode)
        root.addChildNode(context.coordinator.cursorNode)
        root.addChildNode(context.coordinator.arkitPlanesNode)

        context.coordinator.arView = view
        controller.coordinator = context.coordinator
        context.coordinator.startSession()
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        let c = context.coordinator
        c.surfacesNode.isHidden = !settings.showSurfaces
        c.wallsNode.isHidden = !settings.showWalls
        c.breadcrumbsNode.isHidden = !settings.showBreadcrumbs
        c.dynamicNode.isHidden = !settings.showDynamicObstacles
        c.cursorNode.isHidden = !settings.showSafeStepCursor
        c.arkitPlanesNode.isHidden = !settings.showARKitPlanes
    }

    final class Coordinator: NSObject, ARSCNViewDelegate, ARSessionDelegate {
        let settings: WorldSettings
        let telemetry: WorldTelemetry
        let controller: ARWorldController

        weak var arView: ARSCNView?
        private var bridge: WorldCoreBridge
        private let recorder = SessionRecorder()
        private let motionManager = CMMotionManager()
        private let motionQueue = OperationQueue()

        let surfacesNode = SCNNode()
        let wallsNode = SCNNode()
        let breadcrumbsNode = SCNNode()
        let dynamicNode = SCNNode()
        let cursorNode = SCNNode()
        let arkitPlanesNode = SCNNode()

        private var lastOverlayUpdate: TimeInterval = 0
        private var frameCounter = 0
        private var lastFpsTick: TimeInterval = 0
        private var cursorSphere: SCNNode?

        init(settings: WorldSettings, telemetry: WorldTelemetry, controller: ARWorldController) {
            self.settings = settings
            self.telemetry = telemetry
            self.controller = controller
            self.bridge = WorldCoreBridge(config: settings.toCoreConfig())
            super.init()
            setupCursorNode()
        }

        private func setupCursorNode() {
            let sphere = SCNSphere(radius: 0.08)
            sphere.firstMaterial?.diffuse.contents = UIColor.systemGreen
            sphere.firstMaterial?.lightingModel = .constant
            let node = SCNNode(geometry: sphere)
            cursorNode.addChildNode(node)
            cursorSphere = node
        }

        func startSession() {
            guard let arView else { return }
            let config = ARWorldTrackingConfiguration()
            config.planeDetection = [.horizontal, .vertical]
            config.worldAlignment = .gravity
            if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
                config.frameSemantics.insert(.sceneDepth)
            }
            arView.session.run(config, options: [.resetTracking, .removeExistingAnchors])

            motionManager.deviceMotionUpdateInterval = 0.01 // 100 Hz
            if motionManager.isDeviceMotionAvailable {
                motionManager.startDeviceMotionUpdates(to: motionQueue) { [weak self] motion, _ in
                    guard let self, let m = motion else { return }
                    let g = Float(9.80665)
                    // CoreMotion gravity points DOWN (-1 on Y when upright).
                    // Specific force expected by ImuPredictor is (a - g), which equals +9.81 on Y when stationary.
                    let accel = SIMD3<Float>(
                        Float(m.userAcceleration.x - m.gravity.x) * g,
                        Float(m.userAcceleration.y - m.gravity.y) * g,
                        Float(m.userAcceleration.z - m.gravity.z) * g
                    )
                    let gyro = SIMD3<Float>(
                        Float(m.rotationRate.x),
                        Float(m.rotationRate.y),
                        Float(m.rotationRate.z)
                    )
                    self.bridge.pushIMU(accel: accel, gyro: gyro, timestamp: m.timestamp)
                    self.recorder.recordIMU(accel: accel, gyro: gyro, timestamp: m.timestamp)
                }
            }
        }

        func resetEngineAndSession() {
            bridge.reset(with: settings.toCoreConfig())
            clearOverlayNodes()
            startSession()
        }

        func toggleRecording() {
            if recorder.isRecording {
                let url = recorder.stop()
                DispatchQueue.main.async {
                    self.telemetry.isRecording = false
                    self.telemetry.lastSessionPath = url?.lastPathComponent ?? ""
                }
            } else {
                let url = recorder.start()
                DispatchQueue.main.async {
                    self.telemetry.isRecording = (url != nil)
                    self.telemetry.recordedFrames = 0
                    self.telemetry.lastSessionPath = url?.lastPathComponent ?? ""
                }
            }
        }

        private func clearOverlayNodes() {
            [surfacesNode, wallsNode, breadcrumbsNode, dynamicNode, arkitPlanesNode].forEach { container in
                container.childNodes.forEach { $0.removeFromParentNode() }
            }
        }

        // MARK: - ARSessionDelegate

        func session(_ session: ARSession, didUpdate frame: ARFrame) {
            let t = frame.timestamp
            let transform = frame.camera.transform
            let pos = SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
            let rot = simd_quatf(transform)

            let k = frame.camera.intrinsics
            let res = frame.camera.imageResolution
            let intrinsics = CameraIntrinsics(
                fx: k.columns.0.x,
                fy: k.columns.1.y,
                cx: k.columns.2.x,
                cy: k.columns.2.y,
                width: UInt32(res.width),
                height: UInt32(res.height)
            )

            bridge.pushPose(position: pos, rotation: rot, timestamp: t)
            bridge.pushFrame(intrinsics: intrinsics, timestamp: t)

            if recorder.isRecording {
                recorder.recordPose(position: pos, rotation: rot, timestamp: t)
                recorder.recordFrame(intrinsics: intrinsics, pixelBuffer: frame.capturedImage, timestamp: t)
            }

            // FPS counter
            frameCounter += 1
            if lastFpsTick == 0 { lastFpsTick = t }
            let elapsed = t - lastFpsTick
            let computedFps: Int? = elapsed >= 0.5 ? Int(Double(frameCounter) / elapsed) : nil
            if computedFps != nil {
                frameCounter = 0
                lastFpsTick = t
            }

            // Refresh 3D overlays at ~8 Hz to keep UI fluid and battery cool.
            if (t - lastOverlayUpdate) >= 0.12 {
                lastOverlayUpdate = t
                let forward = -SIMD3<Float>(transform.columns.2.x, 0, transform.columns.2.z)
                let fwdNorm = simd_length(forward) > 1e-3 ? simd_normalize(forward) : SIMD3<Float>(0, 0, -1)
                let curFoot = SIMD3<Float>(pos.x, pos.y - Float(settings.eyeHeightM), pos.z)
                let targetFoot = curFoot + fwdNorm * 1.4

                let step = bridge.resolveStep(
                    from: curFoot,
                    to: targetFoot,
                    maxStepUp: Float(settings.maxStepUpM),
                    agentRadius: Float(settings.agentRadiusM)
                )
                let stats = bridge.getMapStats()
                let dynObs = bridge.getDynamicObstacles()
                let breadcrumbs = bridge.getBreadcrumbs()

                DispatchQueue.main.async {
                    if let fps = computedFps { self.telemetry.fps = fps }
                    self.telemetry.floorCells = stats.floor_cells
                    self.telemetry.multiLayerCells = stats.multi_layer_cells
                    self.telemetry.wallCells = stats.wall_cells
                    self.telemetry.dynamicCount = dynObs.count
                    self.telemetry.breadcrumbCount = breadcrumbs.count
                    self.telemetry.lastStepStatus = Self.label(for: step.status)
                    self.telemetry.lastFloorY = step.resolved_pos.1
                    self.telemetry.recordedFrames = self.recorder.frameCount

                    self.updateOverlays(
                        center: pos,
                        step: step,
                        dynamicObstacles: dynObs,
                        breadcrumbs: breadcrumbs
                    )
                }
            }
        }

        // MARK: - ARSCNViewDelegate (optional raw ARKit plane overlay)

        func renderer(_ renderer: SCNSceneRenderer, didAdd node: SCNNode, for anchor: ARAnchor) {
            guard let planeAnchor = anchor as? ARPlaneAnchor else { return }
            let plane = SCNPlane(
                width: CGFloat(planeAnchor.planeExtent.width),
                height: CGFloat(planeAnchor.planeExtent.height)
            )
            plane.firstMaterial?.diffuse.contents = UIColor.systemTeal.withAlphaComponent(0.20)
            plane.firstMaterial?.isDoubleSided = true
            let planeNode = SCNNode(geometry: plane)
            planeNode.eulerAngles.x = -.pi / 2
            planeNode.position = SCNVector3(planeAnchor.center.x, 0, planeAnchor.center.z)
            let wrapper = SCNNode()
            wrapper.simdTransform = planeAnchor.transform
            wrapper.name = anchor.identifier.uuidString
            wrapper.addChildNode(planeNode)
            arkitPlanesNode.addChildNode(wrapper)
        }

        func renderer(_ renderer: SCNSceneRenderer, didUpdate node: SCNNode, for anchor: ARAnchor) {
            guard let planeAnchor = anchor as? ARPlaneAnchor,
                  let wrapper = arkitPlanesNode.childNode(withName: anchor.identifier.uuidString, recursively: false),
                  let planeNode = wrapper.childNodes.first,
                  let plane = planeNode.geometry as? SCNPlane else { return }
            wrapper.simdTransform = planeAnchor.transform
            plane.width = CGFloat(planeAnchor.planeExtent.width)
            plane.height = CGFloat(planeAnchor.planeExtent.height)
            planeNode.position = SCNVector3(planeAnchor.center.x, 0, planeAnchor.center.z)
        }

        // MARK: - 3D Overlay Rendering

        private func updateOverlays(
            center: SIMD3<Float>,
            step: StepResolution,
            dynamicObstacles: [DynamicObstacle],
            breadcrumbs: [Breadcrumb]
        ) {
            let opacity = CGFloat(settings.overlayOpacity)

            if settings.showSafeStepCursor, let cursor = cursorSphere {
                cursor.position = SCNVector3(step.resolved_pos.0, step.resolved_pos.1 + 0.08, step.resolved_pos.2)
                cursor.geometry?.firstMaterial?.diffuse.contents = Self.color(for: step.status).withAlphaComponent(0.9)
            }

            if settings.showSurfaces {
                surfacesNode.childNodes.forEach { $0.removeFromParentNode() }
                let radius = Float(settings.renderRadiusM)
                let sampleStep: Float = 0.4
                let tileGeo = SCNPlane(width: CGFloat(sampleStep * 0.85), height: CGFloat(sampleStep * 0.85))
                var x = -radius
                while x <= radius {
                    var z = -radius
                    while z <= radius {
                        let wx = center.x + x
                        let wz = center.z + z
                        let layers = bridge.getLayers(x: wx, z: wz)
                        for (idx, layer) in layers.enumerated() where layer.confidence >= Float(settings.minFloorConfidence) {
                            let geo = tileGeo.copy() as! SCNPlane
                            let mat = SCNMaterial()
                            mat.lightingModel = .constant
                            mat.isDoubleSided = true
                            mat.diffuse.contents = Self.color(for: layer.surface, layerIndex: idx)
                                .withAlphaComponent(opacity)
                            geo.materials = [mat]
                            let tile = SCNNode(geometry: geo)
                            tile.eulerAngles.x = -.pi / 2
                            tile.position = SCNVector3(wx, layer.height_m + 0.01, wz)
                            surfacesNode.addChildNode(tile)
                        }
                        z += sampleStep
                    }
                    x += sampleStep
                }
            }

            if settings.showWalls {
                wallsNode.childNodes.forEach { $0.removeFromParentNode() }
                let radius = Float(settings.renderRadiusM)
                let sampleStep: Float = 0.5
                var x = -radius
                while x <= radius {
                    var z = -radius
                    while z <= radius {
                        let wx = center.x + x
                        let wz = center.z + z
                        let d = bridge.queryWallDistance(x: wx, z: wz)
                        if d < 0.15 {
                            let box = SCNBox(width: 0.15, height: 1.4, length: 0.15, chamferRadius: 0.01)
                            box.firstMaterial?.diffuse.contents = UIColor.systemOrange.withAlphaComponent(opacity)
                            box.firstMaterial?.lightingModel = .constant
                            let node = SCNNode(geometry: box)
                            node.position = SCNVector3(wx, center.y - Float(settings.eyeHeightM) + 0.7, wz)
                            wallsNode.addChildNode(node)
                        }
                        z += sampleStep
                    }
                    x += sampleStep
                }
            }

            if settings.showDynamicObstacles {
                dynamicNode.childNodes.forEach { $0.removeFromParentNode() }
                for obs in dynamicObstacles {
                    let cyl = SCNCylinder(radius: CGFloat(obs.radius_m), height: CGFloat(obs.height_m))
                    cyl.firstMaterial?.diffuse.contents = UIColor.systemRed.withAlphaComponent(opacity)
                    cyl.firstMaterial?.lightingModel = .constant
                    let node = SCNNode(geometry: cyl)
                    node.position = SCNVector3(obs.pos.0, obs.pos.1 + obs.height_m * 0.5, obs.pos.2)
                    dynamicNode.addChildNode(node)
                }
            }

            if settings.showBreadcrumbs {
                breadcrumbsNode.childNodes.forEach { $0.removeFromParentNode() }
                let dotGeo = SCNSphere(radius: 0.045)
                dotGeo.firstMaterial?.diffuse.contents = UIColor.systemPurple.withAlphaComponent(0.9)
                dotGeo.firstMaterial?.lightingModel = .constant
                for bc in breadcrumbs.suffix(80) {
                    let dot = SCNNode(geometry: dotGeo)
                    dot.position = SCNVector3(bc.pos.0, bc.pos.1 + 0.05, bc.pos.2)
                    breadcrumbsNode.addChildNode(dot)
                }
            }
        }

        private static func color(for surface: SurfaceType, layerIndex: Int) -> UIColor {
            if layerIndex > 0 {
                return .systemCyan
            }
            switch surface {
            case SURFACE_FLOOR: return .systemGreen
            case SURFACE_CURB: return .systemYellow
            case SURFACE_STAIRS: return .systemOrange
            case SURFACE_RAMP: return .systemBlue
            case SURFACE_WALL: return .systemRed
            case SURFACE_OBSTACLE: return .systemPink
            default: return .gray
            }
        }

        private static func color(for status: StepStatus) -> UIColor {
            switch status {
            case STEP_ALLOWED: return .systemGreen
            case STEP_BLOCKED_WALL: return .systemOrange
            case STEP_BLOCKED_DYNAMIC: return .systemRed
            case STEP_BLOCKED_STEEP: return .systemYellow
            default: return .gray
            }
        }

        private static func label(for status: StepStatus) -> String {
            switch status {
            case STEP_ALLOWED: return "Allowed"
            case STEP_BLOCKED_WALL: return "Wall"
            case STEP_BLOCKED_DYNAMIC: return "Dynamic"
            case STEP_BLOCKED_STEEP: return "Steep"
            default: return "Unknown"
            }
        }
    }
}

/// Thin command bridge so SwiftUI buttons can trigger actions on the AR coordinator.
final class ARWorldController {
    weak var coordinator: ARWorldView.Coordinator?

    func reset() {
        coordinator?.resetEngineAndSession()
    }

    func toggleRecording() {
        coordinator?.toggleRecording()
    }
}
