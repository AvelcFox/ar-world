import Foundation
import simd

/// Thread-safe Swift wrapper around the universal Rust C ABI (`world_core.h`).
/// The lock also protects handle destruction/recreation while sensor callbacks are in flight.
final class WorldCoreBridge {
    private var handle: OpaquePointer?
    private let handleLock = NSLock()

    init(config: WorldConfig? = nil) {
        if let cfg = config {
            self.handle = world_create_with_config(cfg)
        } else {
            self.handle = world_create_default()
        }
    }

    deinit {
        handleLock.lock()
        if let h = handle { world_destroy(h) }
        handle = nil
        handleLock.unlock()
    }

    private func withHandle<T>(_ fallback: T, _ body: (OpaquePointer) -> T) -> T {
        handleLock.lock()
        defer { handleLock.unlock() }
        guard let h = handle else { return fallback }
        return body(h)
    }

    func reset(with config: WorldConfig) {
        handleLock.lock()
        if let h = handle { world_destroy(h) }
        handle = world_create_with_config(config)
        handleLock.unlock()
    }

    func pushPose(position: SIMD3<Float>, rotation: simd_quatf, timestamp: TimeInterval) {
        let pose = Pose6DoF(
            position: (position.x, position.y, position.z),
            rotation: (rotation.imag.x, rotation.imag.y, rotation.imag.z, rotation.real),
            linear_velocity: (0, 0, 0),
            timestamp_s: timestamp
        )
        withHandle(()) { world_push_external_pose($0, pose) }
    }

    func pushIMU(accel: SIMD3<Float>, gyro: SIMD3<Float>, timestamp: TimeInterval) {
        let sample = ImuSample(
            accel: (accel.x, accel.y, accel.z),
            gyro: (gyro.x, gyro.y, gyro.z),
            timestamp_s: timestamp
        )
        withHandle(()) { world_push_imu($0, sample) }
    }

    func pushGrayFrame(_ gray: [UInt8], intrinsics: CameraIntrinsics, timestamp: TimeInterval) {
        guard !gray.isEmpty else { return }
        withHandle(()) { h in
            gray.withUnsafeBufferPointer { buffer in
                guard let base = buffer.baseAddress else { return }
                world_push_gray_frame(h, base, buffer.count, intrinsics, timestamp)
            }
        }
    }

    /// Sends raw metric depth samples to the Rust mapper. Intrinsics are scaled
    /// from the camera image resolution to the depth-map resolution.
    @discardableResult
    func pushDepthFrame(
        depth: [Float],
        width: Int,
        height: Int,
        cameraIntrinsics: CameraIntrinsics,
        timestamp: TimeInterval,
        stride: Int = 3
    ) -> Int {
        guard width > 0, height > 0, depth.count >= width * height,
              cameraIntrinsics.width > 0, cameraIntrinsics.height > 0 else { return 0 }
        var intrinsics = cameraIntrinsics
        let sx = Float(width) / Float(cameraIntrinsics.width)
        let sy = Float(height) / Float(cameraIntrinsics.height)
        intrinsics.fx *= sx
        intrinsics.fy *= sy
        intrinsics.cx *= sx
        intrinsics.cy *= sy
        intrinsics.width = UInt32(width)
        intrinsics.height = UInt32(height)
        return withHandle(0) { h in
            depth.withUnsafeBufferPointer { buffer in
                guard let base = buffer.baseAddress else { return 0 }
                return Int(world_push_depth_frame(h, base, buffer.count, intrinsics, timestamp, stride))
            }
        }
    }

    func getLayers(x: Float, z: Float, maxCount: Int = 3) -> [FloorLayer] {
        withHandle([]) { h in
            var buffer = Array(
                repeating: FloorLayer(
                    height_m: 0,
                    normal_x: 0,
                    normal_y: 1,
                    normal_z: 0,
                    surface: SURFACE_UNKNOWN,
                    confidence: 0,
                    last_seen_s: 0
                ),
                count: maxCount
            )
            let total = buffer.withUnsafeMutableBufferPointer { ptr in
                world_get_layers_at(h, x, z, ptr.baseAddress, maxCount)
            }
            return Array(buffer.prefix(min(total, maxCount)))
        }
    }

    func queryWallDistance(x: Float, z: Float) -> Float {
        withHandle(0) { world_query_wall_distance($0, x, z) }
    }

    func resolveStep(
        from current: SIMD3<Float>,
        to desired: SIMD3<Float>,
        maxStepUp: Float,
        agentRadius: Float
    ) -> StepResolution {
        let fallback = StepResolution(
            status: STEP_BLOCKED_UNKNOWN,
            resolved_pos: (current.x, current.y, current.z),
            surface: SURFACE_UNKNOWN,
            floor_confidence: 0,
            requires_drop_down: false
        )
        return withHandle(fallback) { h in
            var cur = [current.x, current.y, current.z]
            var dst = [desired.x, desired.y, desired.z]
            return world_resolve_step(h, &cur, &dst, maxStepUp, agentRadius)
        }
    }

    func getDynamicObstacles(maxCount: Int = 32) -> [DynamicObstacle] {
        withHandle([]) { h in
            var buffer = Array(
                repeating: DynamicObstacle(
                    id: 0,
                    pos: (0, 0, 0),
                    velocity: (0, 0, 0),
                    radius_m: 0,
                    height_m: 0,
                    class_id: 0
                ),
                count: maxCount
            )
            let total = buffer.withUnsafeMutableBufferPointer { ptr in
                world_get_dynamic_obstacles(h, ptr.baseAddress, maxCount)
            }
            return Array(buffer.prefix(min(total, maxCount)))
        }
    }

    func getBreadcrumbs(maxCount: Int = 256) -> [Breadcrumb] {
        withHandle([]) { h in
            var buffer = Array(
                repeating: Breadcrumb(pos: (0, 0, 0), timestamp_s: 0),
                count: maxCount
            )
            let total = buffer.withUnsafeMutableBufferPointer { ptr in
                world_get_breadcrumbs(h, ptr.baseAddress, maxCount)
            }
            return Array(buffer.prefix(min(total, maxCount)))
        }
    }

    func getMapStats() -> WorldMapStats {
        let empty = WorldMapStats(floor_cells: 0, multi_layer_cells: 0, wall_cells: 0, voxel_count: 0)
        return withHandle(empty) { world_get_map_stats($0) }
    }
}
