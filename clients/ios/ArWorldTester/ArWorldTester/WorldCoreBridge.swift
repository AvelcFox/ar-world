import Foundation
import simd

/// Swift wrapper around the universal Rust C ABI (`world_core.h`).
final class WorldCoreBridge {
    private var handle: OpaquePointer?

    init(config: WorldConfig? = nil) {
        if let cfg = config {
            self.handle = world_create_with_config(cfg)
        } else {
            self.handle = world_create_default()
        }
    }

    deinit {
        if let h = handle {
            world_destroy(h)
        }
    }

    func reset(with config: WorldConfig) {
        if let h = handle {
            world_destroy(h)
        }
        handle = world_create_with_config(config)
    }

    func pushPose(position: SIMD3<Float>, rotation: simd_quatf, timestamp: TimeInterval) {
        guard let h = handle else { return }
        let pose = Pose6DoF(
            position: (position.x, position.y, position.z),
            rotation: (rotation.imag.x, rotation.imag.y, rotation.imag.z, rotation.real),
            linear_velocity: (0, 0, 0),
            timestamp_s: timestamp
        )
        world_push_external_pose(h, pose)
    }

    func pushIMU(accel: SIMD3<Float>, gyro: SIMD3<Float>, timestamp: TimeInterval) {
        guard let h = handle else { return }
        let sample = ImuSample(
            accel: (accel.x, accel.y, accel.z),
            gyro: (gyro.x, gyro.y, gyro.z),
            timestamp_s: timestamp
        )
        world_push_imu(h, sample)
    }

    func pushFrame(intrinsics: CameraIntrinsics, timestamp: TimeInterval) {
        guard let h = handle else { return }
        world_push_frame(h, nil, 0, intrinsics, timestamp)
    }

    func getLayers(x: Float, z: Float, maxCount: Int = 3) -> [FloorLayer] {
        guard let h = handle else { return [] }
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

    func queryWallDistance(x: Float, z: Float) -> Float {
        guard let h = handle else { return 0 }
        return world_query_wall_distance(h, x, z)
    }

    func resolveStep(
        from current: SIMD3<Float>,
        to desired: SIMD3<Float>,
        maxStepUp: Float,
        agentRadius: Float
    ) -> StepResolution {
        guard let h = handle else {
            return StepResolution(
                status: STEP_BLOCKED_UNKNOWN,
                resolved_pos: (current.x, current.y, current.z),
                surface: SURFACE_UNKNOWN,
                floor_confidence: 0,
                requires_drop_down: false
            )
        }
        var cur = [current.x, current.y, current.z]
        var dst = [desired.x, desired.y, desired.z]
        return world_resolve_step(h, &cur, &dst, maxStepUp, agentRadius)
    }

    func getDynamicObstacles(maxCount: Int = 32) -> [DynamicObstacle] {
        guard let h = handle else { return [] }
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

    func getBreadcrumbs(maxCount: Int = 256) -> [Breadcrumb] {
        guard let h = handle else { return [] }
        var buffer = Array(
            repeating: Breadcrumb(pos: (0, 0, 0), timestamp_s: 0),
            count: maxCount
        )
        let total = buffer.withUnsafeMutableBufferPointer { ptr in
            world_get_breadcrumbs(h, ptr.baseAddress, maxCount)
        }
        return Array(buffer.prefix(min(total, maxCount)))
    }

    func getMapStats() -> WorldMapStats {
        guard let h = handle else {
            return WorldMapStats(floor_cells: 0, multi_layer_cells: 0, wall_cells: 0)
        }
        return world_get_map_stats(h)
    }
}
