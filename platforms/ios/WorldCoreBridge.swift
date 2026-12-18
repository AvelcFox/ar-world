// Thin iOS / ARKit bridge for AR World Core (requires linking libworld_ffi.a + world_core.h).
// Build on macOS:
//   rustup target add aarch64-apple-ios
//   cargo build -p world-ffi --release --target aarch64-apple-ios

import Foundation
import simd

public final class WorldCoreBridge {
    private var handle: OpaquePointer?

    public init() {
        self.handle = world_create_default()
    }

    deinit {
        if let h = handle {
            world_destroy(h)
        }
    }

    public func pushPose(position: SIMD3<Float>, rotation: simd_quatf, timestamp: TimeInterval) {
        guard let h = handle else { return }
        let pose = Pose6DoF(
            position: (position.x, position.y, position.z),
            rotation: (rotation.imag.x, rotation.imag.y, rotation.imag.z, rotation.real),
            linear_velocity: (0, 0, 0),
            timestamp_s: timestamp
        )
        world_push_external_pose(h, pose)
    }

    public func pushIMU(accel: SIMD3<Float>, gyro: SIMD3<Float>, timestamp: TimeInterval) {
        guard let h = handle else { return }
        let sample = ImuSample(
            accel: (accel.x, accel.y, accel.z),
            gyro: (gyro.x, gyro.y, gyro.z),
            timestamp_s: timestamp
        )
        world_push_imu(h, sample)
    }

    public func queryFloor(x: Float, z: Float, referenceY: Float) -> FloorQueryResult {
        guard let h = handle else {
            return FloorQueryResult(
                found: false,
                min_safe_y: 0,
                normal_x: 0,
                normal_y: 1,
                normal_z: 0,
                surface: SURFACE_UNKNOWN,
                confidence: 0
            )
        }
        return world_query_floor(h, x, z, referenceY)
    }

    public func resolveStep(
        from current: SIMD3<Float>,
        to desired: SIMD3<Float>,
        maxStepUp: Float = 0.30,
        agentRadius: Float = 0.25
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
}
