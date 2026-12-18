//! Orchestrator for AR World Core.
//!
//! Coordinates:
//! - High-frequency IMU prediction (200-400 Hz)
//! - Keyframe perception inference (10-15 Hz)
//! - Local sliding multi-layer static map + ephemeral dynamic obstacles
//! - Compact occlusion buffer
//! - Safe-step movement resolver (`resolve_step`) preventing falls through floors or walking into walls
//! - Immutable `WorldSnapshot` publishing for lock-free engine reads at 60-120 Hz.

pub mod replay;

use std::sync::{Arc, RwLock};

use world_localization::DepthOdometry;
use world_map::{
    Breadcrumb, DynamicObstacle, FloorLayer, FloorQueryResult, SparseVoxelMap, SurfaceType,
    WorldMap, DEFAULT_MIN_CONFIDENCE,
};
use world_math::{CameraIntrinsics, ImuPredictor, ImuSample, Pose6DoF, Vec3};
use world_perception::{
    extract_from_depth_frame, CameraFrame, DepthSemanticFrame, DynamicTracker,
    MockPerceptionBackend, NoopPerceptionBackend, OcclusionBuffer, PerceptionBackend,
};

/// Configuration for `WorldEngine`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WorldConfig {
    pub map_size_m: f32,
    pub cell_resolution_m: f32,
    pub min_floor_confidence: f32,
    /// Approximate vertical offset from camera/device center to the user's feet.
    pub eye_height_m: f32,
    /// Minimum time between perception keyframes (e.g. 0.08s ≈ 12.5 Hz).
    pub perception_interval_s: f64,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            map_size_m: 12.0,
            cell_resolution_m: 0.1,
            min_floor_confidence: DEFAULT_MIN_CONFIDENCE,
            eye_height_m: 1.55,
            perception_interval_s: 0.08,
        }
    }
}

/// Outcome of `WorldEngine::resolve_step` for any attached AR character / avatar.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepStatus {
    Allowed = 0,
    BlockedUnknown = 1,
    BlockedWall = 2,
    BlockedSteepStep = 3,
    BlockedDynamic = 4,
}

/// Safe resolved movement target returned to game engines so characters never sink or clip.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepResolution {
    pub status: StepStatus,
    pub resolved_pos: [f32; 3],
    pub surface: SurfaceType,
    pub floor_confidence: f32,
    /// `true` when stepping down > 0.25m (trigger jump/drop animation).
    pub requires_drop_down: bool,
}

/// Immutable snapshot read by external game engines / UI threads.
#[derive(Clone, Debug)]
pub struct WorldSnapshot {
    pub pose: Pose6DoF,
    pub map: WorldMap,
    /// Number of allocated voxels in the live TSDF volume.
    pub voxel_count: usize,
    pub occlusion: OcclusionBuffer,
    pub timestamp_s: f64,
}

/// Main universal engine instance.
pub struct WorldEngine {
    config: WorldConfig,
    imu: ImuPredictor,
    map: WorldMap,
    voxel_map: SparseVoxelMap,
    depth_tracker: DynamicTracker,
    depth_odometry: DepthOdometry,
    depth_frame_counter: u64,
    occlusion: OcclusionBuffer,
    perception: Box<dyn PerceptionBackend>,
    last_perception_ts: Option<f64>,
    snapshot: RwLock<Arc<WorldSnapshot>>,
}

impl WorldEngine {
    pub fn new(config: WorldConfig, perception: Box<dyn PerceptionBackend>) -> Self {
        let map = WorldMap::new(config.map_size_m, config.cell_resolution_m);
        let voxel_map = SparseVoxelMap::default();
        let occlusion = OcclusionBuffer::empty();
        let snap = Arc::new(WorldSnapshot {
            pose: Pose6DoF::default(),
            map: map.clone(),
            voxel_count: voxel_map.voxel_count(),
            occlusion: occlusion.clone(),
            timestamp_s: 0.0,
        });
        Self {
            config,
            imu: ImuPredictor::new(),
            map,
            voxel_map,
            depth_tracker: DynamicTracker::new(),
            depth_odometry: DepthOdometry::new(),
            depth_frame_counter: 0,
            occlusion,
            perception,
            last_perception_ts: None,
            snapshot: RwLock::new(snap),
        }
    }

    pub fn with_mock_backend(config: WorldConfig) -> Self {
        Self::new(config, Box::new(MockPerceptionBackend::new()))
    }

    /// Create an engine that starts with an empty map and never fabricates scene data.
    pub fn new_default() -> Self {
        Self::new(WorldConfig::default(), Box::new(NoopPerceptionBackend))
    }

    pub fn push_imu(&mut self, sample: ImuSample) {
        self.imu.push_imu(sample);
    }

    pub fn push_external_pose(&mut self, pose: Pose6DoF) {
        self.imu.set_anchor_pose(pose);
        let p = pose.pos();
        self.map.recenter([p.x, p.z]);
        let foot_pos = Vec3::new(p.x, p.y - self.config.eye_height_m, p.z);
        self.map.push_breadcrumb(foot_pos, pose.timestamp_s as f32);
    }

    /// Feed a packed grayscale camera frame to the perception/localization pipeline.
    pub fn push_frame(
        &mut self,
        image_bytes: &[u8],
        intrinsics: CameraIntrinsics,
        timestamp_s: f64,
    ) {
        let pose = self.imu.latest_pose();
        let should_run_perception = match self.last_perception_ts {
            None => true,
            Some(prev) => (timestamp_s - prev) >= self.config.perception_interval_s,
        };

        if should_run_perception {
            let frame = CameraFrame {
                image_bytes,
                image_stride_bytes: intrinsics.width as usize,
                intrinsics,
                pose,
                timestamp_s,
            };
            let output = self.perception.process_frame(&frame);
            for obs in output.observations {
                self.map.integrate_observation(obs);
            }
            self.map.set_dynamic_obstacles(output.dynamic_obstacles);
            self.map.rebuild_esdf();
            if output.occlusion.width > 0 && output.occlusion.height > 0 {
                self.occlusion = output.occlusion;
            }
            self.last_perception_ts = Some(timestamp_s);
        }

        let snap = Arc::new(WorldSnapshot {
            pose,
            map: self.map.clone(),
            voxel_count: self.voxel_map.voxel_count(),
            occlusion: self.occlusion.clone(),
            timestamp_s,
        });
        if let Ok(mut guard) = self.snapshot.write() {
            *guard = snap;
        }
    }

    /// Integrate a raw metric depth image into both the 3D TSDF and navigation map.
    /// This path does not consume ARKit/ARCore plane anchors or platform world meshes.
    pub fn push_depth_frame(
        &mut self,
        depth_m: &[f32],
        intrinsics: CameraIntrinsics,
        timestamp_s: f64,
        stride: usize,
    ) -> usize {
        let expected = (intrinsics.width as usize).saturating_mul(intrinsics.height as usize);
        if expected == 0 || depth_m.len() < expected {
            return 0;
        }

        let predicted_pose = self.imu.latest_pose();
        let tracking = self.depth_odometry.track(
            depth_m,
            intrinsics,
            predicted_pose,
            timestamp_s,
            stride.max(1),
        );
        if !tracking.tracked {
            // Never corrupt the map with a depth frame whose pose could not be estimated.
            return 0;
        }
        let pose = tracking.pose;
        self.imu.set_anchor_pose(pose);
        self.map.recenter([pose.pos().x, pose.pos().z]);
        let foot_pos = Vec3::new(
            pose.pos().x,
            pose.pos().y - self.config.eye_height_m,
            pose.pos().z,
        );
        self.map.push_breadcrumb(foot_pos, timestamp_s as f32);
        let integrated =
            self.voxel_map
                .integrate_depth(depth_m, intrinsics, pose, timestamp_s, stride.max(1));
        self.depth_frame_counter += 1;
        if self.depth_frame_counter % 30 == 0 {
            self.voxel_map.prune_outside(pose.pos(), 12.0);
        }

        let frame = DepthSemanticFrame {
            intrinsics,
            pose,
            depth_m: depth_m[..expected].to_vec(),
            semantics: vec![0; expected],
            timestamp_s,
        };
        let (observations, clusters, occlusion) =
            extract_from_depth_frame(&frame, stride.max(1), 0.15, 8.0);
        for observation in observations {
            self.map.integrate_observation(observation);
        }
        let dynamic = self.depth_tracker.update(&clusters, timestamp_s);
        self.map.set_dynamic_obstacles(dynamic);
        self.map.rebuild_esdf();
        if occlusion.width > 0 && occlusion.height > 0 {
            self.occlusion = occlusion;
        }

        let snap = Arc::new(WorldSnapshot {
            pose,
            map: self.map.clone(),
            voxel_count: self.voxel_map.voxel_count(),
            occlusion: self.occlusion.clone(),
            timestamp_s,
        });
        if let Ok(mut guard) = self.snapshot.write() {
            *guard = snap;
        }
        integrated
    }

    pub fn voxel_map(&self) -> &SparseVoxelMap {
        &self.voxel_map
    }

    /// Replay a `RecordedSession` directly through the engine.
    pub fn replay_session(&mut self, session: &replay::RecordedSession) -> usize {
        let mut imu_idx = 0usize;
        let mut pose_idx = 0usize;

        for frame in &session.frames {
            while pose_idx < session.poses.len()
                && session.poses[pose_idx].timestamp_s <= frame.timestamp_s
            {
                self.push_external_pose(session.poses[pose_idx]);
                pose_idx += 1;
            }
            while imu_idx < session.imu.len()
                && session.imu[imu_idx].timestamp_s <= frame.timestamp_s
            {
                self.push_imu(session.imu[imu_idx]);
                imu_idx += 1;
            }
            self.push_frame(&[], frame.intrinsics, frame.timestamp_s);
        }

        session.frames.len()
    }

    /// Anti-fall, wall-collision, and dynamic-obstacle safe movement resolver.
    ///
    /// Any external avatar moving from `current_pos` to `desired_pos` calls this:
    /// - Refuses to step into low-confidence `Unknown` voids.
    /// - Refuses to penetrate static walls (`esdf_dist < agent_radius_m`).
    /// - Refuses to clip through active dynamic obstacles (people, cars).
    /// - Clamps vertical Y to the confirmed floor layer (`min_safe_y`) and flags drop-downs.
    pub fn resolve_step(
        &self,
        current_pos: [f32; 3],
        desired_pos: [f32; 3],
        max_step_up_m: f32,
        agent_radius_m: f32,
    ) -> StepResolution {
        let wall_dist = self.map.query_wall_distance(desired_pos[0], desired_pos[2]);
        if wall_dist < agent_radius_m {
            return StepResolution {
                status: StepStatus::BlockedWall,
                resolved_pos: current_pos,
                surface: SurfaceType::Wall,
                floor_confidence: 1.0,
                requires_drop_down: false,
            };
        }

        // Check dynamic obstacles (people/cars).
        let target_xz = Vec3::new(desired_pos[0], 0.0, desired_pos[2]);
        for dyn_obs in self.map.dynamic_obstacles() {
            let obs_xz = Vec3::new(dyn_obs.pos[0], 0.0, dyn_obs.pos[2]);
            let min_dist = dyn_obs.radius_m + agent_radius_m;
            if target_xz.distance(obs_xz) < min_dist {
                return StepResolution {
                    status: StepStatus::BlockedDynamic,
                    resolved_pos: current_pos,
                    surface: SurfaceType::Obstacle,
                    floor_confidence: 1.0,
                    requires_drop_down: false,
                };
            }
        }

        // Check confirmed floor layer near current height.
        let floor = self.map.query_floor(
            desired_pos[0],
            desired_pos[2],
            current_pos[1],
            self.config.min_floor_confidence,
        );
        if !floor.found {
            return StepResolution {
                status: StepStatus::BlockedUnknown,
                resolved_pos: current_pos,
                surface: SurfaceType::Unknown,
                floor_confidence: 0.0,
                requires_drop_down: false,
            };
        }

        let dy = floor.min_safe_y - current_pos[1];
        if dy > max_step_up_m {
            return StepResolution {
                status: StepStatus::BlockedSteepStep,
                resolved_pos: current_pos,
                surface: floor.surface,
                floor_confidence: floor.confidence,
                requires_drop_down: false,
            };
        }

        StepResolution {
            status: StepStatus::Allowed,
            resolved_pos: [desired_pos[0], floor.min_safe_y, desired_pos[2]],
            surface: floor.surface,
            floor_confidence: floor.confidence,
            requires_drop_down: dy < -0.25,
        }
    }

    pub fn latest_snapshot(&self) -> Arc<WorldSnapshot> {
        self.snapshot
            .read()
            .expect("snapshot RwLock poisoned")
            .clone()
    }

    pub fn latest_pose(&self) -> Pose6DoF {
        self.imu.latest_pose()
    }

    pub fn map(&self) -> &WorldMap {
        &self.map
    }

    pub fn occlusion(&self) -> &OcclusionBuffer {
        &self.occlusion
    }

    pub fn query_floor(&self, x: f32, z: f32, reference_y: f32) -> FloorQueryResult {
        self.map
            .query_floor(x, z, reference_y, self.config.min_floor_confidence)
    }

    pub fn query_layers(&self, x: f32, z: f32) -> &[FloorLayer] {
        self.map.get_layers_at(x, z)
    }

    pub fn query_wall_distance(&self, x: f32, z: f32) -> f32 {
        self.map.query_wall_distance(x, z)
    }

    pub fn dynamic_obstacles(&self) -> &[DynamicObstacle] {
        self.map.dynamic_obstacles()
    }

    pub fn breadcrumbs(&self) -> &[Breadcrumb] {
        self.map.breadcrumbs()
    }

    pub fn map_stats(&self) -> (usize, usize, usize) {
        self.map.stats()
    }

    pub fn backend_name(&self) -> &str {
        self.perception.name()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_room_engine() -> WorldEngine {
        let mut engine = WorldEngine::with_mock_backend(WorldConfig::default());
        let intrinsics = CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            width: 640,
            height: 480,
        };
        engine.push_external_pose(Pose6DoF::from_pos_rot(
            Vec3::new(0.0, 1.55, 0.5),
            world_math::Quat::IDENTITY,
            0.0,
        ));
        engine.push_frame(&[], intrinsics, 0.0);
        engine
    }

    #[test]
    fn engine_processes_mock_room_and_separates_layers() {
        let engine = setup_room_engine();
        let low = engine.query_floor(1.0, -1.6, 0.0);
        let high = engine.query_floor(1.0, -1.6, 0.8);
        assert!(low.found);
        assert!(high.found);
        assert!((low.min_safe_y - 0.0).abs() < 0.05);
        assert!((high.min_safe_y - 0.75).abs() < 0.05);
        assert_eq!(engine.dynamic_obstacles().len(), 1);
    }

    #[test]
    fn resolve_step_blocks_unknown_and_walls_and_clamps_floor() {
        let engine = setup_room_engine();

        let ok = engine.resolve_step([0.0, 0.0, 0.0], [0.2, -0.5, -0.2], 0.3, 0.25);
        assert_eq!(ok.status, StepStatus::Allowed);
        assert!((ok.resolved_pos[1] - 0.0).abs() < 0.05);

        let void_step = engine.resolve_step([0.0, 0.0, 0.0], [5.0, 0.0, 5.0], 0.3, 0.25);
        assert_eq!(void_step.status, StepStatus::BlockedUnknown);

        let wall_step = engine.resolve_step([0.0, 0.0, -3.5], [0.0, 0.0, -3.95], 0.3, 0.25);
        assert_eq!(wall_step.status, StepStatus::BlockedWall);
    }

    #[test]
    fn raw_depth_frames_initialize_and_update_the_native_3d_map() {
        let mut engine = WorldEngine::new_default();
        let intrinsics = CameraIntrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 32.0,
            cy: 24.0,
            width: 64,
            height: 48,
        };
        let mut depth = vec![2.0_f32; 64 * 48];
        // Add a second depth plane to avoid a completely degenerate single-plane scene.
        for y in 0..48 {
            for x in 32..64 {
                depth[y * 64 + x] = 1.4;
            }
        }
        let first = engine.push_depth_frame(&depth, intrinsics, 0.0, 3);
        assert!(first > 0);
        let before = engine.voxel_map().voxel_count();
        let second = engine.push_depth_frame(&depth, intrinsics, 0.033, 3);
        assert!(second > 0);
        assert!(engine.voxel_map().voxel_count() >= before);
    }

    #[test]
    fn replay_sample_session_roundtrips() {
        let dir = std::env::temp_dir().join("ar_world_test_session");
        replay::RecordedSession::write_sample_session(&dir, 0.5).unwrap();
        let session = replay::RecordedSession::load_from_dir(&dir).unwrap();
        assert!(session.frames.len() >= 5);
        assert!(session.imu.len() >= 50);

        let mut engine = WorldEngine::with_mock_backend(WorldConfig::default());
        let processed = engine.replay_session(&session);
        assert_eq!(processed, session.frames.len());
        assert!(!engine.breadcrumbs().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
