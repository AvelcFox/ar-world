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

use world_map::{
    Breadcrumb, DynamicObstacle, FloorLayer, FloorQueryResult, SurfaceType, WorldMap,
    DEFAULT_MIN_CONFIDENCE,
};
use world_math::{CameraIntrinsics, ImuPredictor, ImuSample, Pose6DoF, Vec3};
use world_perception::{CameraFrame, MockPerceptionBackend, OcclusionBuffer, PerceptionBackend};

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
    pub occlusion: OcclusionBuffer,
    pub timestamp_s: f64,
}

/// Main universal engine instance.
pub struct WorldEngine {
    config: WorldConfig,
    imu: ImuPredictor,
    map: WorldMap,
    occlusion: OcclusionBuffer,
    perception: Box<dyn PerceptionBackend>,
    last_perception_ts: Option<f64>,
    snapshot: RwLock<Arc<WorldSnapshot>>,
}

impl WorldEngine {
    pub fn new(config: WorldConfig, perception: Box<dyn PerceptionBackend>) -> Self {
        let map = WorldMap::new(config.map_size_m, config.cell_resolution_m);
        let occlusion = OcclusionBuffer::empty();
        let snap = Arc::new(WorldSnapshot {
            pose: Pose6DoF::default(),
            map: map.clone(),
            occlusion: occlusion.clone(),
            timestamp_s: 0.0,
        });
        Self {
            config,
            imu: ImuPredictor::new(),
            map,
            occlusion,
            perception,
            last_perception_ts: None,
            snapshot: RwLock::new(snap),
        }
    }

    pub fn with_mock_backend(config: WorldConfig) -> Self {
        Self::new(config, Box::new(MockPerceptionBackend::new()))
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

    /// Feed a camera frame into the world engine.
    /// Perception runs at `config.perception_interval_s` to stay cool and fast on mobile NPU.
    pub fn push_frame(&mut self, rgb_bytes: &[u8], intrinsics: CameraIntrinsics, timestamp_s: f64) {
        let pose = self.imu.latest_pose();
        let should_run_perception = match self.last_perception_ts {
            None => true,
            Some(prev) => (timestamp_s - prev) >= self.config.perception_interval_s,
        };

        if should_run_perception {
            let frame = CameraFrame {
                rgb_bytes,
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
            occlusion: self.occlusion.clone(),
            timestamp_s,
        });
        if let Ok(mut guard) = self.snapshot.write() {
            *guard = snap;
        }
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
