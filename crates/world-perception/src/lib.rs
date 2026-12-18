//! Perception abstraction for AR World Core.
//!
//! Real NPU/ONNX backends (`ort` with CoreML / QNN / DirectML / CUDA) implement
//! `PerceptionBackend`. This crate also provides:
//! - `depth`: finite-difference normals, dynamic clustering, velocity tracking, occlusion buffer.
//! - `OnnxModelConfig`: configuration descriptor for future distilled/quantized ONNX models.
//! - `MockPerceptionBackend`: deterministic synthetic room for fast PC testing.

pub mod depth;

pub use depth::{
    extract_from_depth_frame, DepthSemanticFrame, DynamicCluster, DynamicTracker, OcclusionBuffer,
};

use world_map::{DynamicObstacle, SemanticClass, SurfaceObservation};
use world_math::{CameraIntrinsics, Pose6DoF, Vec3};

/// Lightweight descriptor of an input camera frame passed from a platform adapter.
#[derive(Clone, Debug)]
pub struct CameraFrame<'a> {
    /// Packed 8-bit grayscale luma image (one byte per pixel).
    pub image_bytes: &'a [u8],
    pub image_stride_bytes: usize,
    pub intrinsics: CameraIntrinsics,
    pub pose: Pose6DoF,
    pub timestamp_s: f64,
}

/// Optional 2D keypoint produced by a learned feature detector (e.g. XFeat).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keypoint2D {
    pub x: f32,
    pub y: f32,
    pub score: f32,
}

/// Configuration for plugging in real quantized ONNX models on mobile NPU or desktop GPU.
#[derive(Clone, Debug)]
pub struct OnnxModelConfig {
    pub depth_model_path: String,
    pub semantics_model_path: Option<String>,
    pub keypoint_model_path: Option<String>,
    pub input_width: u32,
    pub input_height: u32,
    pub use_fp16: bool,
}

/// Structured output emitted by a perception backend on each keyframe (10-15 Hz).
#[derive(Clone, Debug, Default)]
pub struct PerceptionOutput {
    pub observations: Vec<SurfaceObservation>,
    pub dynamic_obstacles: Vec<DynamicObstacle>,
    pub keypoints: Vec<Keypoint2D>,
    pub occlusion: OcclusionBuffer,
    pub timestamp_s: f64,
}

/// Pluggable perception backend (mock, ONNX Runtime, CoreML, custom distilled model).
pub trait PerceptionBackend: Send {
    fn name(&self) -> &str;
    fn process_frame(&mut self, frame: &CameraFrame<'_>) -> PerceptionOutput;
}

/// Production-safe backend used until a platform supplies a real perception model.
/// Unlike MockPerceptionBackend, it never invents geometry.
pub struct NoopPerceptionBackend;

impl PerceptionBackend for NoopPerceptionBackend {
    fn name(&self) -> &str {
        "NoopPerception"
    }

    fn process_frame(&mut self, frame: &CameraFrame<'_>) -> PerceptionOutput {
        PerceptionOutput {
            timestamp_s: frame.timestamp_s,
            ..PerceptionOutput::default()
        }
    }
}

/// Deterministic synthetic room backend for testing without a real camera.
///
/// Room layout (meters, aligned to `0.1m` map cells):
/// - Main floor at `y = 0.0` covering `x in [-3.0, 3.0]`, `z in [-4.0, 2.0]`.
/// - Table / upper floor layer at `y = 0.75` covering `x in [0.6, 1.8]`, `z in [-2.2, -1.2]`
///   (tests multi-layer "floor above/below floor" in the exact same `(x, z)` cells).
/// - Step / curb at `y = 0.22` along `z = -3.1`.
/// - Back wall at `z = -4.0` and side wall at `x = -3.0`.
/// - Walking person crossing along `z = -1.6` at `x = -2.0 -> +2.0`.
pub struct MockPerceptionBackend {
    step_count: u64,
    tracker: DynamicTracker,
}

impl Default for MockPerceptionBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MockPerceptionBackend {
    pub fn new() -> Self {
        Self {
            step_count: 0,
            tracker: DynamicTracker::new(),
        }
    }
}

impl PerceptionBackend for MockPerceptionBackend {
    fn name(&self) -> &str {
        "MockRoomPerception"
    }

    fn process_frame(&mut self, frame: &CameraFrame<'_>) -> PerceptionOutput {
        self.step_count += 1;
        let t = frame.timestamp_s as f32;
        let mut observations = Vec::new();

        // Main floor at 0.1m grid alignment so every cell under the room has a valid floor.
        for ix in -30..=30 {
            let x = ix as f32 * 0.1;
            for iz in -40..=20 {
                let z = iz as f32 * 0.1;
                observations.push(SurfaceObservation {
                    world_pos: Vec3::new(x, 0.0, z),
                    world_normal: Vec3::Y,
                    class: SemanticClass::Floor,
                    confidence: 0.9,
                    timestamp_s: t,
                });
            }
        }

        // Upper surface (table/platform) overlapping the main floor cells.
        for ix in 6..=18 {
            let x = ix as f32 * 0.1;
            for iz in -22..=-12 {
                let z = iz as f32 * 0.1;
                observations.push(SurfaceObservation {
                    world_pos: Vec3::new(x, 0.75, z),
                    world_normal: Vec3::Y,
                    class: SemanticClass::Floor,
                    confidence: 0.85,
                    timestamp_s: t,
                });
            }
        }

        // Curb / step strip.
        for ix in -20..=20 {
            let x = ix as f32 * 0.1;
            observations.push(SurfaceObservation {
                world_pos: Vec3::new(x, 0.22, -3.1),
                world_normal: Vec3::Y,
                class: SemanticClass::Curb,
                confidence: 0.85,
                timestamp_s: t,
            });
        }

        // Back wall at z = -4.0.
        for ix in -30..=30 {
            let x = ix as f32 * 0.1;
            observations.push(SurfaceObservation {
                world_pos: Vec3::new(x, 1.0, -4.0),
                world_normal: Vec3::Z,
                class: SemanticClass::Wall,
                confidence: 0.95,
                timestamp_s: t,
            });
        }

        // Side wall at x = -3.0.
        for iz in -40..=20 {
            let z = iz as f32 * 0.1;
            observations.push(SurfaceObservation {
                world_pos: Vec3::new(-3.0, 1.0, z),
                world_normal: Vec3::X,
                class: SemanticClass::Wall,
                confidence: 0.95,
                timestamp_s: t,
            });
        }

        // Walking person crossing the room.
        let person_x = -2.0 + (t * 0.8).rem_euclid(4.0);
        let person_z = -1.6;
        // Inject dynamic observation to verify WorldMap filters it out of static layers.
        observations.push(SurfaceObservation {
            world_pos: Vec3::new(person_x, 0.9, person_z),
            world_normal: Vec3::Z,
            class: SemanticClass::Person,
            confidence: 0.95,
            timestamp_s: t,
        });

        let clusters = vec![DynamicCluster {
            class_id: SemanticClass::Person as u8,
            pos: Vec3::new(person_x, 0.0, person_z),
            radius_m: 0.35,
            height_m: 1.75,
        }];
        let dynamic_obstacles = self.tracker.update(&clusters, frame.timestamp_s);

        // Synthetic 16x12 occlusion preview buffer.
        let occ_w = 16u32;
        let occ_h = 12u32;
        let occlusion = OcclusionBuffer {
            width: occ_w,
            height: occ_h,
            depth_m: vec![3.0; (occ_w * occ_h) as usize],
            dynamic_mask: vec![0u8; (occ_w * occ_h) as usize],
        };

        PerceptionOutput {
            observations,
            dynamic_obstacles,
            keypoints: Vec::new(),
            occlusion,
            timestamp_s: frame.timestamp_s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_frame_extracts_floor_normals_and_dynamic_person() {
        let w = 8u32;
        let h = 6u32;
        let intrinsics = CameraIntrinsics {
            fx: 8.0,
            fy: 8.0,
            cx: 4.0,
            cy: 3.0,
            width: w,
            height: h,
        };
        let depth_m = vec![2.0_f32; (w * h) as usize];
        let mut semantics = vec![SemanticClass::Wall as u8; (w * h) as usize];
        // Center pixel is a person.
        semantics[(3 * w + 4) as usize] = SemanticClass::Person as u8;

        let frame = DepthSemanticFrame {
            intrinsics,
            pose: Pose6DoF::default(),
            depth_m,
            semantics,
            timestamp_s: 1.0,
        };

        let (obs, clusters, occ) = extract_from_depth_frame(&frame, 1, 0.2, 10.0);
        assert!(!obs.is_empty());
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].class_id, SemanticClass::Person as u8);
        assert_eq!(occ.dynamic_mask[(3 * w + 4) as usize], 1);
    }

    #[test]
    fn dynamic_tracker_estimates_velocity() {
        let mut tracker = DynamicTracker::new();
        let c1 = [DynamicCluster {
            class_id: SemanticClass::Person as u8,
            pos: Vec3::new(0.0, 0.0, -2.0),
            radius_m: 0.35,
            height_m: 1.75,
        }];
        let c2 = [DynamicCluster {
            class_id: SemanticClass::Person as u8,
            pos: Vec3::new(0.5, 0.0, -2.0),
            radius_m: 0.35,
            height_m: 1.75,
        }];

        let o1 = tracker.update(&c1, 0.0);
        let o2 = tracker.update(&c2, 0.5);
        assert_eq!(o1[0].id, o2[0].id);
        assert!((o2[0].velocity[0] - 1.0).abs() < 1e-3);
    }
}
