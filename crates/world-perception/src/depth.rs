//! Depth-to-3D fusion, normal estimation, dynamic obstacle clustering, and occlusion buffer.
//!
//! Computes surface normals directly from the depth map via finite differences,
//! avoiding a separate neural network head for normals on mobile hardware.

use std::collections::HashMap;

use world_map::{DynamicObstacle, SemanticClass, SurfaceObservation};
use world_math::{CameraIntrinsics, Pose6DoF, Vec3};

/// Compact depth + dynamic-mask buffer handed to renderers for AR occlusion.
#[derive(Clone, Debug, Default)]
pub struct OcclusionBuffer {
    pub width: u32,
    pub height: u32,
    /// Linear camera depth in meters (`0.0` = invalid/sky).
    pub depth_m: Vec<f32>,
    /// `1` if pixel belongs to a dynamic foreground object (person/car/bike), `0` otherwise.
    pub dynamic_mask: Vec<u8>,
}

impl OcclusionBuffer {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn pixel_count(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }

    /// Sample depth at normalized UV coordinates `[0.0, 1.0]`.
    pub fn sample_depth(&self, u_norm: f32, v_norm: f32) -> f32 {
        if self.width == 0 || self.height == 0 || self.depth_m.is_empty() {
            return 0.0;
        }
        let x = ((u_norm.clamp(0.0, 1.0) * (self.width - 1) as f32).round()) as usize;
        let y = ((v_norm.clamp(0.0, 1.0) * (self.height - 1) as f32).round()) as usize;
        self.depth_m[y * self.width as usize + x]
    }
}

/// Depth map + optional per-pixel semantic class buffer produced by a perception model.
#[derive(Clone, Debug)]
pub struct DepthSemanticFrame {
    pub intrinsics: CameraIntrinsics,
    pub pose: Pose6DoF,
    /// Linear depth in meters, length `width * height`.
    pub depth_m: Vec<f32>,
    /// Semantic class IDs matching `SemanticClass as u8`, length `width * height`.
    pub semantics: Vec<u8>,
    pub timestamp_s: f64,
}

impl DepthSemanticFrame {
    pub fn class_at(&self, u: usize, v: usize) -> SemanticClass {
        let idx = v * self.intrinsics.width as usize + u;
        match self.semantics.get(idx).copied().unwrap_or(0) {
            1 => SemanticClass::Floor,
            2 => SemanticClass::Curb,
            3 => SemanticClass::Stairs,
            4 => SemanticClass::Ramp,
            5 => SemanticClass::Wall,
            6 => SemanticClass::Obstacle,
            100 => SemanticClass::Person,
            101 => SemanticClass::Car,
            102 => SemanticClass::Bike,
            _ => SemanticClass::Unknown,
        }
    }

    pub fn depth_at(&self, u: usize, v: usize) -> f32 {
        let idx = v * self.intrinsics.width as usize + u;
        self.depth_m.get(idx).copied().unwrap_or(0.0)
    }
}

/// Convert a depth + semantic frame into:
/// 1. Static `SurfaceObservation` points with world-space normals.
/// 2. Raw per-class dynamic cluster centers (to feed into `DynamicTracker`).
/// 3. A compact `OcclusionBuffer` for rendering.
pub fn extract_from_depth_frame(
    frame: &DepthSemanticFrame,
    stride: usize,
    min_depth_m: f32,
    max_depth_m: f32,
) -> (
    Vec<SurfaceObservation>,
    Vec<DynamicCluster>,
    OcclusionBuffer,
) {
    let w = frame.intrinsics.width as usize;
    let h = frame.intrinsics.height as usize;
    let stride = stride.max(1);
    let t = frame.timestamp_s as f32;

    let mut observations = Vec::new();
    let mut dynamic_accum: HashMap<u8, (Vec3, f32, f32, u32)> = HashMap::new();
    let mut occ_mask = vec![0u8; w * h];

    for v in (0..h).step_by(stride) {
        for u in (0..w).step_by(stride) {
            let d = frame.depth_at(u, v);
            let class = frame.class_at(u, v);
            if class.is_dynamic() {
                occ_mask[v * w + u] = 1;
            }
            if !d.is_finite() || d < min_depth_m || d > max_depth_m {
                continue;
            }

            let p_cam = frame.intrinsics.unproject(u as f32, v as f32, d);
            let p_world = frame.pose.transform_point(p_cam);

            if class.is_dynamic() {
                let entry =
                    dynamic_accum
                        .entry(class as u8)
                        .or_insert((Vec3::ZERO, f32::MAX, f32::MIN, 0));
                entry.0 += p_world;
                entry.1 = entry.1.min(p_world.y);
                entry.2 = entry.2.max(p_world.y);
                entry.3 += 1;
                continue;
            }

            // Finite-difference surface normal from neighboring pixels.
            let normal_world = if u + stride < w && v + stride < h {
                let dr = frame.depth_at(u + stride, v);
                let dd = frame.depth_at(u, v + stride);
                if dr >= min_depth_m && dr <= max_depth_m && dd >= min_depth_m && dd <= max_depth_m
                {
                    let pr = frame
                        .intrinsics
                        .unproject((u + stride) as f32, v as f32, dr);
                    let pd = frame
                        .intrinsics
                        .unproject(u as f32, (v + stride) as f32, dd);
                    let n_cam = (pr - p_cam).cross(p_cam - pd).normalize_or_zero();
                    let n_w = (frame.pose.rot() * n_cam).normalize_or_zero();
                    if n_w.length_squared() > 1e-4 {
                        // Flip toward camera if pointing away.
                        let to_cam = (frame.pose.pos() - p_world).normalize_or_zero();
                        if n_w.dot(to_cam) < 0.0 {
                            -n_w
                        } else {
                            n_w
                        }
                    } else {
                        Vec3::Y
                    }
                } else {
                    Vec3::Y
                }
            } else {
                Vec3::Y
            };

            let confidence = (1.0 - (d / max_depth_m) * 0.5).clamp(0.25, 0.95);
            observations.push(SurfaceObservation {
                world_pos: p_world,
                world_normal: normal_world,
                class,
                confidence,
                timestamp_s: t,
            });
        }
    }

    let clusters = dynamic_accum
        .into_iter()
        .filter(|(_, (_, _, _, count))| *count >= 1)
        .map(|(class_id, (sum, min_y, max_y, count))| {
            let center = sum / count as f32;
            DynamicCluster {
                class_id,
                pos: Vec3::new(center.x, min_y, center.z),
                radius_m: match class_id {
                    100 => 0.35, // person
                    101 => 1.0,  // car
                    102 => 0.5,  // bike
                    _ => 0.4,
                },
                height_m: (max_y - min_y).max(0.8),
            }
        })
        .collect();

    let occlusion = OcclusionBuffer {
        width: frame.intrinsics.width,
        height: frame.intrinsics.height,
        depth_m: frame.depth_m.clone(),
        dynamic_mask: occ_mask,
    };

    (observations, clusters, occlusion)
}

/// Raw dynamic cluster emitted before cross-frame ID/velocity tracking.
#[derive(Clone, Copy, Debug)]
pub struct DynamicCluster {
    pub class_id: u8,
    pub pos: Vec3,
    pub radius_m: f32,
    pub height_m: f32,
}

/// Tracks dynamic obstacles across frames using nearest-neighbor association
/// to assign stable IDs and estimate velocities in m/s.
#[derive(Clone, Debug, Default)]
pub struct DynamicTracker {
    next_id: u32,
    active: Vec<(DynamicObstacle, f64)>,
}

impl DynamicTracker {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            active: Vec::new(),
        }
    }

    pub fn update(
        &mut self,
        clusters: &[DynamicCluster],
        timestamp_s: f64,
    ) -> Vec<DynamicObstacle> {
        let mut updated = Vec::with_capacity(clusters.len());
        let max_assoc_dist = 1.5_f32;

        for cluster in clusters {
            let mut best_match: Option<(usize, f32)> = None;
            for (idx, (prev, _)) in self.active.iter().enumerate() {
                if prev.class_id != cluster.class_id {
                    continue;
                }
                let prev_pos = Vec3::from_array(prev.pos);
                let dist = prev_pos.distance(cluster.pos);
                if dist <= max_assoc_dist && best_match.is_none_or(|(_, bd)| dist < bd) {
                    best_match = Some((idx, dist));
                }
            }

            let obstacle = if let Some((idx, _)) = best_match {
                let (prev, prev_ts) = self.active[idx];
                let dt = (timestamp_s - prev_ts) as f32;
                let vel = if dt > 1e-3 && dt < 2.0 {
                    (cluster.pos - Vec3::from_array(prev.pos)) / dt
                } else {
                    Vec3::from_array(prev.velocity)
                };
                DynamicObstacle {
                    id: prev.id,
                    pos: cluster.pos.to_array(),
                    velocity: vel.to_array(),
                    radius_m: cluster.radius_m,
                    height_m: cluster.height_m,
                    class_id: cluster.class_id,
                }
            } else {
                let id = self.next_id;
                self.next_id += 1;
                DynamicObstacle {
                    id,
                    pos: cluster.pos.to_array(),
                    velocity: [0.0, 0.0, 0.0],
                    radius_m: cluster.radius_m,
                    height_m: cluster.height_m,
                    class_id: cluster.class_id,
                }
            };
            updated.push((obstacle, timestamp_s));
        }

        self.active = updated;
        self.active.iter().map(|(o, _)| *o).collect()
    }
}
