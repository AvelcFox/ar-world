//! Sparse truncated signed-distance field (TSDF) for full 3D geometry.
//!
//! The map consumes raw metric depth samples and a pose estimate. It does not
//! consume platform plane anchors or a platform-generated world mesh.
use std::collections::HashMap;

use world_math::{CameraIntrinsics, Pose6DoF, Vec3};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VoxelKey {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TsdfVoxel {
    /// Signed distance normalized to [-1, 1]. Positive is in front of a surface.
    pub distance: f32,
    /// Capped integration weight.
    pub weight: f32,
    pub last_seen_s: f32,
}

#[derive(Clone, Debug)]
pub struct SparseVoxelMap {
    voxel_size_m: f32,
    truncation_m: f32,
    max_voxels: usize,
    voxels: HashMap<VoxelKey, TsdfVoxel>,
}

impl Default for SparseVoxelMap {
    fn default() -> Self {
        Self::new(0.06, 0.18, 750_000)
    }
}

impl SparseVoxelMap {
    pub fn new(voxel_size_m: f32, truncation_m: f32, max_voxels: usize) -> Self {
        let voxel_size_m = voxel_size_m.clamp(0.01, 0.25);
        Self {
            voxel_size_m,
            truncation_m: truncation_m.max(voxel_size_m * 2.0),
            max_voxels: max_voxels.max(1),
            voxels: HashMap::new(),
        }
    }

    fn key_for(&self, p: Vec3) -> VoxelKey {
        VoxelKey {
            x: (p.x / self.voxel_size_m).floor() as i32,
            y: (p.y / self.voxel_size_m).floor() as i32,
            z: (p.z / self.voxel_size_m).floor() as i32,
        }
    }

    /// Integrate one depth image. Intrinsics dimensions must match the depth buffer.
    /// Depth is camera-space Z in meters; invalid samples are 0 or NaN.
    pub fn integrate_depth(
        &mut self,
        depth_m: &[f32],
        intrinsics: CameraIntrinsics,
        pose: Pose6DoF,
        timestamp_s: f64,
        stride: usize,
    ) -> usize {
        let w = intrinsics.width as usize;
        let h = intrinsics.height as usize;
        if w == 0 || h == 0 || depth_m.len() < w.saturating_mul(h) {
            return 0;
        }

        let stride = stride.max(1);
        let mut integrated = 0usize;
        let min_z = 0.15_f32;
        let max_z = 8.0_f32;
        let step = self.voxel_size_m;
        let trunc = self.truncation_m;

        for v in (0..h).step_by(stride) {
            for u in (0..w).step_by(stride) {
                let surface_z = depth_m[v * w + u];
                if !surface_z.is_finite() || !(min_z..=max_z).contains(&surface_z) {
                    continue;
                }

                let start_z = (surface_z - trunc).max(min_z);
                let end_z = surface_z + trunc;
                let mut sample_z = start_z;
                while sample_z <= end_z {
                    let p_cam = intrinsics.unproject(u as f32, v as f32, sample_z);
                    let p_world = pose.transform_point(p_cam);
                    let key = self.key_for(p_world);
                    if !self.voxels.contains_key(&key) && self.voxels.len() >= self.max_voxels {
                        sample_z += step;
                        continue;
                    }

                    let sdf = ((surface_z - sample_z) / trunc).clamp(-1.0, 1.0);
                    let voxel = self.voxels.entry(key).or_insert(TsdfVoxel {
                        distance: sdf,
                        weight: 0.0,
                        last_seen_s: timestamp_s as f32,
                    });
                    let old_weight = voxel.weight.min(32.0);
                    let total = old_weight + 1.0;
                    voxel.distance = (voxel.distance * old_weight + sdf) / total;
                    voxel.weight = total.min(32.0);
                    voxel.last_seen_s = timestamp_s as f32;
                    integrated += 1;
                    sample_z += step;
                }
            }
        }
        integrated
    }

    pub fn voxel_count(&self) -> usize {
        self.voxels.len()
    }
    pub fn voxel_size_m(&self) -> f32 {
        self.voxel_size_m
    }
    pub fn get(&self, key: VoxelKey) -> Option<&TsdfVoxel> {
        self.voxels.get(&key)
    }

    pub fn sample(&self, world_pos: Vec3) -> Option<TsdfVoxel> {
        self.voxels.get(&self.key_for(world_pos)).copied()
    }

    pub fn surface_points(&self, max_points: usize) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(max_points.min(self.voxels.len()));
        for (key, voxel) in &self.voxels {
            if voxel.weight >= 1.0 && voxel.distance.abs() <= 0.25 {
                let half = self.voxel_size_m * 0.5;
                out.push(Vec3::new(
                    key.x as f32 * self.voxel_size_m + half,
                    key.y as f32 * self.voxel_size_m + half,
                    key.z as f32 * self.voxel_size_m + half,
                ));
                if out.len() >= max_points {
                    break;
                }
            }
        }
        out
    }

    /// Keep a bounded local volume around the current tracking origin.
    pub fn prune_outside(&mut self, center: Vec3, radius_m: f32) -> usize {
        let radius_sq = radius_m.max(self.voxel_size_m) * radius_m.max(self.voxel_size_m);
        let before = self.voxels.len();
        self.voxels.retain(|key, _| {
            let p = Vec3::new(
                (key.x as f32 + 0.5) * self.voxel_size_m,
                (key.y as f32 + 0.5) * self.voxel_size_m,
                (key.z as f32 + 0.5) * self.voxel_size_m,
            );
            p.distance_squared(center) <= radius_sq
        });
        before - self.voxels.len()
    }

    pub fn clear(&mut self) {
        self.voxels.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integrates_metric_depth_into_sparse_3d_volume() {
        let intrinsics = CameraIntrinsics {
            fx: 80.0,
            fy: 80.0,
            cx: 8.0,
            cy: 8.0,
            width: 16,
            height: 16,
        };
        let depth = vec![2.0_f32; 16 * 16];
        let mut map = SparseVoxelMap::new(0.05, 0.15, 20_000);
        let count = map.integrate_depth(&depth, intrinsics, Pose6DoF::default(), 1.0, 1);
        assert!(count > 0);
        assert!(map.voxel_count() > 0);
        assert!(!map.surface_points(1000).is_empty());
    }

    #[test]
    fn rejects_mismatched_depth_buffer() {
        let intrinsics = CameraIntrinsics {
            fx: 1.0,
            fy: 1.0,
            cx: 0.0,
            cy: 0.0,
            width: 4,
            height: 4,
        };
        let mut map = SparseVoxelMap::default();
        assert_eq!(
            map.integrate_depth(&[1.0; 8], intrinsics, Pose6DoF::default(), 0.0, 1),
            0
        );
        assert_eq!(map.voxel_count(), 0);
    }
}
