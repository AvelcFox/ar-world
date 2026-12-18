//! Native depth/IMU localization primitives.
//!
//! The first backend is point-to-plane RGB-D odometry: raw depth is aligned
//! against the previous keyframe cloud, initialized by the inertial prediction.
//! It deliberately does not call ARKit/ARCore tracking or consume platform maps.
use std::collections::HashMap;

use world_math::{CameraIntrinsics, Pose6DoF, Quat, Vec3};

#[derive(Clone, Copy, Debug, Default)]
pub struct TrackingResult {
    pub pose: Pose6DoF,
    pub initialized: bool,
    pub tracked: bool,
    pub inliers: usize,
    pub rmse_m: f32,
}

#[derive(Clone, Copy, Debug)]
struct PointNormal {
    point: Vec3,
    normal: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct CellKey(i32, i32, i32);

#[derive(Clone, Debug)]
pub struct DepthOdometry {
    previous_world: Vec<PointNormal>,
    previous_pose: Option<Pose6DoF>,
    grid: HashMap<CellKey, Vec<usize>>,
    cell_size_m: f32,
    max_correspondence_m: f32,
    min_inliers: usize,
}

impl Default for DepthOdometry {
    fn default() -> Self {
        Self {
            previous_world: Vec::new(),
            previous_pose: None,
            grid: HashMap::new(),
            cell_size_m: 0.12,
            max_correspondence_m: 0.22,
            min_inliers: 35,
        }
    }
}

impl DepthOdometry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.previous_world.clear();
        self.previous_pose = None;
        self.grid.clear();
    }

    pub fn track(
        &mut self,
        depth_m: &[f32],
        intrinsics: CameraIntrinsics,
        predicted_pose: Pose6DoF,
        timestamp_s: f64,
        stride: usize,
    ) -> TrackingResult {
        let current = build_cloud(depth_m, intrinsics, stride.max(2));
        if current.len() < self.min_inliers {
            return TrackingResult {
                pose: predicted_pose,
                ..TrackingResult::default()
            };
        }

        if self.previous_world.is_empty() {
            let mut initial_pose = predicted_pose;
            initial_pose.timestamp_s = timestamp_s;
            self.store_reference(&current, initial_pose);
            return TrackingResult {
                pose: initial_pose,
                initialized: true,
                tracked: true,
                inliers: current.len(),
                rmse_m: 0.0,
            };
        }

        let mut candidate = predicted_pose;
        let mut last_inliers = 0usize;
        let mut last_rmse = f32::MAX;
        let mut solved_any = false;
        for _ in 0..8 {
            let Some((h, b, inliers, squared_error)) = self.normal_equations(&current, candidate)
            else {
                break;
            };
            last_inliers = inliers;
            last_rmse = (squared_error / inliers.max(1) as f64).sqrt() as f32;
            if inliers < self.min_inliers {
                break;
            }
            let Some(delta) = solve_6x6(h, b) else {
                break;
            };
            solved_any = true;
            let translation = Vec3::new(delta[0] as f32, delta[1] as f32, delta[2] as f32);
            let rotation = Vec3::new(delta[3] as f32, delta[4] as f32, delta[5] as f32);
            let translation = clamp_length(translation, 0.12);
            let rotation = clamp_length(rotation, 0.12);
            let angle = rotation.length();
            let dq = if angle > 1e-6 {
                Quat::from_axis_angle(rotation / angle, angle)
            } else {
                Quat::IDENTITY
            };
            let next_rot = (dq * candidate.rot()).normalize();
            let next_pos = candidate.pos() + translation;
            candidate.position = next_pos.to_array();
            candidate.rotation = [next_rot.x, next_rot.y, next_rot.z, next_rot.w];
            if translation.length_squared() + rotation.length_squared() < 1e-7 {
                break;
            }
        }

        let accepted = solved_any
            && last_inliers >= self.min_inliers
            && last_rmse.is_finite()
            && last_rmse < 0.075;
        if !accepted {
            return TrackingResult {
                pose: predicted_pose,
                initialized: false,
                tracked: false,
                inliers: last_inliers,
                rmse_m: last_rmse,
            };
        }

        if let Some(previous) = self.previous_pose {
            let dt = timestamp_s - previous.timestamp_s;
            if dt > 1e-3 && dt < 1.0 {
                candidate.linear_velocity =
                    ((candidate.pos() - previous.pos()) / dt as f32).to_array();
            }
        }
        candidate.timestamp_s = timestamp_s;
        self.store_reference(&current, candidate);
        TrackingResult {
            pose: candidate,
            initialized: false,
            tracked: true,
            inliers: last_inliers,
            rmse_m: last_rmse,
        }
    }

    fn key(&self, point: Vec3) -> CellKey {
        CellKey(
            (point.x / self.cell_size_m).floor() as i32,
            (point.y / self.cell_size_m).floor() as i32,
            (point.z / self.cell_size_m).floor() as i32,
        )
    }

    fn store_reference(&mut self, cloud: &[PointNormal], pose: Pose6DoF) {
        self.previous_world.clear();
        self.previous_world.reserve(cloud.len());
        for p in cloud {
            self.previous_world.push(PointNormal {
                point: pose.transform_point(p.point),
                normal: (pose.rot() * p.normal).normalize_or_zero(),
            });
        }
        self.previous_pose = Some(pose);
        self.grid.clear();
        for (index, p) in self.previous_world.iter().enumerate() {
            self.grid.entry(self.key(p.point)).or_default().push(index);
        }
    }

    fn normal_equations(
        &self,
        current: &[PointNormal],
        pose: Pose6DoF,
    ) -> Option<([[f64; 6]; 6], [f64; 6], usize, f64)> {
        let mut h = [[0.0_f64; 6]; 6];
        let mut b = [0.0_f64; 6];
        let mut inliers = 0usize;
        let mut squared_error = 0.0_f64;
        let radius_sq = self.max_correspondence_m * self.max_correspondence_m;
        let rotation = pose.rot();
        let translation = pose.pos();

        for source in current {
            let rotated = rotation * source.point;
            let world = rotated + translation;
            let base = self.key(world);
            let mut best: Option<(usize, f32)> = None;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(indices) =
                            self.grid
                                .get(&CellKey(base.0 + dx, base.1 + dy, base.2 + dz))
                        {
                            for &index in indices {
                                let distance =
                                    self.previous_world[index].point.distance_squared(world);
                                if distance <= radius_sq
                                    && best.is_none_or(|(_, old)| distance < old)
                                {
                                    best = Some((index, distance));
                                }
                            }
                        }
                    }
                }
            }
            let Some((index, _)) = best else {
                continue;
            };
            let target = self.previous_world[index];
            let n = target.normal;
            let residual = n.dot(world - target.point);
            if residual.abs() > 0.10 {
                continue;
            }
            let rotational_jacobian = rotated.cross(n);
            let j = [
                n.x,
                n.y,
                n.z,
                rotational_jacobian.x,
                rotational_jacobian.y,
                rotational_jacobian.z,
            ];
            let robust_weight = if residual.abs() <= 0.025 {
                1.0
            } else {
                0.025 / residual.abs()
            } as f64;
            let r = residual as f64;
            for row in 0..6 {
                b[row] -= robust_weight * j[row] as f64 * r;
                for col in 0..6 {
                    h[row][col] += robust_weight * j[row] as f64 * j[col] as f64;
                }
            }
            squared_error += (r * r) as f64;
            inliers += 1;
        }
        if inliers < self.min_inliers {
            return None;
        }
        // Small damping stabilizes noisy depth while pivot checks reject degenerate geometry.
        for i in 0..6 {
            h[i][i] += 1e-3;
        }
        Some((h, b, inliers, squared_error))
    }
}

fn build_cloud(depth: &[f32], k: CameraIntrinsics, stride: usize) -> Vec<PointNormal> {
    let w = k.width as usize;
    let h = k.height as usize;
    if w == 0 || h == 0 || depth.len() < w.saturating_mul(h) {
        return Vec::new();
    }
    let mut cloud = Vec::new();
    for y in (0..h.saturating_sub(stride)).step_by(stride) {
        for x in (0..w.saturating_sub(stride)).step_by(stride) {
            let d = depth[y * w + x];
            let dr = depth[y * w + x + stride];
            let dd = depth[(y + stride) * w + x];
            if !valid_depth(d) || !valid_depth(dr) || !valid_depth(dd) {
                continue;
            }
            if (dr - d).abs() > 0.12 || (dd - d).abs() > 0.12 {
                continue;
            }
            let p = k.unproject(x as f32, y as f32, d);
            let pr = k.unproject((x + stride) as f32, y as f32, dr);
            let pd = k.unproject(x as f32, (y + stride) as f32, dd);
            let mut normal = (pr - p).cross(pd - p).normalize_or_zero();
            if normal.length_squared() < 0.5 {
                continue;
            }
            if normal.dot(-p) < 0.0 {
                normal = -normal;
            }
            cloud.push(PointNormal { point: p, normal });
        }
    }
    cloud
}

fn valid_depth(depth: f32) -> bool {
    depth.is_finite() && (0.15..=8.0).contains(&depth)
}

fn clamp_length(v: Vec3, max: f32) -> Vec3 {
    let len = v.length();
    if len > max {
        v * (max / len)
    } else {
        v
    }
}

fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    let mut max_pivot = 0.0_f64;
    let mut min_pivot = f64::MAX;
    for col in 0..6 {
        let mut pivot = col;
        for row in (col + 1)..6 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        let value = a[pivot][col].abs();
        if value < 1e-9 {
            return None;
        }
        max_pivot = max_pivot.max(value);
        min_pivot = min_pivot.min(value);
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let divisor = a[col][col];
        for j in col..6 {
            a[col][j] /= divisor;
        }
        b[col] /= divisor;
        for row in 0..6 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for j in col..6 {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    if min_pivot / max_pivot.max(1e-12) < 1e-10 {
        return None;
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_frame_initializes_reference_without_claiming_motion() {
        let k = CameraIntrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 32.0,
            cy: 24.0,
            width: 64,
            height: 48,
        };
        let depth = vec![2.0; 64 * 48];
        let mut odometry = DepthOdometry::new();
        let result = odometry.track(&depth, k, Pose6DoF::default(), 0.0, 3);
        assert!(result.initialized);
        assert!(result.tracked);
        assert_eq!(result.pose.position, [0.0; 3]);
    }

    #[test]
    fn point_to_plane_solver_recovers_translation_from_orthogonal_surfaces() {
        let mut odometry = DepthOdometry::new();
        let mut reference = Vec::new();
        for a in -8..=8 {
            for b in -12..=12 {
                let y = a as f32 * 0.1;
                let z = b as f32 * 0.1;
                reference.push(PointNormal {
                    point: Vec3::new(-1.0, y, z),
                    normal: -Vec3::X,
                });
                reference.push(PointNormal {
                    point: Vec3::new(1.0, y, z),
                    normal: Vec3::X,
                });
                let x = a as f32 * 0.1;
                reference.push(PointNormal {
                    point: Vec3::new(x, -0.8, z),
                    normal: -Vec3::Y,
                });
                reference.push(PointNormal {
                    point: Vec3::new(x, 0.8, z),
                    normal: Vec3::Y,
                });
                reference.push(PointNormal {
                    point: Vec3::new(x, y, -1.2),
                    normal: -Vec3::Z,
                });
                reference.push(PointNormal {
                    point: Vec3::new(x, y, 1.2),
                    normal: Vec3::Z,
                });
            }
        }
        odometry.store_reference(&reference, Pose6DoF::default());

        let expected = Vec3::new(0.08, 0.03, -0.04);
        let current: Vec<PointNormal> = reference
            .iter()
            .map(|p| PointNormal {
                point: p.point - expected,
                normal: p.normal,
            })
            .collect();
        let (h, b, inliers, _) = odometry
            .normal_equations(&current, Pose6DoF::default())
            .unwrap();
        let delta = solve_6x6(h, b).unwrap();
        assert!(inliers > 100);
        assert!(
            (delta[0] as f32 - expected.x).abs() < 0.015,
            "x correction: {}",
            delta[0]
        );
        assert!(
            (delta[1] as f32 - expected.y).abs() < 0.015,
            "y correction: {}",
            delta[1]
        );
        assert!(
            (delta[2] as f32 - expected.z).abs() < 0.015,
            "z correction: {}",
            delta[2]
        );
    }

    fn synthetic_room_depth(camera_x: f32, k: CameraIntrinsics) -> Vec<f32> {
        let mut depth = vec![0.0_f32; (k.width * k.height) as usize];
        let origin = Vec3::new(camera_x, 1.5, 0.0);
        for y in 0..k.height as usize {
            for x in 0..k.width as usize {
                let ray = k.unproject(x as f32, y as f32, 1.0);
                let mut best = f32::MAX;
                for (axis, plane) in [
                    (0usize, -0.8_f32),
                    (0, 0.8),
                    (1, 0.0),
                    (1, 3.0),
                    (2, -4.0),
                    (2, 2.0),
                ] {
                    let o = [origin.x, origin.y, origin.z][axis];
                    let d = [ray.x, ray.y, ray.z][axis];
                    if d.abs() < 1e-5 {
                        continue;
                    }
                    let t = (plane - o) / d;
                    if t <= 0.15 || t >= best {
                        continue;
                    }
                    let hit = origin + ray * t;
                    if hit.x >= -0.81
                        && hit.x <= 0.81
                        && hit.y >= -0.01
                        && hit.y <= 3.01
                        && hit.z >= -4.01
                        && hit.z <= 2.01
                    {
                        best = t;
                    }
                }
                if best < f32::MAX {
                    depth[y * k.width as usize + x] = best;
                }
            }
        }
        depth
    }

    #[test]
    fn depth_odometry_tracks_translation_in_a_synthetic_room() {
        let k = CameraIntrinsics {
            fx: 90.0,
            fy: 90.0,
            cx: 48.0,
            cy: 36.0,
            width: 96,
            height: 72,
        };
        let first = synthetic_room_depth(0.0, k);
        let second = synthetic_room_depth(0.08, k);
        let mut odometry = DepthOdometry::new();
        let initial = odometry.track(&first, k, Pose6DoF::default(), 0.0, 3);
        assert!(initial.initialized);
        let moved = odometry.track(&second, k, Pose6DoF::default(), 0.033, 3);
        assert!(
            moved.tracked,
            "lost tracking: inliers={}, rmse={}",
            moved.inliers, moved.rmse_m
        );
        assert!(
            (moved.pose.position[0] - 0.08).abs() < 0.04,
            "estimated x={}",
            moved.pose.position[0]
        );
    }

    #[test]
    fn invalid_depth_does_not_initialize_tracking() {
        let k = CameraIntrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 32.0,
            cy: 24.0,
            width: 64,
            height: 48,
        };
        let depth = vec![f32::NAN; 64 * 48];
        let mut odometry = DepthOdometry::new();
        let result = odometry.track(&depth, k, Pose6DoF::default(), 0.0, 3);
        assert!(!result.initialized && !result.tracked);
    }
}
