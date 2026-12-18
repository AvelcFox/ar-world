//! Core math types shared across AR World Core.
//!
//! Coordinate convention: Right-handed, Y-up, meters.
//! - `+X` = right
//! - `+Y` = up (anti-gravity)
//! - `-Z` = forward

pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};

/// 6DoF camera or device pose in world space.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose6DoF {
    pub position: [f32; 3],
    /// Quaternion `(x, y, z, w)`.
    pub rotation: [f32; 4],
    /// Linear velocity in m/s in world space.
    pub linear_velocity: [f32; 3],
    /// Monotonic timestamp in seconds.
    pub timestamp_s: f64,
}

impl Default for Pose6DoF {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0, 0.0, 0.0],
            timestamp_s: 0.0,
        }
    }
}

impl Pose6DoF {
    pub fn from_pos_rot(position: Vec3, rotation: Quat, timestamp_s: f64) -> Self {
        let q = rotation.normalize();
        Self {
            position: position.to_array(),
            rotation: [q.x, q.y, q.z, q.w],
            linear_velocity: [0.0, 0.0, 0.0],
            timestamp_s,
        }
    }

    pub fn pos(&self) -> Vec3 {
        Vec3::from_array(self.position)
    }

    pub fn rot(&self) -> Quat {
        Quat::from_xyzw(
            self.rotation[0],
            self.rotation[1],
            self.rotation[2],
            self.rotation[3],
        )
        .normalize()
    }

    pub fn velocity(&self) -> Vec3 {
        Vec3::from_array(self.linear_velocity)
    }

    /// Predict pose forward by `dt_s` using constant velocity.
    pub fn predict(&self, dt_s: f32) -> Self {
        let next_pos = self.pos() + self.velocity() * dt_s;
        Self {
            position: next_pos.to_array(),
            rotation: self.rotation,
            linear_velocity: self.linear_velocity,
            timestamp_s: self.timestamp_s + dt_s as f64,
        }
    }

    /// Transform a point from camera/local space into world space.
    pub fn transform_point(&self, local_point: Vec3) -> Vec3 {
        self.pos() + self.rot() * local_point
    }
}

/// Pinhole camera intrinsics for a frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraIntrinsics {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub width: u32,
    pub height: u32,
}

impl CameraIntrinsics {
    /// Unproject a pixel coordinate `(u, v)` with depth `z_m` into camera space (`-Z` forward).
    pub fn unproject(&self, u: f32, v: f32, z_m: f32) -> Vec3 {
        let x = (u - self.cx) * z_m / self.fx;
        let y = -(v - self.cy) * z_m / self.fy;
        Vec3::new(x, y, -z_m)
    }
}

/// Raw IMU sample (accelerometer + gyroscope) in device coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuSample {
    /// Linear acceleration in m/s² (including gravity).
    pub accel: [f32; 3],
    /// Angular velocity in rad/s.
    pub gyro: [f32; 3],
    /// Monotonic timestamp in seconds.
    pub timestamp_s: f64,
}

/// Simple IMU orientation/velocity tracker for low-latency prediction between frames.
#[derive(Clone, Debug)]
pub struct ImuPredictor {
    latest_pose: Pose6DoF,
    last_imu_ts: Option<f64>,
    gravity: Vec3,
}

impl Default for ImuPredictor {
    fn default() -> Self {
        Self {
            latest_pose: Pose6DoF::default(),
            last_imu_ts: None,
            gravity: Vec3::new(0.0, -9.80665, 0.0),
        }
    }
}

impl ImuPredictor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Anchor predictor to a confirmed 6DoF pose from VIO/ARKit/external tracker.
    pub fn set_anchor_pose(&mut self, pose: Pose6DoF) {
        self.latest_pose = pose;
        self.last_imu_ts = Some(pose.timestamp_s);
    }

    /// Integrate a single IMU sample to keep orientation and position responsive at 200-400 Hz.
    pub fn push_imu(&mut self, sample: ImuSample) {
        let Some(prev_ts) = self.last_imu_ts else {
            self.last_imu_ts = Some(sample.timestamp_s);
            return;
        };
        let dt = (sample.timestamp_s - prev_ts) as f32;
        if !(0.0..=0.2).contains(&dt) {
            self.last_imu_ts = Some(sample.timestamp_s);
            return;
        }

        let omega = Vec3::from_array(sample.gyro);
        let angle = omega.length() * dt;
        let mut rot = self.latest_pose.rot();
        if angle > 1e-6 {
            let axis = omega / omega.length();
            let dq = Quat::from_axis_angle(axis, angle);
            rot = (rot * dq).normalize();
        }

        let accel_world = rot * Vec3::from_array(sample.accel) + self.gravity;
        let vel = self.latest_pose.velocity() + accel_world * dt;
        let pos = self.latest_pose.pos() + vel * dt;

        self.latest_pose = Pose6DoF {
            position: pos.to_array(),
            rotation: [rot.x, rot.y, rot.z, rot.w],
            linear_velocity: vel.to_array(),
            timestamp_s: sample.timestamp_s,
        };
        self.last_imu_ts = Some(sample.timestamp_s);
    }

    pub fn latest_pose(&self) -> Pose6DoF {
        self.latest_pose
    }
}

/// Classify a world-space surface normal into a coarse slope category.
pub fn normal_up_dot(normal: Vec3) -> f32 {
    normal.normalize_or_zero().dot(Vec3::Y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unproject_center_points_forward() {
        let intrinsics = CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            width: 640,
            height: 480,
        };
        let p = intrinsics.unproject(320.0, 240.0, 2.0);
        assert!((p.x).abs() < 1e-5);
        assert!((p.y).abs() < 1e-5);
        assert!((p.z + 2.0).abs() < 1e-5);
    }

    #[test]
    fn imu_predictor_rotates_with_gyro() {
        let mut pred = ImuPredictor::new();
        pred.set_anchor_pose(Pose6DoF::default());
        pred.push_imu(ImuSample {
            accel: [0.0, 9.80665, 0.0],
            gyro: [0.0, std::f32::consts::FRAC_PI_2, 0.0],
            timestamp_s: 0.1,
        });
        let q = pred.latest_pose().rot();
        let rotated = q * Vec3::Z;
        assert!(
            rotated.x > 0.1,
            "expected positive yaw rotation, got {rotated:?}"
        );
    }
}
