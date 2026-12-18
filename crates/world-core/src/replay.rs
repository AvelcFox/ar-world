//! Synchronous session replay loader & sample generator.
//!
//! Matches the format documented in `tools/recorder-notes.md`:
//! - `frames.csv`: `timestamp_s,frame_idx,fx,fy,cx,cy,width,height`
//! - `imu.csv`:    `timestamp_s,ax,ay,az,gx,gy,gz`
//! - `poses.csv`:  `timestamp_s,px,py,pz,qx,qy,qz,qw` (optional)

use std::fs;
use std::io;
use std::path::Path;

use world_math::{CameraIntrinsics, ImuSample, Pose6DoF};

#[derive(Clone, Debug)]
pub struct RecordedFrameMeta {
    pub timestamp_s: f64,
    pub frame_idx: u64,
    pub intrinsics: CameraIntrinsics,
}

#[derive(Clone, Debug, Default)]
pub struct RecordedSession {
    pub frames: Vec<RecordedFrameMeta>,
    pub imu: Vec<ImuSample>,
    pub poses: Vec<Pose6DoF>,
}

impl RecordedSession {
    pub fn load_from_dir(dir: &Path) -> io::Result<Self> {
        let frames_txt = fs::read_to_string(dir.join("frames.csv"))?;
        let imu_txt = fs::read_to_string(dir.join("imu.csv")).unwrap_or_default();
        let poses_txt = fs::read_to_string(dir.join("poses.csv")).unwrap_or_default();

        let mut frames = Vec::new();
        for (idx, line) in frames_txt.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || (idx == 0 && line.starts_with("timestamp")) {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() < 8 {
                continue;
            }
            if let (Ok(ts), Ok(fidx), Ok(fx), Ok(fy), Ok(cx), Ok(cy), Ok(w), Ok(h)) = (
                parts[0].trim().parse::<f64>(),
                parts[1].trim().parse::<u64>(),
                parts[2].trim().parse::<f32>(),
                parts[3].trim().parse::<f32>(),
                parts[4].trim().parse::<f32>(),
                parts[5].trim().parse::<f32>(),
                parts[6].trim().parse::<u32>(),
                parts[7].trim().parse::<u32>(),
            ) {
                frames.push(RecordedFrameMeta {
                    timestamp_s: ts,
                    frame_idx: fidx,
                    intrinsics: CameraIntrinsics {
                        fx,
                        fy,
                        cx,
                        cy,
                        width: w,
                        height: h,
                    },
                });
            }
        }

        let mut imu = Vec::new();
        for (idx, line) in imu_txt.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || (idx == 0 && line.starts_with("timestamp")) {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() < 7 {
                continue;
            }
            if let (Ok(ts), Ok(ax), Ok(ay), Ok(az), Ok(gx), Ok(gy), Ok(gz)) = (
                parts[0].trim().parse::<f64>(),
                parts[1].trim().parse::<f32>(),
                parts[2].trim().parse::<f32>(),
                parts[3].trim().parse::<f32>(),
                parts[4].trim().parse::<f32>(),
                parts[5].trim().parse::<f32>(),
                parts[6].trim().parse::<f32>(),
            ) {
                imu.push(ImuSample {
                    accel: [ax, ay, az],
                    gyro: [gx, gy, gz],
                    timestamp_s: ts,
                });
            }
        }

        let mut poses = Vec::new();
        for (idx, line) in poses_txt.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || (idx == 0 && line.starts_with("timestamp")) {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() < 8 {
                continue;
            }
            if let (Ok(ts), Ok(px), Ok(py), Ok(pz), Ok(qx), Ok(qy), Ok(qz), Ok(qw)) = (
                parts[0].trim().parse::<f64>(),
                parts[1].trim().parse::<f32>(),
                parts[2].trim().parse::<f32>(),
                parts[3].trim().parse::<f32>(),
                parts[4].trim().parse::<f32>(),
                parts[5].trim().parse::<f32>(),
                parts[6].trim().parse::<f32>(),
                parts[7].trim().parse::<f32>(),
            ) {
                poses.push(Pose6DoF {
                    position: [px, py, pz],
                    rotation: [qx, qy, qz, qw],
                    linear_velocity: [0.0, 0.0, 0.0],
                    timestamp_s: ts,
                });
            }
        }

        Ok(Self { frames, imu, poses })
    }

    /// Generate a valid synthetic sample session folder for testing replay without a phone.
    pub fn write_sample_session(dir: &Path, duration_s: f64) -> io::Result<()> {
        fs::create_dir_all(dir)?;

        let mut frames_csv = String::from("timestamp_s,frame_idx,fx,fy,cx,cy,width,height\n");
        let mut imu_csv = String::from("timestamp_s,ax,ay,az,gx,gy,gz\n");
        let mut poses_csv = String::from("timestamp_s,px,py,pz,qx,qy,qz,qw\n");

        let frame_steps = (duration_s * 10.0).round() as usize;
        for i in 0..=frame_steps {
            let t = i as f64 * 0.1;
            let z = 1.0 - t as f32 * 0.5;
            frames_csv.push_str(&format!("{t:.4},{i},500.0,500.0,320.0,240.0,640,480\n"));
            poses_csv.push_str(&format!("{t:.4},0.2000,1.5500,{z:.4},0.0,0.0,0.0,1.0\n"));
        }

        let imu_steps = (duration_s * 100.0).round() as usize;
        for i in 0..=imu_steps {
            let t = i as f64 * 0.01;
            imu_csv.push_str(&format!("{t:.4},0.0,9.80665,0.0,0.0,0.0,0.0\n"));
        }

        fs::write(dir.join("frames.csv"), frames_csv)?;
        fs::write(dir.join("imu.csv"), imu_csv)?;
        fs::write(dir.join("poses.csv"), poses_csv)?;
        Ok(())
    }
}
