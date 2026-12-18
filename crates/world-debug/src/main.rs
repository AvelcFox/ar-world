//! Full CLI runner & exporter for AR World Core.
//!
//! Usage:
//!   cargo run -p world-debug
//!   cargo run -p world-debug -- --export-obj out/room.obj
//!   cargo run -p world-debug -- --generate-sample-session out/sample_session
//!   cargo run -p world-debug -- --replay out/sample_session --export-obj out/replayed.obj

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use world_core::replay::RecordedSession;
use world_core::{WorldConfig, WorldEngine};
use world_map::WorldMap;
use world_math::{CameraIntrinsics, ImuSample, Pose6DoF, Quat, Vec3};

fn export_map_to_obj(map: &WorldMap, path: &Path) -> io::Result<(usize, usize)> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut file = fs::File::create(path)?;
    writeln!(file, "# Exported by AR World Core (world-debug)")?;
    writeln!(
        file,
        "# grid={}x{} resolution={}m",
        map.width_cells, map.height_cells, map.resolution_m
    )?;

    let mut v_idx = 1usize;
    let mut quads = 0usize;
    let half = map.resolution_m * 0.48;

    for gz in 0..map.height_cells {
        for gx in 0..map.width_cells {
            let cell = map.cell(gx, gz);
            let [cx, cz] = map.cell_to_world_center(gx, gz);

            // Emit horizontal quad for each confident floor layer.
            for layer in cell.active_layers() {
                if layer.confidence < 0.35 {
                    continue;
                }
                let y = layer.height_m;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx - half, y, cz - half)?;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx + half, y, cz - half)?;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx + half, y, cz + half)?;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx - half, y, cz + half)?;
                writeln!(
                    file,
                    "f {} {} {} {}",
                    v_idx,
                    v_idx + 1,
                    v_idx + 2,
                    v_idx + 3
                )?;
                v_idx += 4;
                quads += 1;
            }

            // Emit a simple vertical pillar quad pair for static wall cells.
            if cell.has_wall {
                let y0 = 0.0_f32;
                let y1 = 1.8_f32;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx - half, y0, cz)?;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx + half, y0, cz)?;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx + half, y1, cz)?;
                writeln!(file, "v {:.4} {:.4} {:.4}", cx - half, y1, cz)?;
                writeln!(
                    file,
                    "f {} {} {} {}",
                    v_idx,
                    v_idx + 1,
                    v_idx + 2,
                    v_idx + 3
                )?;
                v_idx += 4;
                quads += 1;
            }
        }
    }

    Ok((v_idx - 1, quads))
}

fn run_default_simulation(engine: &mut WorldEngine) {
    let intrinsics = CameraIntrinsics {
        fx: 500.0,
        fy: 500.0,
        cx: 320.0,
        cy: 240.0,
        width: 640,
        height: 480,
    };

    let total_steps = 25;
    for step in 0..total_steps {
        let t = step as f64 * 0.1;
        let user_z = 1.0 - (t as f32 * 0.6);
        let user_pos = Vec3::new(0.2, 1.55, user_z);

        engine.push_external_pose(Pose6DoF::from_pos_rot(user_pos, Quat::IDENTITY, t));

        for sub in 1..=5 {
            engine.push_imu(ImuSample {
                accel: [0.0, 9.80665, 0.0],
                gyro: [0.0, 0.0, 0.0],
                timestamp_s: t + sub as f64 * 0.01,
            });
        }

        engine.push_frame(&[], intrinsics, t);

        if step % 8 == 0 || step == total_steps - 1 {
            let (floor_cells, multi_cells, wall_cells) = engine.map_stats();
            let dyn_obs = engine.dynamic_obstacles();
            println!(
                "t={t:>4.1}s | user_z={user_z:>5.2}m | floors={floor_cells:>4} | multi={multi_cells:>3} | walls={wall_cells:>3} | dyn={} | breadcrumbs={}",
                dyn_obs.len(),
                engine.breadcrumbs().len(),
            );
        }
    }
}

fn print_diagnostics(engine: &WorldEngine) {
    println!("-------------------------------------------------------------");
    let low_layer = engine.query_floor(1.0, -1.6, 0.05);
    let high_layer = engine.query_floor(1.0, -1.6, 0.80);
    let curb = engine.query_floor(0.0, -3.1, 0.2);
    let unknown = engine.query_floor(5.0, 5.0, 0.0);
    let wall_dist_center = engine.query_wall_distance(0.0, -2.0);
    let wall_dist_near = engine.query_wall_distance(0.0, -3.8);

    println!(
        "Multi-layer check @ (1.0, -1.6): low={:.2}m ({:?}, found={}) | high={:.2}m ({:?}, found={})",
        low_layer.min_safe_y,
        low_layer.surface,
        low_layer.found,
        high_layer.min_safe_y,
        high_layer.surface,
        high_layer.found
    );
    println!(
        "Curb check        @ (0.0, -3.1): y={:.2}m ({:?}, found={})",
        curb.min_safe_y, curb.surface, curb.found
    );
    println!(
        "Unknown check     @ (5.0,  5.0): found={} (anti-fall guard active)",
        unknown.found
    );
    println!(
        "ESDF wall dist    : center={:.2}m | near_back_wall={:.2}m",
        wall_dist_center, wall_dist_near
    );

    if let Some(person) = engine.dynamic_obstacles().first() {
        let p_floor = engine.query_floor(person.pos[0], person.pos[2], 0.0);
        let p_wall_d = engine.query_wall_distance(person.pos[0], person.pos[2]);
        println!(
            "Dynamic person    @ ({:.2}, {:.2}): vx={:.2}m/s | floor_under_person={} | esdf_dist={:.2}m (no ghost wall)",
            person.pos[0], person.pos[2], person.velocity[0], p_floor.found, p_wall_d
        );
    }

    let step_ok = engine.resolve_step([0.0, 0.0, 0.0], [0.2, -0.4, -0.2], 0.3, 0.25);
    let step_wall = engine.resolve_step([0.0, 0.0, -3.5], [0.0, 0.0, -3.95], 0.3, 0.25);
    let step_void = engine.resolve_step([0.0, 0.0, 0.0], [5.0, 0.0, 5.0], 0.3, 0.25);
    println!(
        "Safe-step checks  : floor={:?} (y={:.2}m) | wall={:?} | void={:?}",
        step_ok.status, step_ok.resolved_pos[1], step_wall.status, step_void.status
    );

    let occ = engine.occlusion();
    println!(
        "Occlusion buffer  : {}x{} ({} depth samples)",
        occ.width,
        occ.height,
        occ.depth_m.len()
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut export_obj_path: Option<String> = None;
    let mut replay_dir: Option<String> = None;
    let mut gen_sample_dir: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--export-obj" => {
                export_obj_path = args.get(i + 1).cloned();
                i += 2;
            }
            "--replay" => {
                replay_dir = args.get(i + 1).cloned();
                i += 2;
            }
            "--generate-sample-session" => {
                gen_sample_dir = args.get(i + 1).cloned();
                i += 2;
            }
            _ => i += 1,
        }
    }

    if let Some(dir) = gen_sample_dir {
        let path = Path::new(&dir);
        RecordedSession::write_sample_session(path, 2.5)?;
        println!("Generated sample session in {}", path.display());
        if replay_dir.is_none() && export_obj_path.is_none() {
            return Ok(());
        }
    }

    let mut engine = WorldEngine::with_mock_backend(WorldConfig::default());
    println!("AR World Core — debug runner");
    println!("Backend: {}", engine.backend_name());
    println!("-------------------------------------------------------------");

    if let Some(dir) = replay_dir {
        let path = Path::new(&dir);
        let session = RecordedSession::load_from_dir(path)?;
        let count = engine.replay_session(&session);
        println!(
            "Replayed {} frames, {} IMU samples, {} poses from {}",
            count,
            session.imu.len(),
            session.poses.len(),
            path.display()
        );
    } else {
        run_default_simulation(&mut engine);
    }

    print_diagnostics(&engine);

    if let Some(out) = export_obj_path {
        let path = Path::new(&out);
        let (verts, quads) = export_map_to_obj(engine.map(), path)?;
        println!(
            "Exported 3D map OBJ: {} ({} vertices, {} quads)",
            path.display(),
            verts,
            quads
        );
    }

    Ok(())
}
