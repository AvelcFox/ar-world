//! C ABI boundary for AR World Core.
//!
//! Allows Unity, Unreal, Godot, Swift (iOS), Kotlin (Android), and C/C++ hosts
//! to consume the universal Rust engine without platform-specific coupling.

use std::{slice, sync::Mutex};

use world_core::{StepResolution, StepStatus, WorldConfig, WorldEngine};
use world_map::{Breadcrumb, DynamicObstacle, FloorLayer, FloorQueryResult, SurfaceType};
use world_math::{CameraIntrinsics, ImuSample, Pose6DoF};
use world_perception::NoopPerceptionBackend;

/// Opaque handle to a running `WorldEngine`.
pub struct WorldHandle(Mutex<WorldEngine>);

/// Compact map statistics exposed over C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldMapStats {
    pub floor_cells: u32,
    pub multi_layer_cells: u32,
    pub wall_cells: u32,
    pub voxel_count: u32,
}

/// Create a new `WorldEngine` instance with default settings and an empty production backend.
///
/// # Safety
/// Caller must eventually release the returned handle with `world_destroy`.
#[no_mangle]
pub extern "C" fn world_create_default() -> *mut WorldHandle {
    let engine = WorldEngine::new_default();
    Box::into_raw(Box::new(WorldHandle(Mutex::new(engine))))
}

/// Create a new `WorldEngine` instance with an explicit `WorldConfig` and no synthetic perception.
///
/// # Safety
/// Caller must eventually release the returned handle with `world_destroy`.
#[no_mangle]
pub extern "C" fn world_create_with_config(config: WorldConfig) -> *mut WorldHandle {
    let engine = WorldEngine::new(config, Box::new(NoopPerceptionBackend));
    Box::into_raw(Box::new(WorldHandle(Mutex::new(engine))))
}

/// Destroy a `WorldEngine` handle created by `world_create_*`.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `world_create_*`
/// that has not yet been destroyed.
#[no_mangle]
pub unsafe extern "C" fn world_destroy(handle: *mut WorldHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Push a high-frequency IMU sample into the engine.
///
/// # Safety
/// `handle` must be a valid pointer to a `WorldHandle`.
#[no_mangle]
pub unsafe extern "C" fn world_push_imu(handle: *mut WorldHandle, sample: ImuSample) {
    if let Some(h) = unsafe { handle.as_ref() } {
        if let Ok(mut engine) = h.0.lock() {
            engine.push_imu(sample);
        }
    }
}

/// Push an external 6DoF pose (e.g. from ARKit, ARCore, or OpenXR).
///
/// # Safety
/// `handle` must be a valid pointer to a `WorldHandle`.
#[no_mangle]
pub unsafe extern "C" fn world_push_external_pose(handle: *mut WorldHandle, pose: Pose6DoF) {
    if let Some(h) = unsafe { handle.as_ref() } {
        if let Ok(mut engine) = h.0.lock() {
            engine.push_external_pose(pose);
        }
    }
}

/// Push a packed Gray8 camera frame into the engine.
///
/// # Safety
/// `handle` must be valid. The byte buffer must contain at least width*height luma bytes.
#[no_mangle]
pub unsafe extern "C" fn world_push_frame(
    handle: *mut WorldHandle,
    gray_ptr: *const u8,
    gray_len: usize,
    intrinsics: CameraIntrinsics,
    timestamp_s: f64,
) {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return;
    };
    let bytes = if !gray_ptr.is_null() && gray_len > 0 {
        unsafe { slice::from_raw_parts(gray_ptr, gray_len) }
    } else {
        &[]
    };
    if let Ok(mut engine) = h.0.lock() {
        engine.push_frame(bytes, intrinsics, timestamp_s);
    }
}

/// Explicit Gray8 alias for new platform adapters.
#[no_mangle]
pub unsafe extern "C" fn world_push_gray_frame(
    handle: *mut WorldHandle,
    gray_ptr: *const u8,
    gray_len: usize,
    intrinsics: CameraIntrinsics,
    timestamp_s: f64,
) {
    unsafe {
        world_push_frame(handle, gray_ptr, gray_len, intrinsics, timestamp_s);
    }
}

/// Push a raw metric depth image into the 3D mapper.
/// Depth values are camera-space Z in meters and must contain width*height floats.
///
/// # Safety
/// `handle` must be valid and `depth_ptr` must reference `depth_len` readable floats.
#[no_mangle]
pub unsafe extern "C" fn world_push_depth_frame(
    handle: *mut WorldHandle,
    depth_ptr: *const f32,
    depth_len: usize,
    intrinsics: CameraIntrinsics,
    timestamp_s: f64,
    stride: usize,
) -> usize {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if depth_ptr.is_null() || depth_len == 0 {
        return 0;
    }
    let depth = unsafe { slice::from_raw_parts(depth_ptr, depth_len) };
    match h.0.lock() {
        Ok(mut engine) => engine.push_depth_frame(depth, intrinsics, timestamp_s, stride),
        Err(_) => 0,
    }
}

/// Query the latest predicted 6DoF pose.
///
/// # Safety
/// `handle` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn world_get_pose(handle: *const WorldHandle) -> Pose6DoF {
    match unsafe { handle.as_ref() } {
        Some(h) => {
            h.0.lock()
                .map(|engine| engine.latest_pose())
                .unwrap_or_default()
        }
        None => Pose6DoF::default(),
    }
}

/// Query the closest confident floor layer near `reference_y`.
///
/// # Safety
/// `handle` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn world_query_floor(
    handle: *const WorldHandle,
    x: f32,
    z: f32,
    reference_y: f32,
) -> FloorQueryResult {
    match unsafe { handle.as_ref() } {
        Some(h) => {
            h.0.lock()
                .map(|engine| engine.query_floor(x, z, reference_y))
                .unwrap_or_default()
        }
        None => FloorQueryResult::default(),
    }
}

/// Copy all floor layers at `(x, z)` into `out_buf` (sorted lowest to highest).
/// Returns total number of layers available at that cell.
///
/// # Safety
/// `handle` must be valid. If `out_buf` is non-null, it must hold `max_count` `FloorLayer` entries.
#[no_mangle]
pub unsafe extern "C" fn world_get_layers_at(
    handle: *const WorldHandle,
    x: f32,
    z: f32,
    out_buf: *mut FloorLayer,
    max_count: usize,
) -> usize {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let Ok(engine) = h.0.lock() else {
        return 0;
    };
    let layers = engine.query_layers(x, z);
    if !out_buf.is_null() && max_count > 0 {
        let to_copy = layers.len().min(max_count);
        unsafe {
            std::ptr::copy_nonoverlapping(layers.as_ptr(), out_buf, to_copy);
        }
    }
    layers.len()
}

/// Resolve a character movement step with anti-fall, wall, and dynamic obstacle protection.
///
/// # Safety
/// `handle` must be a valid pointer. `current_pos` and `desired_pos` must point to 3 `f32` values each.
#[no_mangle]
pub unsafe extern "C" fn world_resolve_step(
    handle: *const WorldHandle,
    current_pos: *const f32,
    desired_pos: *const f32,
    max_step_up_m: f32,
    agent_radius_m: f32,
) -> StepResolution {
    if current_pos.is_null() || desired_pos.is_null() {
        return StepResolution {
            status: StepStatus::BlockedUnknown,
            resolved_pos: [0.0, 0.0, 0.0],
            surface: SurfaceType::Unknown,
            floor_confidence: 0.0,
            requires_drop_down: false,
        };
    }
    let cur = unsafe { [(*current_pos), *current_pos.add(1), *current_pos.add(2)] };
    let dst = unsafe { [(*desired_pos), *desired_pos.add(1), *desired_pos.add(2)] };
    match unsafe { handle.as_ref() } {
        Some(h) => {
            h.0.lock()
                .map(|engine| engine.resolve_step(cur, dst, max_step_up_m, agent_radius_m))
                .unwrap_or(StepResolution {
                    status: StepStatus::BlockedUnknown,
                    resolved_pos: cur,
                    surface: SurfaceType::Unknown,
                    floor_confidence: 0.0,
                    requires_drop_down: false,
                })
        }
        None => StepResolution {
            status: StepStatus::BlockedUnknown,
            resolved_pos: cur,
            surface: SurfaceType::Unknown,
            floor_confidence: 0.0,
            requires_drop_down: false,
        },
    }
}

/// Query approximate distance in meters to the nearest static wall or obstacle.
///
/// # Safety
/// `handle` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn world_query_wall_distance(
    handle: *const WorldHandle,
    x: f32,
    z: f32,
) -> f32 {
    match unsafe { handle.as_ref() } {
        Some(h) => {
            h.0.lock()
                .map(|engine| engine.query_wall_distance(x, z))
                .unwrap_or(0.0)
        }
        None => 0.0,
    }
}

/// Copy up to `max_count` dynamic obstacles into `out_buf` and return the total available count.
///
/// # Safety
/// `handle` must be valid. If `out_buf` is non-null, it must have space for `max_count` items.
#[no_mangle]
pub unsafe extern "C" fn world_get_dynamic_obstacles(
    handle: *const WorldHandle,
    out_buf: *mut DynamicObstacle,
    max_count: usize,
) -> usize {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let Ok(engine) = h.0.lock() else {
        return 0;
    };
    let list = engine.dynamic_obstacles();
    if !out_buf.is_null() && max_count > 0 {
        let to_copy = list.len().min(max_count);
        unsafe {
            std::ptr::copy_nonoverlapping(list.as_ptr(), out_buf, to_copy);
        }
    }
    list.len()
}

/// Copy up to `max_count` verified user breadcrumbs into `out_buf`.
///
/// # Safety
/// `handle` must be valid. If `out_buf` is non-null, it must have space for `max_count` items.
#[no_mangle]
pub unsafe extern "C" fn world_get_breadcrumbs(
    handle: *const WorldHandle,
    out_buf: *mut Breadcrumb,
    max_count: usize,
) -> usize {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let Ok(engine) = h.0.lock() else {
        return 0;
    };
    let list = engine.breadcrumbs();
    if !out_buf.is_null() && max_count > 0 {
        let to_copy = list.len().min(max_count);
        unsafe {
            std::ptr::copy_nonoverlapping(list.as_ptr(), out_buf, to_copy);
        }
    }
    list.len()
}

/// Read the dimensions of the latest occlusion buffer.
///
/// # Safety
/// `handle` must be valid. Non-null `out_width` / `out_height` must be writable.
#[no_mangle]
pub unsafe extern "C" fn world_get_occlusion_dims(
    handle: *const WorldHandle,
    out_width: *mut u32,
    out_height: *mut u32,
) {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return;
    };
    let Ok(engine) = h.0.lock() else {
        return;
    };
    let occ = engine.occlusion();
    if !out_width.is_null() {
        unsafe { *out_width = occ.width };
    }
    if !out_height.is_null() {
        unsafe { *out_height = occ.height };
    }
}

/// Copy the latest linear depth occlusion buffer (meters) into `out_depth`.
/// Returns total float count in the buffer.
///
/// # Safety
/// `handle` must be valid. If `out_depth` is non-null, it must hold `max_floats` floats.
#[no_mangle]
pub unsafe extern "C" fn world_copy_occlusion_depth(
    handle: *const WorldHandle,
    out_depth: *mut f32,
    max_floats: usize,
) -> usize {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let Ok(engine) = h.0.lock() else {
        return 0;
    };
    let depth = &engine.occlusion().depth_m;
    if !out_depth.is_null() && max_floats > 0 {
        let to_copy = depth.len().min(max_floats);
        unsafe {
            std::ptr::copy_nonoverlapping(depth.as_ptr(), out_depth, to_copy);
        }
    }
    depth.len()
}

/// Return summary counts for the current local world map.
///
/// # Safety
/// `handle` must be valid.
#[no_mangle]
pub unsafe extern "C" fn world_get_map_stats(handle: *const WorldHandle) -> WorldMapStats {
    match unsafe { handle.as_ref() } {
        Some(h) => {
            let Ok(engine) = h.0.lock() else {
                return WorldMapStats::default();
            };
            let (floor_cells, multi_layer_cells, wall_cells) = engine.map_stats();
            WorldMapStats {
                floor_cells: floor_cells as u32,
                multi_layer_cells: multi_layer_cells as u32,
                wall_cells: wall_cells as u32,
                voxel_count: engine.voxel_map().voxel_count().min(u32::MAX as usize) as u32,
            }
        }
        None => WorldMapStats::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_handle_serializes_concurrent_sensor_and_query_calls() {
        let handle = world_create_default();
        let address = handle as usize;
        let workers: Vec<_> = (0..4)
            .map(|worker| {
                std::thread::spawn(move || {
                    let ptr = address as *mut WorldHandle;
                    for i in 0..100 {
                        let sample = ImuSample {
                            accel: [0.0, 9.80665, 0.0],
                            gyro: [0.0, 0.001, 0.0],
                            timestamp_s: (worker * 100 + i) as f64 * 0.001,
                        };
                        unsafe {
                            world_push_imu(ptr, sample);
                        }
                        let _ = unsafe { world_get_pose(ptr) };
                        let _ = unsafe { world_get_map_stats(ptr) };
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        unsafe {
            world_destroy(handle);
        }
    }

    #[test]
    fn ffi_lifecycle_roundtrip() {
        unsafe {
            let handle = world_create_default();
            assert!(!handle.is_null());

            let pose = Pose6DoF {
                position: [0.0, 1.55, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                linear_velocity: [0.0, 0.0, 0.0],
                timestamp_s: 0.0,
            };
            world_push_external_pose(handle, pose);

            let intrinsics = CameraIntrinsics {
                fx: 500.0,
                fy: 500.0,
                cx: 320.0,
                cy: 240.0,
                width: 640,
                height: 480,
            };
            world_push_frame(handle, std::ptr::null(), 0, intrinsics, 0.0);

            let depth_intrinsics = CameraIntrinsics {
                fx: 32.0,
                fy: 32.0,
                cx: 8.0,
                cy: 8.0,
                width: 16,
                height: 16,
            };
            let depth = [2.0_f32; 16 * 16];
            let integrated = world_push_depth_frame(
                handle,
                depth.as_ptr(),
                depth.len(),
                depth_intrinsics,
                0.1,
                2,
            );
            assert!(integrated > 0);

            let mut layers = [FloorLayer::default(); 3];
            let layer_count = world_get_layers_at(handle, 1.0, -1.6, layers.as_mut_ptr(), 3);
            assert_eq!(layer_count, 0);

            let cur = [0.0_f32, 0.0, 0.0];
            let dst = [5.0_f32, 0.0, 5.0];
            let step = world_resolve_step(handle, cur.as_ptr(), dst.as_ptr(), 0.3, 0.25);
            assert_eq!(step.status, StepStatus::BlockedUnknown);

            let stats = world_get_map_stats(handle);
            assert!(stats.floor_cells >= 1);
            assert!(stats.multi_layer_cells <= stats.floor_cells);
            assert!(stats.wall_cells > 0);
            assert!(stats.voxel_count > 0);

            let mut w = 0u32;
            let mut h = 0u32;
            world_get_occlusion_dims(handle, &mut w, &mut h);
            assert_eq!((w, h), (16, 16));

            let bc_count = world_get_breadcrumbs(handle, std::ptr::null_mut(), 0);
            assert!(bc_count >= 1);

            world_destroy(handle);
        }
    }
}
