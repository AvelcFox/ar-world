//! C ABI boundary for AR World Core.
//!
//! Allows Unity, Unreal, Godot, Swift (iOS), Kotlin (Android), and C/C++ hosts
//! to consume the universal Rust engine without platform-specific coupling.

use std::slice;

use world_core::{StepResolution, StepStatus, WorldConfig, WorldEngine};
use world_map::{Breadcrumb, DynamicObstacle, FloorLayer, FloorQueryResult, SurfaceType};
use world_math::{CameraIntrinsics, ImuSample, Pose6DoF};

/// Opaque handle to a running `WorldEngine`.
pub struct WorldHandle(WorldEngine);

/// Compact map statistics exposed over C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldMapStats {
    pub floor_cells: u32,
    pub multi_layer_cells: u32,
    pub wall_cells: u32,
}

/// Create a new `WorldEngine` instance with default settings and mock perception.
///
/// # Safety
/// Caller must eventually release the returned handle with `world_destroy`.
#[no_mangle]
pub extern "C" fn world_create_default() -> *mut WorldHandle {
    let engine = WorldEngine::with_mock_backend(WorldConfig::default());
    Box::into_raw(Box::new(WorldHandle(engine)))
}

/// Create a new `WorldEngine` instance with an explicit `WorldConfig`.
///
/// # Safety
/// Caller must eventually release the returned handle with `world_destroy`.
#[no_mangle]
pub extern "C" fn world_create_with_config(config: WorldConfig) -> *mut WorldHandle {
    let engine = WorldEngine::with_mock_backend(config);
    Box::into_raw(Box::new(WorldHandle(engine)))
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
    if let Some(h) = unsafe { handle.as_mut() } {
        h.0.push_imu(sample);
    }
}

/// Push an external 6DoF pose (e.g. from ARKit, ARCore, or OpenXR).
///
/// # Safety
/// `handle` must be a valid pointer to a `WorldHandle`.
#[no_mangle]
pub unsafe extern "C" fn world_push_external_pose(handle: *mut WorldHandle, pose: Pose6DoF) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.0.push_external_pose(pose);
    }
}

/// Push an RGB camera frame into the engine.
///
/// # Safety
/// `handle` must be a valid pointer. If `rgb_len > 0`, `rgb_ptr` must be valid for `rgb_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn world_push_frame(
    handle: *mut WorldHandle,
    rgb_ptr: *const u8,
    rgb_len: usize,
    intrinsics: CameraIntrinsics,
    timestamp_s: f64,
) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let bytes = if !rgb_ptr.is_null() && rgb_len > 0 {
        unsafe { slice::from_raw_parts(rgb_ptr, rgb_len) }
    } else {
        &[]
    };
    h.0.push_frame(bytes, intrinsics, timestamp_s);
}

/// Query the latest predicted 6DoF pose.
///
/// # Safety
/// `handle` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn world_get_pose(handle: *const WorldHandle) -> Pose6DoF {
    match unsafe { handle.as_ref() } {
        Some(h) => h.0.latest_pose(),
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
        Some(h) => h.0.query_floor(x, z, reference_y),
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
    let layers = h.0.query_layers(x, z);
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
        Some(h) => h.0.resolve_step(cur, dst, max_step_up_m, agent_radius_m),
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
        Some(h) => h.0.query_wall_distance(x, z),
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
    let list = h.0.dynamic_obstacles();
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
    let list = h.0.breadcrumbs();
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
    let occ = h.0.occlusion();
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
    let depth = &h.0.occlusion().depth_m;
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
            let (floor_cells, multi_layer_cells, wall_cells) = h.0.map_stats();
            WorldMapStats {
                floor_cells: floor_cells as u32,
                multi_layer_cells: multi_layer_cells as u32,
                wall_cells: wall_cells as u32,
            }
        }
        None => WorldMapStats::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

            let mut layers = [FloorLayer::default(); 3];
            let layer_count = world_get_layers_at(handle, 1.0, -1.6, layers.as_mut_ptr(), 3);
            assert_eq!(layer_count, 2);

            let cur = [0.0_f32, 0.0, 0.0];
            let dst = [5.0_f32, 0.0, 5.0];
            let step = world_resolve_step(handle, cur.as_ptr(), dst.as_ptr(), 0.3, 0.25);
            assert_eq!(step.status, StepStatus::BlockedUnknown);

            let stats = world_get_map_stats(handle);
            assert!(stats.floor_cells > 0);
            assert!(stats.multi_layer_cells > 0);
            assert!(stats.wall_cells > 0);

            let mut w = 0u32;
            let mut h = 0u32;
            world_get_occlusion_dims(handle, &mut w, &mut h);
            assert!(w > 0 && h > 0);

            let bc_count = world_get_breadcrumbs(handle, std::ptr::null_mut(), 0);
            assert!(bc_count >= 1);

            world_destroy(handle);
        }
    }
}
