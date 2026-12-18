# AR World Core — architecture and implementation status

## Goal

Build a device-independent spatial runtime that consumes sensor measurements and owns its localization, reconstruction, scene representation, and queries. A platform SDK may expose camera buffers, depth measurements, IMU samples, calibration, and timestamps; it must not supply a finished world mesh or plane map to the core.

## Runtime pipeline

1. **Platform adapters** — deliver packed Gray8 camera frames, optional metric depth maps, accelerometer/gyroscope samples, camera intrinsics, sensor timestamps, and camera↔IMU extrinsics.
2. **Time synchronization** — all measurements are mapped to one monotonic clock. Camera and IMU calibration is part of the adapter contract, not inferred from arbitrary device orientation.
3. **Localization** — IMU propagation predicts pose between frames. The current native backend aligns depth point clouds with robust point-to-plane ICP and corrects the prediction. Tracking quality gates map integration: a failed pose estimate must never be written into the map.
4. **3D reconstruction** — raw depth is integrated into a sparse TSDF volume. The navigation heightmap/2D ESDF is a derived query layer, not the canonical world representation.
5. **Perception** — geometry and semantic inference are separate. Dynamic objects are tracked separately and do not become permanent static surfaces.
6. **Consumers** — Unity/Unreal/Godot/iOS/Android clients query pose, map, occlusion, floor, obstacle, and safe movement data through the C ABI.

## Explicit non-dependencies

- No ARKit `ARPlaneAnchor` or plane detection.
- No ARKit/ARCore scene mesh or platform world map.
- No platform-generated pose is fed into the current iOS core path. ARKit camera pose is only recorded in optional evaluation sessions as a reference trajectory.

A platform-provided metric depth image is a sensor measurement, not a platform-generated world map. It is allowed as input when the device exposes it.

## Implemented now

- Rust workspace and C ABI with a mutex-protected engine handle.
- Empty production perception backend; synthetic room generation is restricted to tests/simulation.
- Gray8 luma and metric depth ingress from the iOS adapter.
- Sparse TSDF integration with bounded voxel count and periodic local-volume pruning.
- Depth-derived surface observations, heightmap projection, dynamic tracker interface, and occlusion buffer.
- Native IMU-seeded point-to-plane ICP depth odometry with correspondence gating and tracking-quality checks.
- Synthetic room test demonstrating recovery of an 8 cm camera translation from depth.

## Not complete yet — do not treat as solved

- RGB-only visual-inertial odometry. Gray8 frames reach Rust but are not yet used to estimate motion. This is required for devices without a depth stream (including a non-LiDAR iPhone 12).
- IMU bias initialization, camera↔IMU extrinsic calibration, and a fully verified common timestamp model on each target platform.
- Robust relocalization, loop closure, map persistence/recognition across sessions, and multi-session map merging.
- Full 3D collision queries, mesh extraction, semantic segmentation model runtime, and device-specific NPU acceleration.
- Real headset validation and profiling. Linux server tests do not establish mobile real-time performance.

## Validation

Run `cargo fmt --all -- --check`, `cargo test --workspace`, and `cargo build -p world-ffi --release`. iOS compilation still requires Xcode on macOS; the Debian Airi server cannot validate Swift/Xcode compilation.

## Learned perception research track

The model-training plan and Google Colab scaffolds live under `research/`. The intended split is explicit: learned RGB perception predicts depth/uncertainty and candidate completion; the Rust runtime owns pose-aware fusion, observed-vs-predicted provenance, submaps and queries. RGB+IMU must remain the baseline input; depth is optional. See `research/README.md` for dataset selection, licences, evaluation gates and limitations.
