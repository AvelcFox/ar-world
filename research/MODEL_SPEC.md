# Perception model specification (v0)

## Product objective

Build a sensor-independent spatial perception stack that can operate from a normal RGB camera and IMU. The runtime must not require LiDAR, ARKit scene reconstruction, ARCore depth, or vendor world meshes. Optional metric depth can improve observations but must never be mandatory.

## Model boundary

The neural models do not own world coordinates, localization, or persistent map state. They process image-space observations and return bounded, timestamped estimates. Rust performs calibrated projection, pose-aware fusion, persistence, LOD, and spatial queries.

## Model A — `DepthStudent`

**Inputs**
- RGB image, calibrated camera intrinsics supplied as metadata to projection (not implicitly baked into the model).
- Optional previous-frame context in a later temporal variant.

**Outputs**
- `inverse_depth`: positive relative/metric inverse-depth estimate. Its scale semantics are declared per model version; never silently treat relative output as metres.
- `log_variance`: per-pixel uncertainty estimate.
- `validity`: optional confidence/valid-pixel mask.

**Training**
- Use Depth Anything V2 Small as the initial teacher/baseline candidate. The first Colab baseline uses metric supervision; add teacher pseudo-label distillation as a separate ablation after validating the data pipeline.
- Supervise with metric depth from TartanAir/Hypersim and permitted real datasets.
- Use scale-invariant log loss for teacher distillation; use metric loss only where metric ground truth exists.
- Train/validate by scene/environment, not random frame.

**Deployment**
- Candidate student: MobileNetV3-small encoder + lightweight decoder.
- Input-size and cadence are benchmark parameters. First evaluate 192x256 and 256x320; no latency promise until measured on ordinary iPhone 12.
- Core ML conversion and Neural Engine profiling require Apple tooling and a physical target device.

## Model B — temporal stabilizer (v0 research only)

Do not start by asking a network to infer camera motion. The VIO subsystem should estimate pose from RGB features + IMU and provide covariance/quality. A temporal module may later use aligned depth features and pose history to reject flicker and dynamic pixels. The notebook currently provides geometric reprojection primitives and an evaluation recipe, not a trained temporal network.

## Model C — `LocalCompletionNet`

**Inputs**
- RGB image.
- Partial observed depth (can be empty).
- Observation mask.
- Optional pose-aligned local map crop in a later version.

**Outputs**
- Candidate local depth/surface continuation.
- Occupancy/surface-support score.
- Uncertainty.
- Provenance state assigned by runtime: observed / predicted / unknown.

The first notebook is a 2D local completion baseline. A future 3D version should predict sparse local occupancy or signed distance fields from map crops and view history. Do not describe a single-view completion as recovering hidden ground truth.

## Dataset mix and splits

- **TartanAir V2**: primary broad synthetic source. Use RGB/depth/semantic/pose/IMU and hold out complete environments.
- **Hypersim**: indoor photorealistic dense geometry; hold out scenes.
- **ScanNet / ARKitScenes**: optional real indoor RGB-D fine-tuning; follow access terms and licenses. ARKitScenes is captured with LiDAR-equipped iPads; this is offline supervision only.
- **EuRoC / TUM-VI**: VIO evaluation with camera+IMU+ground truth; not dense-depth training data.
- **iPhone 12 capture sessions**: required final domain validation. Capture RGB, raw IMU, intrinsics, camera/IMU extrinsics and synchronized monotonic timestamps. Do not use platform scene meshes as model input.

## Losses

- Metric depth: robust log-depth or inverse-depth loss on valid metric pixels; report scale-aware and scale-aligned metrics separately.
- Teacher distillation: scale-invariant log loss, lower weight than ground truth.
- Temporal: photometric reprojection + depth consistency only on static, non-occluded, tracking-valid pixels.
- Completion: missing-region geometry loss + observed-pixel preservation + occupancy loss + uncertainty calibration.

## Runtime contract (proposed)

```text
PerceptionFrame {
  timestamp_ns: u64,
  camera_id: u32,
  width: u32,
  height: u32,
  inverse_depth: Tensor<f32>,
  uncertainty: Tensor<f32>,
  semantic_logits: optional Tensor<f16>,
  model_version: string,
  depth_scale: Relative | MetricMeters,
}
```

The runtime attaches camera intrinsics, pose estimate, pose covariance and provenance. The network must not output a world-space pose as a substitute for VIO.

## Hard acceptance criteria

1. RGB-only pipeline produces useful observations with no depth sensor present.
2. Metric scale is independently evaluated; scale-aligned depth scores are not presented as metric accuracy.
3. Temporal fusion is gated by tracking quality and timestamps.
4. Predicted geometry never overwrites observed geometry.
5. Unknown/high-uncertainty regions remain unknown to collision and navigation consumers.
6. Mobile latency, peak memory, battery/thermal behaviour measured on the regular iPhone 12.
7. Generalization tested on scenes and environments absent from training.
