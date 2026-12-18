# AR World Core — model research & training plan

Status: research scaffold, not trained weights. Target runtime: ordinary iPhone 12 (RGB + IMU; no LiDAR assumption).

## Design decision

Do not start with one giant end-to-end network. Keep a modular learned perception stack and a deterministic spatial runtime:

1. **Depth prior / student**: compact monocular RGB model predicts inverse depth and per-pixel uncertainty. Depth Anything V2 Small is the initial teacher/baseline candidate; the first executable notebook trains a metric-supervised student, while teacher distillation remains an explicit next experiment. Metric supervision comes from datasets with depth and calibrated camera data. VIO scale/pose anchors metric scale at runtime. Relative monocular depth alone is not metric.
2. **Temporal consistency**: use tracked camera poses and adjacent frames to align predictions into a common coordinate frame; reject dynamic/occluded pixels. The IMU/VIO estimator remains a separate state-estimation subsystem, not something depth learning can replace.
3. **Geometry completion**: predict occupancy/surface likelihood and geometry only where complete ground truth exists during training. At inference, emit `observed`, `predicted`, and `unknown` with calibrated confidence. Do not silently convert a plausible guess into collision-safe measured geometry.
4. **World engine**: Rust TSDF/submaps/LOD/map persistence, pose graph and queries. Models produce observations; the engine owns temporal fusion and world state.

## Why these choices

- Depth Anything V2 Small is a practical teacher baseline (24.8M parameters; official model repo lists multiple sizes and inference examples). The Apple Core ML example confirms a converted Small model exists, but performance on the **regular iPhone 12 is not established**. Benchmark on physical hardware before choosing frame rate/input size.
- TartanAir V2 is the first broad synthetic training source: RGB, depth, semantic labels, camera poses and derived IMU/flow across indoor, outdoor, nature and difficult lighting. Start with a carefully selected subset; the full data is very large.
- Hypersim adds photorealistic indoor geometry and dense labels.
- ScanNet / ARKitScenes are useful real indoor RGB-D sources, but have access/licence/terms to review. ARKitScenes depth was captured on LiDAR-equipped iPads; it is training ground truth only, not a runtime dependency.
- EuRoC and TUM-VI are primarily VIO evaluation datasets (camera + IMU + calibrated ground truth), not dense-depth training sources. Use them to evaluate trajectory estimation, not to supervise dense depth.
- Keep whole environments/sequences held out. Random frame splits leak near-identical neighbouring frames and produce misleading metrics.

## Notebooks

| Notebook | Purpose | Output |
|---|---|---|
| `00_dataset_audit.ipynb` | dataset layout, calibration/depth sanity checks, sequence-level split, visual audit | manifest + dataset QA |
| `01_depth_student.ipynb` | teacher/student monocular depth baseline | checkpoint + depth/uncertainty metrics |
| `02_temporal_consistency.ipynb` | pose-aware temporal reprojection and consistency loss | temporal evaluation artifacts |
| `03_scene_completion.ipynb` | train completion head from artificially hidden regions | geometry + confidence checkpoint |

## Recommended dataset order

1. TartanAir V2 small curated sample: broad environments, RGB/depth/pose/IMU. Do not download the full multi-terabyte corpus at first.
2. Hypersim: indoor photorealistic dense depth and geometry.
3. A small permitted ScanNet or ARKitScenes subset for real sensor appearance; check terms before downloading or redistributing.
4. User-captured iPhone 12 sequences with RGB + raw IMU + camera intrinsics/extrinsics. These are essential for domain adaptation and actual deployment validation.
5. EuRoC + TUM-VI held-out VIO benchmarks for motion estimation.

## Training stages

- Stage A: train depth student against metric depth where available. Then add teacher distillation on RGB-only frames as a separate ablation. Predict inverse depth + uncertainty.
- Stage B: add temporal reprojection loss only after calibrated poses and timestamps are trustworthy. Do not train against ARKit poses as runtime inputs; use them only as offline labels/evaluation if available.
- Stage C: train completion from complete depth/geometry with realistic occlusion masks. Add an explicit unknown class and uncertainty calibration.
- Stage D: export small model to Core ML, benchmark latency/memory/thermal behaviour on an ordinary iPhone 12. Do not assume Pro/Pro Max measurements transfer.

## Evaluation gates

- Depth: AbsRel, SqRel, RMSE, log-RMSE, delta thresholds; report indoor/outdoor separately and metric scale separately from scale-aligned relative depth.
- Temporal: depth-warp consistency, valid-pixel ratio, flicker, drift sensitivity; pose ATE/RPE belongs to VIO evaluation.
- Completion: error only on held-out hidden regions; occupancy precision/recall; confidence calibration / risk-coverage. Report observed and predicted separately.
- Runtime: model size, peak memory, median/p95 latency, energy/thermal throttling at target resolution and inference cadence on iPhone 12.

## Critical limitations

- A single RGB image cannot reveal the true geometry behind an occluder. Completion is a prior, not recovered fact.
- Monocular depth can be scale-ambiguous. VIO, calibration, motion, and occasional known metric constraints are needed to anchor scale.
- Synthetic-to-real gap is substantial. Real iPhone captures and held-out locations are mandatory.
- The notebooks are experiment scaffolds. They do not claim a trained or mobile-ready model.

## External references

- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2
- Apple Core ML Depth Anything sample: https://github.com/huggingface/coreml-examples/tree/main/depth-anything-example
- TartanAir V2 docs: https://tartanair.org/
- TartanAir modalities: https://tartanair.org/modalities.html
- Hypersim: https://github.com/apple-aiml-research/ml-hypersim
- ScanNet: https://www.scan-net.org/ScanNet/
- ARKitScenes: https://github.com/apple/ARKitScenes
- EuRoC MAV: https://projects.asl.ethz.ch/datasets/euroc-mav/
- TUM-VI: https://vision.in.tum.de/data/datasets/visual-inertial-dataset
- Research implementation reference (licence audit required before reuse): https://github.com/ChRotsides/3d-recon
- Mono-Hydra++ paper / project reference: https://research.utwente.nl/en/publications/mono-hydra-real-time-monocular-scene-graph-construction-with-mult/

## Licensing note

Treat datasets, code, and pretrained weights as separate licences. TartanAir V2 docs state CC BY 4.0 for the dataset and MIT for toolkit. ScanNet requires accepting terms. Check each model checkpoint and repository licence before training, shipping, or redistributing weights. In particular, do not copy code from AGPL/GPL projects into this MIT/Apache Rust workspace without an explicit licensing decision.
