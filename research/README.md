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


# Training rationale and experiment strategy

This section records the reasoning behind the learning plan so that later experiments do not drift into training a large model without a measurable target.

## 1. What should actually be learned?

The system has three different problems, and they should not be collapsed into one training objective:

- **Depth estimation** answers: for pixels that are visible, how far away is the surface? This is a dense image-to-geometry estimate. A monocular model may only recover relative depth unless metric supervision and runtime scale constraints are available.
- **Temporal fusion** answers: do observations from different timestamps describe the same static surface after accounting for camera motion? This depends on reliable poses, timestamps, calibration, occlusion handling and dynamic-object rejection. A depth network cannot compensate for a broken VIO pipeline.
- **Scene completion** answers: what geometry is plausible in regions not observed by the camera? This is inherently ambiguous. A model can infer that a sidewalk probably continues behind a short occlusion, but cannot know whether a pothole, step, curb cut or obstacle is present. Completion must therefore output uncertainty and must never overwrite measured geometry.

The first trainable target should be the depth student. It is the most measurable task, has the best available supervision and produces a useful component even before scene completion exists. Completion comes after a stable camera/depth/map pipeline.

## 2. Why a teacher/student strategy?

Training a useful depth network from random initialization would require substantial data, compute and careful tuning. A pretrained teacher provides a strong visual prior, while a smaller student can be shaped around the actual mobile constraints.

Proposed sequence:

1. Establish a clean metric-depth baseline using a compact student and trustworthy ground-truth depth. This verifies the data loader, image/depth alignment, units, masks, loss and evaluation code.
2. Add Depth Anything V2 Small pseudo-labels on RGB frames without metric depth. Treat these labels as relative or teacher-space targets, not ground-truth metres. Use a confidence mask and a lower loss weight than metric supervision.
3. Run ablations: metric-only, teacher-only, and mixed supervision. Compare scale-aware metrics and scale-aligned metrics separately.
4. Reduce input resolution and model width only after measuring the accuracy/runtime trade-off. Do not optimize for a guessed iPhone frame rate.
5. Export to Core ML and benchmark on the regular iPhone 12. Pro/Pro Max measurements are not a substitute.

The first notebook intentionally starts with metric supervision rather than pretending teacher distillation is already implemented. Teacher loading, preprocessing parity, output normalization and confidence filtering need their own validated cells before pseudo-labels are trusted.

## 3. Dataset curriculum: synthetic first, real validation early

A useful curriculum is not simply “download every dataset and mix it.” Each source has a different purpose:

- **TartanAir V2** is the initial broad source because it exposes the pipeline to varied indoor/outdoor geometry, camera motion, lighting and weather, with aligned depth and pose/IMU-related modalities. Begin with a small subset and verify conventions. Expand only after the pipeline is stable.
- **Hypersim** fills a gap in photorealistic indoor geometry and dense surface supervision. It should not dominate the training mix because it does not represent outdoor phone use.
- **ScanNet / ARKitScenes** can help bridge synthetic-to-real indoor appearance. Treat them as optional, terms-controlled offline supervision. ARKitScenes depth is a label source, not a sensor requirement for deployment.
- **iPhone 12 captures** are the deployment-domain check. Collect short, varied sequences (indoor/outdoor, textured/textureless, bright/dim, slow/fast motion) with RGB, raw IMU, intrinsics, extrinsics and synchronized timestamps. Do not use proprietary scene meshes as model input if the product requirement is sensor independence.
- **EuRoC / TUM-VI** test the visual-inertial motion estimator. They should not be mixed into dense depth training just because they contain camera and IMU data.

Split by entire scene/environment/sequence. A random frame split is invalid for video: adjacent frames are nearly duplicates and can leak the same geometry into train and validation. Keep at least one environment family and all target-device capture locations out of training until final evaluation.

## 4. Loss design and why uncertainty is an output

### Depth student

For metric depth pixels, use a robust log-depth objective or robust inverse-depth objective with a validity mask. Log-space errors reduce the dominance of nearby large pixel errors and make relative scale errors easier to interpret. Report both:

- **Metric metrics** (no per-image scale fitting): show whether the model predicts actual distances.
- **Scale-aligned metrics** (one scale alignment per image/sequence): diagnose relative shape quality separately from metric scale.

For teacher distillation, use a scale-invariant log-depth objective or normalized teacher targets. Do not force relative teacher output to match metric metres without a valid scale mapping. Keep a lower distillation weight and ignore low-confidence teacher regions.

Predict log-variance alongside depth. A heteroscedastic loss can teach the network to express uncertainty where supervision is noisy or ambiguous. However, a learned variance head is not automatically calibrated. Calibration must be checked on held-out environments with reliability plots and risk-versus-coverage curves.

### Temporal consistency

Use pose-aware reprojection only when pose quality, timestamps and calibration pass explicit gates. Combine a robust photometric term with depth consistency, and mask out occlusions, dynamic objects, invalid depth and out-of-frame projections. Start with a low temporal-loss weight. Exposure changes, rolling shutter, motion blur and textureless surfaces can make photometric losses misleading; a lower loss is not proof of better geometry.

The VIO system itself needs independent trajectory evaluation (ATE/RPE, drift, tracking-loss recovery). Do not train the depth model to hide pose-estimation errors.

### Scene completion

Create partial observations from complete training geometry using masks that imitate real camera visibility: view frustum truncation, occluders, missing depth, motion blur and dynamic objects. Random rectangles are only a smoke test. Train completion on the missing region, while adding a strong preservation term on observed pixels.

The output should include candidate geometry, surface/occupancy support and uncertainty. At runtime the map stores provenance explicitly:

- `observed`: supported by an actual sensor observation;
- `predicted`: generated by a completion prior and still awaiting confirmation;
- `unknown`: insufficient evidence or uncertainty too high.

A later observation must replace or correct a prediction. A prediction must not be used as if it were collision-safe ground truth. For navigation or physical interaction, unknown space remains unknown.

## 5. Experiment order and stop/go gates

Do not start all four notebooks at once. Run them in this order:

1. **Dataset audit** — stop if depth scale, intrinsics, timestamps or sequence grouping are unclear. Fix preprocessing before training.
2. **Depth student baseline** — train a small run, inspect predictions and per-environment metrics. Stop if validation improves only on familiar scenes or metric scale is unstable.
3. **Teacher distillation ablation** — add pseudo-labels and demonstrate improvement on held-out RGB-only data without degrading metric-depth validation.
4. **Temporal reprojection** — first validate identity-pose and known-transform tests, then use ground-truth poses offline, then estimated VIO poses. Compare each stage to the no-temporal baseline.
5. **Completion baseline** — only after depth and pose are stable. Evaluate exclusively on artificially hidden ground-truth regions from held-out scenes.
6. **Mobile export** — measure model size, median/p95 latency, peak memory, sustained thermal behaviour and energy on an ordinary iPhone 12. A single short benchmark is not enough; run sustained tests.

For every experiment, record: git commit, dataset versions/licences, exact sequence split, preprocessing config, model config, random seed, checkpoint hash, training duration, hardware, metrics and known failure cases. Keep a simple experiment table rather than relying on notebook output cells as the only record.

## 6. What not to do yet

- Do not train a giant end-to-end network that predicts camera pose, depth, semantics, completion and world map state simultaneously.
- Do not make NeRF or Gaussian Splatting the core map representation. They are useful for view synthesis but are not the most direct route to a compact, queryable, collision-aware spatial map.
- Do not assume a single monocular frame reveals hidden geometry.
- Do not interpret relative depth as metric depth.
- Do not use ARKit/ARCore scene meshes at runtime while claiming the system is sensor-independent.
- Do not start a long Colab run until the dataset audit passes and a tiny overfit test succeeds. A model that cannot overfit a small clean subset usually indicates a data, mask, scale or loss bug.
- Do not claim real-time operation until it is measured on the target iPhone 12 under sustained load.

## 7. Immediate next engineering tasks

1. Normalize TartanAir V2 into the notebook layout and verify depth encoding, camera intrinsics and pose convention against official metadata.
2. Fix and test the data adapters on a tiny sample; add a tiny-subset overfit test and a reproducible config.
3. Improve the depth baseline's metric reporting (AbsRel, SqRel, RMSE, log-RMSE, delta thresholds) and report indoor/outdoor separately.
4. Implement teacher distillation as a separate experiment, not silently mixed into the first baseline.
5. Build the actual RGB+IMU VIO frontend and timestamp/calibration checks as an independent workstream.
6. Replace rectangle-only completion masks with geometry-derived visibility masks and add confidence calibration.
7. Add a Core ML conversion/benchmark project once model IO and target input sizes stabilize.

The success criterion is not that a notebook trains. It is that each learned component has a measurable improvement on unseen environments, preserves uncertainty, and integrates with the same sensor-independent world-map contract.
