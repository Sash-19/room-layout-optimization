# Single-Image Room Layout Optimization: Full Final Report

**Author:** Sashvath Karthik
**Course:** CS 566
**Project:** Room Layout Optimization Using Computer Vision

---

## Abstract

This project turns a single RGB photograph of a room into an explicit, editable 2D floor plan and
then searches for a better furniture arrangement under a constraint-based quality function. The
system combines a room-scale object detector, monocular depth, floor/wall segmentation, geometric
lifting, a JSON floor-plan representation, a scorer with four hard constraints and nine soft
terms, and four optimizers (random, greedy, simulated annealing, genetic). It runs end-to-end
from one command or a Streamlit demo and produces before/after plans, image overlays, score
breakdowns, and a reliability flag.

On six cached real rooms, optimization raises the mean score from 0.786 to 0.856 and makes four
of six detected layouts feasible. The two failures are geometry failures, not search failures:
the estimated room rectangle cannot contain the lifted furniture. Greedy ties annealing at
roughly half the runtime. Ablation shows that removing the overlap or door term re-introduces
the exact violations those terms are meant to prevent. The central honest limitation is metric
geometry: without hand-measured rooms or a metric depth checkpoint, absolute dimensions and
camera height are unreliable, and the live runs show the reliability gate rejecting every
photo. The system is useful today as an inspectable, reproducible spatial-reasoning layer; it
is not yet a metric measurement tool.

---

## 1. Introduction

People rearrange rooms by reasoning about overlap, walkways, doors, windows, and wall affinity.
That reasoning is usually implicit. This project makes it explicit, measurable, and searchable
from one photograph.

The input is a single RGB image. The output is:

1. a structured 2D floor plan in meters (room polygon, furniture footprints, doors/windows),
   saved as JSON and rendered as PNG;
2. a quality score in `[0, 1]` with a per-term breakdown and hard-constraint violations;
3. an optimized arrangement from one of four optimizers;
4. a before/after visualization and, when camera geometry is available, an overlay that
   back-projects the plan onto the source image;
5. diagnostics: scale mode, camera height, warnings, reliability flag, evaluation counts,
   runtime, and (for SA/GA) a top-K archive of alternative layouts.

### 1.1 Contributions

- A **single-image to metric-ish floor-plan** pipeline with four explicit scale modes
  (`metric`, `user`, `reference`, `unscaled`) and honest reporting of when the scale is not
  metric.
- A **constraint-based layout scorer** whose hard constraints (outside-room, overlap,
  door-blocked, window-blocked) are enforced during sampling, so every optimizer searches the
  same feasible region.
- **Four optimizers** compared under an identical scorer and budget, with score-vs-evaluations
  curves.
- **Robustness and interpretability experiments**: weight sensitivity (E5), injected perception
  noise (E6), and scoring-term ablation (E7) that shows which failure modes return when a term
  is removed.
- A **reliability gate** that surfaces untrustworthy geometry instead of hiding it.
- A **reproducible experiment harness** (JSON + Markdown + PNG per experiment) and a demo UI.

---

## 2. Related Work

Single-image room reconstruction is usually split into layout estimation and object placement.
LayoutNet and LED2-Net recover room boundaries from a single view, while monocular depth models
such as Depth Anything V2 and ZoeDepth provide the dense depth that makes back-projection
possible. Our geometry stage follows the same back-projection idea but keeps the representation
explicit and inspectable (a JSON floor plan) instead of predicting a layout end-to-end.

Furniture arrangement has been studied as autoregressive scene synthesis (ATISS) and as
constraint-based layout generation (Merrell et al.). We deliberately use a hand-specified,
ablatable scoring function rather than a learned prior: it makes every failure mode measurable
and keeps the optimizer independent of the detector.

For perception we rely on established components rather than new architectures: YOLOv8 for
detection, SegFormer (ADE20K) for floor/wall segmentation, and SUN RGB-D plus Open Images for
training data. The contribution of this project is the integration and the spatial-reasoning
layer, not a new detector or depth model.

---

## 3. Problem Formulation

A floor plan is a room polygon `R`, a set of furniture footprints `F = {f_i}`, and a set of
openings `O` (doors and windows). Each footprint has a class, width, depth, center, rotation,
front clearance, wall affinity, confidence, and a locked flag. Openings have a kind, wall index,
offset, width, and swing radius.

Given an initial plan produced by perception and geometry, optimization searches for a plan
`P*` that maximizes a score `S(P)` subject to hard constraints `C(P) = empty`:

```
P* = argmax_P S(P)  subject to  outside_room(P) = overlap(P) = door_blocked(P) = window_blocked(P) = 0
```

Feasibility is a separate boolean from the score. Optimizers rank candidates lexicographically by
`(feasible, score, -violation_area)`, so feasibility dominates quality.

---

## 4. System

The pipeline has five stages plus a reliability gate and a presentation layer.

```
image
  |
  +-- Perception --- YOLOv8 detector -----------> detections (unified taxonomy)
  |                  Depth Anything V2 ----------> depth map (relative or metric)
  |                  SegFormer (ADE20K) ---------> floor / wall masks
  |
  +-- Geometry ----- camera intrinsics ----------> back-projection
  |                  RANSAC floor plane ---------> plane normal + camera height
  |                  scale resolution ------------> metric / user / reference / unscaled
  |                  room boundary ---------------> percentile rectangle + containment repair
  |                  lifting ---------------------> furniture footprints + openings
  |
  +-- Representation -> FloorPlan JSON (room, furniture, openings, metadata)
  |
  +-- Scoring -------- 4 hard constraints + 9 soft terms on a 5 cm grid
  |
  +-- Optimization --- random / greedy / annealing / genetic (+ polish)
  |
  +-- Rendering ------ floor-plan PNG, before/after, overlays, top-K archive
```

### 4.1 Perception (`src/perception/`)

- `Detector` wraps Ultralytics YOLO and remaps every source class into the unified taxonomy
  (`bed, desk, chair, couch, table, cabinet, door, window`).
- `DepthEstimator` uses Depth Anything V2. Relative (inverse) depth is calibrated against the
  fitted floor plane so geometry is metric-consistent up to one scale factor. A metric
  checkpoint is available through `configs/perception_metric.yaml`.
- `FloorWallSegmenter` uses SegFormer (ADE20K) to produce floor and wall masks.
- `PerceptionResult.from_cache` reloads cached detections/depth/masks, so geometry, scoring,
  optimization, and the experiment harnesses run without torch.

### 4.2 Geometry (`src/geometry/`)

- Intrinsics come from config, EXIF, or a fallback 65-degree horizontal field of view.
- Floor plane: back-project floor-mask pixels by depth, optionally fit an inverse-depth affine
  calibration, then RANSAC-fit the plane (300 iterations, 0.03 threshold, stride 4, max 20k
  points).
- Scale modes:
  - `metric`: use metric depth as-is;
  - `user`: scale the plan so the room rectangle matches user-supplied dimensions;
  - `reference`: scale by a known object width (default door 0.8 m);
  - `unscaled`: units unspecified;
  - `auto`: try `metric`, then `reference`, then fall back to `unscaled`.
- Room boundary: a percentile rectangle over floor points, followed by
  `expand_room_to_contain`, which grows the rectangle to cover lifted footprints (refused above
  a 1.75x ratio or 30 m). User-supplied dimensions are never overridden.
- Lifting: rays through the bottom bbox corners intersect the floor plane to measure footprint
  width; depth comes from the class prior; orientation snaps to 90 degrees; doors/windows are
  placed on the nearest wall.
- Camera-height plausibility (default 0.8-2.5 m) and a reliability gate combine into
  `metadata["geometry_reliable"]` and `reliability_reasons`.

### 4.3 Representation and priors (`src/floorplan/`)

`Room`, `Furniture`, `Opening`, and `FloorPlan` serialize to/from JSON. Furniture dimensions
come from per-class priors with clamps; openings use door/window priors. `synthetic.py` provides
controlled good/bad layouts for stress tests, and `noise.py` injects position/size/orientation
jitter for E6.

### 4.4 Scoring (`src/scoring/`)

Hard constraints:

| Constraint | Meaning |
|---|---|
| `outside_room` | a footprint is not fully inside the room polygon |
| `overlap` | two footprints intersect beyond tolerance |
| `door_blocked` | a footprint intersects the door clear zone (depth + swing radius + margin) |
| `window_blocked` | tall furniture fully covers the window zone |

Soft terms: `overlap, walk, path, wall, door, window, util, clear, pair`. The grid holds a
signed occupancy map, a distance transform (for walkway width), and an A* reachability search
(for door-to-furniture paths). Reported metrics include room/free/walkable area, usable-floor
fraction, overlap area and pair counts, door clearance, furniture coverage, the fraction of
furniture outside the room, and total violation area.

### 4.5 Optimization (`src/optimization/`)

| Algorithm | Strategy |
|---|---|
| random | samples feasible layouts, with a retry cap and an early exit for over-subscribed rooms |
| greedy | places wall-affinity/large items first, scoring partial layouts |
| annealing | warm-starts from greedy, perturbs poses with geometric cooling, restarts, returns top-K |
| genetic | elitism + tournament selection + crossover + mutation, with a diverse top-K archive |

All four share `sampling.py`, keep `locked` furniture fixed, and rank candidates by
`(feasible, score, -violation area)`. Greedy, annealing, and genetic finish with a deterministic
coordinate-descent **polish** pass (`src/optimization/polish.py`) that re-places one item at a
time with `candidates_per_item` samples and keeps only strict improvements.

### Implementation details

| Component | Detail |
|---|---|
| Stage A (Open Images) | YOLOv8s, 60 epochs (patience 60), RTX 5060 mobile |
| Stage B (Room-like) | YOLOv8s fine-tune from Stage A, 40 epochs (patience 15), ran 39 epochs, RTX 5060 mobile |
| End-to-end runtime (cached room) | ~4–21 s depending on optimizer (fast budget) |

### 4.6 Pipeline and demo (`src/pipeline.py`, `app/streamlit_app.py`)

`python -m src.pipeline` chains perception -> geometry -> scoring -> optimization -> rendering.
It accepts an image or directory, cached perception, scale modes, room dimensions, detector
weights, and an optimizer choice. Every run writes `perception.json`, initial/optimized
floorplans and scores, `optimization.json`, before/after and overlay PNGs, and a `run.json`
summary including the reliability fields. The Streamlit app exposes the same pipeline with a
photo upload, optimizer/scale controls, a reliability warning, and a JSON download.

---

## 5. Data

### 5.1 Stage A: Open Images room subset

All 1,942 Open Images validation images available for the eight unified classes were downloaded.
A facade/pathology filter (`max_boxes_per_image: 40`, `max_class_instances: {window: 20}`)
removed 79 images, leaving **1,863 images** (1,304 / 280 / 279 split, 4,352 / 956 / 968
instances, zero leakage). This set stays object-centric on purpose: it teaches class appearance
across many viewpoints before the model sees full rooms.

### 5.2 Stage B: SUN RGB-D

SUN RGB-D was converted from 2D polygons to YOLO boxes using an explicit alias table.
After skipping 40 corrupt annotation files and 1,110 scenes with no mapped-class box, the
conversion produced **9,185 images / 39,782 boxes**. Class distribution is dominated by chairs
(15,367) and tables (6,616); beds are rarest (1,239).

### 5.3 Combined room-like dataset

`configs/detection_roomlike.yaml` combines SUN RGB-D with the Open Images subset, applying
`min_boxes_per_image: 2`, `required_any: [bed, desk, chair, couch, table, cabinet]`,
`max_boxes_per_image: 80`, and `max_class_instances: {window: 30}`. The filter kept **7,993
images** (from 11,127) with 40,059 boxes:

| Split | Images | Instances | bed | desk | chair | couch | table | cabinet | door | window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 5,595 | 27,993 | 836 | 1,640 | 11,029 | 1,270 | 4,919 | 4,218 | 1,631 | 2,450 |
| val | 1,199 | 6,066 | 179 | 384 | 2,435 | 254 | 1,068 | 881 | 335 | 530 |
| test | 1,199 | 6,000 | 177 | 345 | 2,394 | 273 | 1,038 | 902 | 352 | 519 |

Split leakage is zero. The test split is roughly 10x the earlier 120-image split.

### 5.4 Own-room dataset (not collected)

`data/floorplans_gt/` contains only a template and the measurement protocol
(`docs/own_room_dataset.md`). No hand-measured rooms exist, so metric accuracy is not measured
and E2 error columns are `n/a`. This is the main missing dataset for a metric claim.

---

## 6. Experiments and Results

All experiment outputs live under `results/experiments/<name>/` as JSON, Markdown, and PNG. The
optimization sweeps use the fast budget in `configs/optimizer_fast.yaml` on the six cached rooms
in `results/actual/geometry`.

### 6.1 E1: detector comparison

Two-stage training: stage A pretrains on Open Images (1,863 images) from `yolov8s.pt`; stage B
fine-tunes stage A on the room-like dataset (7,993 images). Stage B reached best validation loss at
epoch 24 and stopped at epoch 39 (patience 15). Production weights: `weights/roomlike_yolov8s_best.pt`.

**Room-like test split (1,199 images, 6,000 GT boxes):**

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Detections |
|---|---:|---:|---:|---:|---:|---:|
| Stage A (OI pretrain, no room scenes) | 0.1247 | 0.0757 | 0.3358 | 0.1635 | 0.2199 | 2,921 |
| **Stage B (room-scale fine-tune)** | **0.2555** | **0.1671** | 0.4209 | 0.3180 | 0.3623 | 4,533 |

Room-scale fine-tuning doubles mAP@0.5 (+0.131) and mAP@0.5:0.95 (+0.091) and improves every
class. Doors (+0.194 AP@0.5) and couches (+0.197) gain most. Desk remains weakest (0.059,
desk/table confusion).

**Per-class AP@0.5 (stage A -> stage B):**

| Class | Stage A | Stage B | Delta | Test GT |
|---|---:|---:|---:|---:|
| bed | 0.2639 | 0.4381 | +0.174 | 177 |
| desk | 0.0514 | 0.0592 | +0.008 | 345 |
| chair | 0.1489 | 0.3158 | +0.167 | 2,394 |
| couch | 0.0761 | 0.2734 | +0.197 | 273 |
| table | 0.1749 | 0.2593 | +0.084 | 1,038 |
| cabinet | 0.0974 | 0.2108 | +0.113 | 902 |
| door | 0.0820 | 0.2759 | +0.194 | 352 |
| window | 0.1026 | 0.2118 | +0.109 | 519 |

The earlier 800-image Open Images-only run is excluded: its 120-image test split contained the
144 files shared by two download batches, so its headline numbers were inflated by duplicate
leakage. Those artifacts remain in `results/experiments/e1_detector_800/` for history only.

### 6.2 E2: scale calibration

Room `000000000632`, relative depth:

| Requested | Reported | Scale | Room (m) | Camera height (m) | Score |
|---|---|---|---:|---:|---:|
| metric | unscaled | 1.000 | 1.50 x 2.30 | 1.00 | 0.810 |
| reference | unscaled | 1.000 | 1.50 x 2.30 | 1.00 | 0.810 |
| user | user | 2.037 | 3.50 x 4.00 | 2.04 | 0.833 |

Metric-depth checkpoint, same image:

| Requested | Reported | Scale | Room (m) | Camera height (m) | Score |
|---|---|---|---:|---:|---:|
| metric | metric | 1.000 | 1.50 x 1.76 | 1.60 | 0.867 |
| reference | unscaled | 1.000 | 1.50 x 1.76 | 1.60 | 0.867 |
| user | user | 2.302 | 3.50 x 4.00 | 3.67 | 0.875 |

Relative depth cannot provide metric output; requesting `metric` now honestly reports
`unscaled`. `user` mode produces the requested dimensions by construction, not by measurement,
and its camera height is an emergent plausibility check. No hand-measured ground truth exists,
so accuracy columns are `n/a`.

### 6.3 E3: main optimization result (six cached rooms)

| Algorithm | Mean initial | Mean best | Mean delta | Improved | Feasible init -> best | Mean runtime (s) | Evaluations |
|---|---:|---:|---:|---:|---|---:|---:|
| greedy | 0.7858 | 0.8560 | +0.0702 | 4/6 | 0 -> 4 | 4.57 | 1,549 |
| annealing | 0.7858 | 0.8560 | +0.0702 | 4/6 | 0 -> 4 | 10.00 | 2,495 |
| genetic | 0.7858 | 0.8542 | +0.0684 | 4/6 | 0 -> 4 | 20.78 | 2,023 |
| random | 0.7858 | 0.8451 | +0.0593 | 4/6 | 0 -> 4 | 3.54 | 606 |

The spatial-reasoning layer raises the mean score by about 0.07 and makes four of six detected
layouts feasible. The two rooms that stay infeasible (`000000000632`, `0000373_aa0fa79f`) are
geometry failures: 5.93 m2 and 3.35 m2 of furniture fall outside the estimated room,
respectively. No optimizer can fix that without changing the room model.

### 6.4 E4: optimizer comparison

Same budgets, same scorer, per-evaluation tracking:

| Algorithm | Mean best | Mean delta | Mean evaluations | Mean runtime (s) |
|---|---:|---:|---:|---:|
| greedy | 0.8560 | +0.0702 | 258 | 4.60 |
| annealing | 0.8560 | +0.0702 | 416 | 9.88 |
| genetic | 0.8542 | +0.0684 | 337 | 20.71 |
| random | 0.8451 | +0.0593 | 101 | 3.56 |

Greedy ties annealing at roughly half the runtime and ~1.6x fewer evaluations. Genetic is
competitive but population overhead dominates on this small six-room sample. Curves:
`results/experiments/e4_optimizers/e4_curves.png`.

### 6.5 E5: weight sensitivity

Each weight is scaled by 0.25x or 4x, the rest renormalized, every room re-optimized, then the
result is re-scored with the baseline weights.

| Variant | Variant score | Baseline score | Walkable m2 |
|---|---:|---:|---:|
| baseline | 0.8560 | 0.8560 | 3.349 |
| walk x4 | 0.7210 | 0.8551 | 3.602 |
| walk x0.25 | 0.9286 | 0.8546 | 3.297 |
| door x4 | 0.9065 | 0.8560 | 3.349 |
| clear x4 | 0.8560 | 0.8560 | 3.349 |

Heavier walk weight buys about 0.25 m2 more walkable area without improving the baseline score;
lighter walk weight reduces walkable area. This is the desired behavior: the layout moves in
the direction the term measures without being able to "buy" a higher global score. Feasibility
barely moves because hard constraints do not depend on weights.

### 6.6 E6: robustness to perception noise

Position jitter sigma in {0, 0.10, 0.20, 0.35} m, 8% lognormal size jitter, 10% orientation
flips, three seeds per room, greedy optimizer:

| Position sigma (m) | Mean initial | Mean best | Mean delta | Improved rate |
|---:|---:|---:|---:|---:|
| 0.00 | 0.7858 | 0.8560 | +0.0702 | 0.67 |
| 0.10 | 0.7854 | 0.8502 | +0.0647 | 0.67 |
| 0.20 | 0.7858 | 0.8462 | +0.0604 | 0.67 |
| 0.35 | 0.7903 | 0.8441 | +0.0538 | 0.67 |

Optimization still helps at every noise level, but absolute optimized quality degrades slowly.
The gain shrinks by about 23% at the largest noise level. This is expected for a noisy but
well-posed placement problem; it is not a substitute for accurate geometry.

### 6.7 E7: scoring-term ablation

Each term is removed from the optimizer objective (remaining weights renormalized), its matching
hard constraint is disabled, and the result is evaluated with the full scorer.

| Removed term | Full score | Feasible rate | Overlaps | Door blocked | Walkable m2 |
|---|---:|---:|---:|---:|---:|
| baseline | 0.8560 | 0.67 | 3 | 0 | 3.35 |
| without overlap | 0.8402 | **0.00** | **14** | 0 | 4.03 |
| without door | 0.8083 | **0.33** | 3 | **3** | 3.47 |
| without walk | 0.8355 | 0.67 | 3 | 0 | **2.53** |
| without clear | 0.8506 | 0.67 | 3 | 0 | 3.41 |
| without wall | 0.8449 | 0.67 | 3 | 0 | 3.29 |

Removing the overlap term makes every layout infeasible; removing the door term re-introduces
blocked doorways in half the rooms; removing walk/clear/wall costs measurable quality without
violating constraints. Terms with no effect on this sample (`util`, `window`) are candidates
for reweighting or better test coverage rather than deletion.

### 6.8 Synthetic stress tests

Controlled layouts (`src/floorplan/synthetic.py`), greedy optimizer:

| Layout | Initial | Violations | Optimized | Feasible |
|---|---:|---|---:|---|
| good bedroom | 0.7939 | none | 0.8800 | yes |
| good office | 0.8572 | none | 0.8918 | yes |
| door blocked | 0.8162 | `door_blocked` | 0.9262 | yes |
| window blocked | 0.8921 | `window_blocked` | 0.9369 | yes |
| overlapping items | 0.5682 | `door_blocked`, `overlap` | 0.8970 | yes |
| furniture outside | 0.8917 | `outside_room` | 0.9030 | yes |

This verifies that the scorer detects each designed failure mode and that the optimizer repairs
it when the room is large enough.

### 6.9 Real-room validation (cached detections)

| Room | Objects | Initial | Best | Delta | Feasible | Walkable m2 |
|---|---:|---:|---:|---:|---|---:|
| 000000000139 | 4 | 0.8105 | 0.8587 | +0.0482 | yes | 4.19 |
| 000000000632 | 3 | 0.8099 | 0.8099 | +0.0000 | no | 1.80 |
| 0000373_aa0fa79f | 3 | 0.8209 | 0.8209 | +0.0000 | no | 0.60 |
| 0000386_42fee4f6 | 6 | 0.8657 | 0.9198 | +0.0541 | yes | 8.28 |
| 0000388_8dce103f | 3 | 0.7285 | 0.8708 | +0.1423 | yes | 3.65 |
| 0000392_8e28bfc0 | 2 | 0.6794 | 0.8562 | +0.1768 | yes | 1.57 |

Mean initial 0.7858, mean optimized 0.8560, 4/6 improved and feasible. Before/after and overlay
panels are in `results/experiments/real_rooms/<room>/`.

### 6.10 Live runs on fresh photos

Four photos outside the cached set were run through the full live stack (detection + depth +
segmentation) with the current room-scale detector:

| Image | Initial | Optimized | Improved | Feasible | Reliable | Reasons |
|---|---|---|---|---|---|---|
| `2a0905a2ff63f09e` | 0.7854 | 0.8173 | +0.0318 | yes | no | not metric; room beyond photo |
| `3030fcc2b2c9e66c` | 0.6002 | 0.6508 | +0.0506 | no | no | camera height; room beyond photo |
| `c8a4a4786eea0ec5` | 0.8428 | 0.8999 | +0.0571 | yes | no | room beyond photo |
| `d9ee0aa080c3f5a1` | 0.9509 | 0.9672 | +0.0162 | yes | no | camera height; furniture outside; no usable floor mask |

The overlay in Figure X shows the **optimized** floor plan projected back onto the photo.
Optimization lifts room `c8a4a4...` from 0.843 to 0.900. The reliability gate flags it because the
room extends beyond the frame. Note: the detector misclassifies the bar counter as a table (visible
center-right in the photo); the overlay shows the **optimized** positions, where furniture has been
rearranged to improve layout quality.

A user-scale run on `d9ee0aa080c3f5a1` (3.5 x 4.0 m) scored 0.8490 -> 0.9016 but is also
flagged: implausible camera height, furniture outside the estimated room, no usable floor mask,
and a fallback plane fit. Artifacts are in `results/pipeline_openimages_v2/` and
`results/pipeline_openimages_metric_v2/`. An earlier snapshot with the Open Images-only detector
had all four feasible and one reliable; it remains in `results/pipeline_openimages/`. Either way,
the conclusion is the same: the system should be trusted only when `geometry_reliable` is
`true`.

### 6.11 Human preference survey (not run)

`scripts/run_preference_survey.py` renders side-by-side detected/optimized pairs and a rating
sheet (`results/survey/ratings.csv`); `--aggregate` reports the preference rate. No human raters
have completed it, so this report makes no human-preference claim.

---

## 7. Discussion

### 7.1 What the results support

- The spatial-reasoning layer measurably improves layout quality under a fixed scorer
  (+0.07 mean score, 4/6 rooms made feasible).
- The scorer penalizes the failure modes it is designed to catch (verified on synthetic layouts
  and by E7 ablation).
- Optimization remains useful when the detected plan is noisy (E6).
- Greedy is the best quality/runtime tradeoff on this sample; annealing offers top-K diversity
  at higher cost.

### 7.2 What the results do not support

- Metric accuracy of the recovered room. Without hand-measured rooms or metric depth, absolute
  room dimensions are unreliable; the plan says so explicitly.
- Any claim about human preference; the survey tooling exists but has no raters.
- Generalization beyond the six cached rooms; the live four-photo check improved every photo,
  but none passed the reliability gate with the v2 detector.

### 7.3 Why the two failures are not search failures

`000000000632` and `0000373_aa0fa79f` have more furniture area than room area. The optimizer
cannot place the furniture inside the room because the room rectangle itself is wrong. This
isolates the failure to geometry, which is exactly the component the reliability gate flags.
More optimizer budget cannot fix bad geometry.

---

## 8. Threats to Validity

- **Scale.** Relative depth plus a single reference object is the dominant error source; camera
  heights of 0.03-3.67 m were observed on real photos.
- **Room boundary.** A percentile rectangle over visible floor points underestimates rooms whose
  far side is out of frame; two of six cached rooms are therefore unsatisfiable, and all four v2
  live photos are flagged for partial views.
- **Floor segmentation.** On cluttered photos the floor mask can fall below the 2% coverage
  minimum; the plane then falls back to all-depth fitting and the recovered geometry is
  unreliable. `geometry_reliable` flags this instead of hiding it.
- **Footprint dimensions** come from class priors, not from the image, so footprint overlap and
  clearance numbers inherit prior error.
- **Score saturation.** Soft terms saturate near 0.85-0.92 once a layout is feasible, which
  compresses differences between optimizers.
- **Small samples.** Six rooms and one seed per optimizer; E6 uses three seeds.
- **Evaluation bias.** The same scorer defines both the objective and the metric, so gains are
  score-aware by construction; the synthetic suite and the human survey are the checks against
  this.
- **Detector labels.** SUN RGB-D boxes come from hand-drawn polygons, so absolute mAP
  understates the detector relative to cleaner-label benchmarks.

---

## 9. Conclusion and Future Work

A single RGB photo can be turned into an explicit 2D floor plan and a measurably better furniture
arrangement. On six cached rooms, optimization raises the mean score from 0.786 to 0.856 and
makes four of six detected layouts feasible; the two failures are geometry failures, not search
failures. Greedy matches annealing at roughly half the runtime, and ablation shows that removing
the overlap or door terms re-introduces the exact violations they are meant to prevent.

The honest limitation is metric geometry. Without hand-measured rooms or a metric depth
checkpoint, absolute dimensions and camera height are unreliable, and the live runs show the
reliability gate rejecting every photo. The system is useful today as an inspectable,
reproducible spatial-reasoning layer; it is not yet a metric measurement tool.

Future work:

1. **Own-room dataset.** Photograph and hand-measure 20-40 rooms (`docs/own_room_dataset.md`);
   this unblocks E2 error columns and metric claims.
2. **Room-boundary model.** Seed the rectangle from user dimensions, allow non-rectangular
   rooms, or model the visible-floor region explicitly.
3. **Metric depth.** A metric checkpoint removes the single largest source of error.
4. **Instance-level dimensions.** Segment-based size estimation would replace class priors.
5. **Human survey.** Run the rating sheet on 5-10 peers and report the preference rate.
6. **Faster scoring.** The 5 cm grid dominates runtime; caching and a coarser grid during search
   (with a fine re-score at the end) would allow larger optimizer budgets.
7. **Desk/table separation.** Desk remains the weakest detector class (AP@0.5 0.059).

---

## 10. Reproduction

```bash
# environment
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

# tests
python -m pytest -q

# datasets: stage A (Open Images) and stage B (room-like)
python scripts/convert_sunrgbd.py --root data/raw/sunrgbd/SUNRGBD --output data/raw/sunrgbd_yolo
python scripts/prepare_dataset.py --config configs/detection.yaml
python scripts/prepare_dataset.py --config configs/detection_roomlike.yaml

# detector training: stage A pretrain, then stage B room-scale fine-tune
python scripts/train_detector.py --config configs/detection.yaml --epochs 60 --device 0
python scripts/train_detector.py --config configs/detection_roomlike.yaml --device 0

# E1 on the room-like test split
python scripts/run_e1_detector.py --config configs/detection_roomlike.yaml --split test --device 0 \
    --weights runs/detect/runs/detect/openimages_all_filtered_gpu_60e/weights/best.pt \
              runs/detect/runs/detect/roomlike_finetune/weights/best.pt \
    --labels stageA_oi_pretrain stageB_roomlike --out results/experiments/e1_detector_roomlike

# end-to-end pipeline on a cached room
python -m src.pipeline results/actual/perception/000000000139/input.jpg \
    --perception-dir results/actual/perception --algorithm greedy

# live run with the room-scale detector (default weights)
python -m src.pipeline data/samples/openimages/d9ee0aa080c3f5a1.jpg \
    --out results/pipeline_openimages

# experiment suite (fast optimizer budget)
python scripts/run_e3_optimization.py --floorplans results/actual/geometry \
    --algorithms random greedy annealing genetic --config configs/optimizer_fast.yaml
python scripts/run_e4_optimizers.py --floorplans results/actual/geometry \
    --config configs/optimizer_fast.yaml
python scripts/run_e5_weights.py --floorplans results/actual/geometry --algorithm greedy \
    --config configs/optimizer_fast.yaml
python scripts/run_e6_robustness.py --floorplans results/actual/geometry --algorithm greedy \
    --config configs/optimizer_fast.yaml
python scripts/run_e7_ablation.py --floorplans results/actual/geometry --algorithm greedy \
    --config configs/optimizer_fast.yaml
python scripts/run_synthetic_stress.py --config configs/optimizer_fast.yaml

# demo UI
streamlit run app/streamlit_app.py
```

The current suite has **133 passing tests**. Artifacts live under
`results/experiments/<experiment>/` (JSON + Markdown + PNG), `results/demo/`,
`results/experiments/real_rooms/`, and `results/survey/`.

---

## 11. References

- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified,
  Real-Time Object Detection. CVPR.
- Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8. Software,
  https://github.com/ultralytics/ultralytics.
- Yang, L., Kang, B., Huang, Z., Xu, X., Feng, J., & Zhao, H. (2024). Depth Anything V2.
  NeurIPS.
- Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer:
  Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS.
- Song, S., Lichtenberg, S. P., & Xiao, J. (2015). SUN RGB-D: A RGB-D Scene Understanding
  Benchmark Suite. CVPR.
- Kuznetsova, A., et al. (2020). The Open Images Dataset V4. International Journal of Computer
  Vision.
- Zou, C., Colburn, A., Shan, Q., & Hoiem, D. (2018). LayoutNet: Reconstructing the 3D Room
  Layout from a Single RGB Image. CVPR.
- Paschalidou, D., Kar, A., Shugrina, M., Kreis, K., Geiger, A., & Fidler, S. (2021). ATISS:
  Autoregressive Transformers for Indoor Scene Synthesis. NeurIPS.
- Merrell, P., Schkufza, E., & Koltun, V. (2011). Computer-Generated Residential Building
  Layouts. ACM Transactions on Graphics.

---

## Acknowledgments

Course staff; NVIDIA RTX 5060 mobile compute used for training and evaluation.

Open Images annotations: CC BY 4.0; images carry individual licenses (mostly CC BY 2.0) (Kuznetsova et al., 2020).
