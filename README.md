# Room Layout Optimization from a Single Photo

A computer-vision pipeline that reconstructs an editable 2D floor plan from a single RGB photograph, scores the furniture arrangement with an explicit constraint-based objective, and searches for better layouts using four optimization strategies. The system surfaces unreliable geometry through a built-in reliability gate rather than hiding it.

**Project page:** https://sash-19.github.io/room-layout-optimization/  
**Full report:** [docs/final_report.md](docs/final_report.md) | **Technical guide:** [docs/technical_guide.md](docs/technical_guide.md)

---

## Overview

Given one room photograph, the pipeline:

1. **Perception** — YOLOv8 detects 8 classes (bed, desk, chair, couch, table, cabinet, door, window); Depth Anything V2 estimates depth; SegFormer segments floor/wall.
2. **Geometry lifting** — Camera intrinsics from EXIF/config, RANSAC floor-plane fit, scale calibration (four modes), bottom-edge projection to place furniture footprints, rectangular room estimation.
3. **Explicit floor-plan JSON** — Room polygon, furniture (class, pose, dimensions), openings, scale metadata, reliability flags.
4. **Constraint-based scoring** — 4 hard constraints (overlap, outside-room, blocked-door, blocked-window) + 9 soft terms (walkable area, wall alignment, door reachability, etc.) on a 5 cm grid.
5. **Optimization** — Random search, greedy, simulated annealing, genetic algorithm; all share one sampler and scorer, keep locked furniture fixed, finish with coordinate-descent polish.
6. **Reliability gate** — Checks camera height, floor-mask coverage, room fit, plane-fit quality; reports `geometry_reliable: false` with reasons when the geometry cannot be trusted.
7. **Visualization** — 2D floor-plan PNGs, before/after comparisons, photo overlays (back-projected plan), Streamlit demo.

---

## Key Results (6 cached real rooms)

| Metric | Before | After |
|--------|--------|-------|
| Mean layout score | 0.786 | **0.856** |
| Feasible layouts | 0/6 | **4/6** |
| Detector mAP@0.5 (room-like test) | 0.125 (object-centric) | **0.256** (room-scale fine-tune) |
| Best optimizer | — | **Greedy** (ties annealing at ½ runtime) |

- Optimization improves every room; the two infeasible rooms fail due to perception geometry (room rectangle too small), not search.
- Ablation: only `overlap` and `door` prevent hard violations; `walk`/`clear`/`wall` affect quality; `path`/`pair`/`util`/`window` have little effect on this sample.
- Reliability gate flagged all four live photos (camera height, scale, floor-mask issues) — it has never passed a known-good result, so its false-positive rate is unvalidated.

---

## Quick Start

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Run tests (133 passing)
python -m pytest -q

# 3. End-to-end on a cached room (reuses perception)
python -m src.pipeline results/actual/perception/000000000139/input.jpg \
    --perception-dir results/actual/perception --algorithm greedy

# 4. Live run on a new photo (full perception + geometry + optimization)
python -m src.pipeline data/samples/openimages/d9ee0aa080c3f5a1.jpg \
    --out results/pipeline_openimages

# 5. Streamlit demo
streamlit run app/streamlit_app.py
```

**GPU** recommended for detector training/fine-tuning; not required for inference with small models. Training/eval scripts are pure Python and unit-tested without torch installed.

---

## Repository Structure

```
src/
├── schemas.py              # Detection, DepthMap, StructureMasks, FloorPlan
├── pipeline.py             # End-to-end CLI: perception -> plan -> score -> optimize -> render
├── perception/             # Detection, depth, segmentation, caching
├── geometry/               # Camera, floor plane, room boundary, lifting, scale
├── floorplan/              # Representation, priors, noise, synthetic layouts
├── scoring/                # Grid, constraints, soft terms, zones, weighted score
├── optimization/           # Random, greedy, annealing, genetic, sensitivity, reporting
└── viz/                    # Floor-plan plotting, comparisons, image overlays
```

Key configs: `configs/` (perception, geometry, scoring, optimizer budgets).  
Experiments: `scripts/run_e*.py` (E1–E7 + synthetic stress).  
Outputs: `results/` (perception, geometry, optimization, experiments).

---

## Documentation

| Document | Description |
|----------|-------------|
| [final_report.md](docs/final_report.md) | Full write-up: method, experiments, threats to validity, references |
| [technical_guide.md](docs/technical_guide.md) | Architecture, data contracts, datasets, results, failure modes, roadmap |
| [detection_v2_results.md](docs/detection_v2_results.md) | Two-stage detector training (Open Images → SUN RGB-D) |
| [final_slides.md](docs/final_slides.md) | Slide outline for presentation |

---

## Data & Weights

- **Room-scale detector weights** (YOLOv8s fine-tuned on SUN RGB-D + Open Images): `weights/roomlike_yolov8s_best.pt`
- **Room-like training set:** 7,993 images, 40,059 boxes (SUN RGB-D + Open Images subset, 70/15/15 split, zero leakage).
- **Cached real rooms:** 6 rooms under `results/actual/geometry/` with perception + floor plans + scores.
- **Open Images photos** used under CC BY 4.0 (Kuznetsova et al., 2020).

---

## Experiments (E1–E7)

| Experiment | Script | Output |
|------------|--------|--------|
| E1: Detector comparison | `run_e1_detector.py` | mAP@0.5, per-class AP |
| E2: Scale calibration | `run_e2_scale.py` | Mode comparison table |
| E3: Optimization vs. baseline | `run_e3_optimization.py` | Score deltas, feasibility, runtime |
| E4: Optimizer curves | `run_e4_optimizers.py` | Score vs. evaluations |
| E5: Weight sensitivity | `run_e5_weights.py` | Weight sweep tables |
| E6: Noise robustness | `run_e6_robustness.py` | Gain vs. injected noise |
| E7: Scoring ablation | `run_e7_ablation.py` | Term removal effects |
| Synthetic stress | `run_synthetic_stress.py` | Controlled failure repair |

Run all with `--config configs/optimizer_fast.yaml` for the fast budget used in the paper.

---

## Citation

If you use this work, please cite the final report or the repository:

```bibtex
@misc{roomlayout2024,
  author = {Karthik, Sashvath},
  title = {Room Layout Optimization from a Single Photo},
  year = {2024},
  url = {https://github.com/Sash-19/room-layout-optimization}
}
```

---

## License

Code: MIT License.  
Documentation and report: CC BY 4.0.  
Open Images annotations: CC BY 4.0; images carry individual licenses (mostly CC BY 2.0) (Kuznetsova et al., 2020).  
SUN RGB-D: See original dataset license.

---

## Roadmap

- Desk/table separation in detector (weakest class, AP@0.5 = 0.059)
- Hand-measured own-room dataset for metric ground truth
- Human preference survey
- Non-rectangular room boundary model
- Metric depth checkpoint as default
- Instance-level furniture dimensions from segmentation

---

## Acknowledgments

Course staff; NVIDIA RTX 5060 mobile compute used for training and evaluation.