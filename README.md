# WM_Driving_ViDAR (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `prediction.world_dynamics` |
| Learning paradigm (method) | supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **fail**, seed repeats 0/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this model did not converge, or did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - not better than the constant map
- val IoU of occupied cells, 0.5-2 s ahead: **0.1811** (reference: 0.1903)
- Training loss, first 10 % -> last 10 % of steps: 1.1614 -> 0.61528
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it converge

Have you trained this model successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings (learning rate, schedule, batch size, number of steps) or code changes that made it converge,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI tracking sequences, one front camera |
| Verdict | **fail** - not better than the constant map |
| Metric | val IoU of occupied cells, 0.5-2 s ahead = **0.1811** (reference: chance / trivial baseline = 0.1903) |
| Training loss, first 10 % → last 10 % | 1.1614 → 0.61528 |
| Compute | 0.054 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 0/4 pass |

![training loss](results/curve.png)

## Notes

ViDAR (Yang et al. 2023): camera history encoder, latent rendering of the bird's-eye-view features along the rays, autoregressive future decoder conditioned on the car motion. Workshop: occupied cells instead of point clouds; per step [0.19, 0.184, 0.178, 0.172], reference [0.19, 0.191, 0.19, 0.19]; with the images of other frames 0.1790; 4905 train / 813 val windows, 10000 steps, batch 6; peak VRAM 2.2 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/drive4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/drive4.py --model vidar
python - <<'EOF'
import json; print(json.load(open("runs/drv4_vidar/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
