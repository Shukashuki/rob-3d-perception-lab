# ROB 498/599 — 3D Robot Perception: lab starter code

Create the lab environment, then run the tests and experiments from this fork.

## Lab 1 implementation and offline verification

This fork includes implementations and a runner for parts B–E. The course
dataset is still needed for official metrics. In the course environment, run
`python -m pytest rob498/tests lab1/tests -q` for the synthetic contracts.

Once the course data is staged in the layout described in `lab1/dataset.py`,
run the following on an allocated GPU node:

```bash
python lab1/run_lab1.py --data /path/to/lab1 --out results/lab1 --part all
```

## Lab 1 ScanNet++ experiment

The split seed and training seed are both **0**. Part B uses 135 training
scenes and 15 validation scenes from the course's preprocessed
`shared_data/segmentation` split folders. Part C, D, and E share
`a08dda47a8`, which is excluded from both Part B splits.
[The fixed split configuration](configs/lab1_split.json) is also read by the
Great Lakes preparation job. Scene IDs match the course filenames.

<details>
<summary>Part B scene IDs</summary>

Training

```text
00dd871005 020312de8d 027cd6ea0f 0452249a1e 04d0dc245b 053a94cf68 068ba2946c
076c822ecc 07e6f56969 08bbbdcc3d 0a76e06478 0b0bb941b7 0cf2e9402d 0e350246d3
0f0191b10b 0f3474b837 0fa1fdd47b 108ec0b806 10eda02798 1117299565 12b2b1c6d9
196876abd7 1c4b893630 2267ee32f3 238b940049 25927bb04c 2f6f83ea1f 3583c4c70f
3878be46f0 390eda9157 394a542a19 3a520af32a 3aa115e55e 3ce6d36ab5 3f1e1610de
40b56bf310 4117a4f02c 46638cfd0f 49fe768553 4a1a3a7dc5 4ba22fa7e4 4e2db5058c
511061232 52599ae063 5654092cc2 58d446b708 58f6a5c5ec 5a269ba6fe 5d152fab1b
5d902f1593 5ea3e738c3 617dc40bca 623c973c56 646af5e14b 66ba53719a 684d4da1fe
6d89a7320d 7079b59642 7104910700000 72f527a47c 7739004a45 7b898d2d22 7c0ba828a9
7d75c00a32 7d8d37ca38 7e7d2e8640 7eac902fd5 7ed0e10b52 80ffca8a48 8254184bfc
88f265fe25 8b5caf3398 8c3169b088 8d0f714398 8e6ff28354 924b364b9f 927aacd5d1
934599022f 9471b8d485 98b4ec142f 98cc0b7c9a 9b74afd2d2 9bfbc75700 9d8fcc4215
a1d9da703c a492fe77aa a4c043ac48 a4f10da05d a56eda3549 a8f7f66985 aaa9c251de
ab4f373966 ad2d07fd11 adf4ab4a53 aea84db0de b09431c547 b0f057c684 b26e64c4b0
b37177e6c8 b4b39438f0 bb0ad8a081 bd9305480d be0ed6b33c c026d108e0 c178491bc5
c29b5e479c c3bc5e82c5 c465f388d1 c4ed7b5ebe c601466b77 c768a82cd0 ca0c580422
cab239278a cb7785f6ad d110b8f8b0 d240136ce4 d3b7d054c4 d82aaa88dc da1df716a5
daffc70503 db5293a870 dd636ce603 dd685be466 dfac5b38df e1fb8626c8 e3c1da58dd
e3e0617f98 e7d7e7799d e93cd5230e eee7eef8e5 f1e01af60a f1efd25854 f847086d15
fd8560cfd6 fdf7f5cd5d
```

Validation

```text
21d970d8de 31a2c91c43 3e8bba0176 7bc286c1b6 a980334473 ac48a9b736 bcd2436daf
bde1e479ad c49a8c6cff c50d2d1d42 c5439f4607 cc5237fd77 d755b3d9d8 f3d64c30f8
fb5a96b1a2
```

</details>

On an authenticated Great Lakes login shell, run:

```bash
bash scripts/submit_greatlakes.sh
```

If the class scratch directory lacks space for the environment, run
`ROB498_RUN_ROOT="$HOME" bash scripts/submit_greatlakes.sh` to place the run
and its environment in your home directory. The job reads the same shared data.

- **B** uses the class order in the course copy of
  `scannet_plus_plus/metadata/semantic_benchmark/top100.txt`. Source labels
  are matched by class name. Classes outside the list and invalid label IDs
  become `-100` and are ignored in training and scoring. Only XYZ is fed to the
  sparse U-Net. The job trains 2, 5, and 10 cm models from scratch and restores
  the highest validation mIoU checkpoint at each voxel size. E uses the
  5 cm checkpoint and takes obstacle IDs from the current class file.
- **C/D/E** share a deterministic pool of up to 200 iPhone RGB-D frames
  at 960×720. The preparation job starts from every tenth posed frame,
  spreads the added frames across the capture, preserves the 40 pilot frame
  assignments, and reserves every eighth selected frame that was not a pilot
  input. The original five held-out views stay in the test set. The job
  records the final view IDs in `data/splits.json` and `cameras.json`.
- **C** uses the original 30 initialization-view IDs and the original five
  early-stopping views. It fits on the remaining non-test views using RGB
  and camera calibration. **D** receives only RGB and tests nested subsets
  of 4, 8, 16, 32, and 64 non-test views. **E** uses the shared scene split,
  with sensor LiDAR depth for TSDF and the segmentation cloud. C, D and E use
  the aligned mesh as ground truth for their evaluations.
- **E** uses 4 cm TSDF voxels with a 288-cell per-axis cap. To rerun E from a
  formal run whose B, C, and D results are already saved, submit
  `scripts/greatlakes_part_e.sbatch` with the repo path and the existing run
  directory as its two arguments. It writes a new `results/e-<job_id>`
  directory within that run.
- The earlier 2,878-label and 40-view results are pilot measurements. The
  top-100 and dense-view scores must come from a fresh run of this configuration.
  Because the resolution and test pool also change, the pilot-to-dense score
  difference includes those changes along with any effect of adding views.

### Model and artifact details

- B trains three sparse U-Nets (2, 5 and 10 cm) from scratch on centered XYZ and
  restores the highest validation mIoU checkpoint at each size. Report the
  scene split and chosen obstacle class IDs. Use repeated
  `--obstacle-class ID` flags to measure a task-specific subset.
- C optimizes a fixed-budget set of Gaussians initialized from training RGB-D,
  with degree-zero colour and an L1 image loss. Held-out views are scored using
  PSNR, SSIM and LPIPS. Geometry samples the two longest local axes after
  floater filtering and rejects needles with longest/middle scale ratio > 12.
- D runs VGGT on RGB at four nested view counts. The largest reconstruction is
  aligned to the scene by one Sim(3) and passed to E. The timed quantity is the
  synchronized forward pass, with model loading and preprocessing excluded.
- E uses 2,000 observed queries and unsigned point-to-triangle distance for
  ground truth. The dense TSDF uses sensor depth and treats unknown space as
  free by default. Nearest-neighbour and Gaussian memory figures include
  resident arrays and KD-tree indices, excluding native tree-node overhead.

The runner writes per-part JSON, checkpoint/geometry artifacts, a run manifest
and the comparison table. Keep B/C/D outputs together for a later `--part e`
run. Use fresh output directories for changes to the scene or split. The
`*_errors.npz` files retain predicted points and their distances to the
reference, for qualitative error inspection.

AI assistance was used to implement the runner and parts B–E. Official
experiment results and conclusions still need to be measured and documented.

```bash
git clone https://github.com/bucherb/rob-3d-perception-lab.git && cd rob-3d-perception-lab
conda env create -f environment.yml && conda activate rob498
pip install -e .
python scripts/check_env.py            # on a GPU node: python scripts/check_env.py --gpu
pytest rob498/tests lab1/tests -v
```

## What the upstream starter provides

**Provided:** the shared `rob498/` package — SE(3) conventions, evaluation
metrics, file I/O in the exact deliverable formats, and the summary-table
builders. Plus, in `lab1/`, the plumbing around the algorithms: data
structures, the runner CLI, and helpers that are not the thing being assessed.

The upstream starter leaves the assessed algorithms to the student. The
implementations in this fork follow the same public interfaces.

The split follows the course policy: *you may not import a library that
implements the core algorithm you were asked to write.* So the TSDF baseline in
Lab 1 E2 may be fused with Open3D because it is a baseline, and the occupancy
query on it is yours.

## Why use the provided metrics rather than your own

Two reasons, both of which have cost students points in the past.

**Comparability.** "Accuracy" and "completeness" have several definitions in the
reconstruction literature and the numbers do not transfer between them. Lab 1
compares a splat surface (C3) with a feed-forward reconstruction (D3) *at one
fixed threshold*. That comparison is meaningless if the two used different
conventions, so `rob498.metrics.accuracy_completeness` fixes one and documents it.

**Traps that are easy to miss.** `ate_rmse` aligns before measuring, because
an unaligned ATE mostly measures how two world frames differ.
`iou_from_confusion` returns NaN for classes absent from both prediction and
truth rather than 0.0, which otherwise silently drags mIoU down. `read_tum`
matches trajectories *by timestamp*, because comparing by index produces a
plausible-looking wrong number.

If you think a provided metric is wrong, say so in your report with evidence.
That is a legitimate finding and it is graded as one.

## Layout

```
rob498/                 shared, provided
  se3.py                conventions, helpers, exp/log/adjoint -- all provided
  metrics.py            ATE, RPE, accuracy/completeness, IoU, binary rates, bootstrap CI
  io3d.py               TUM trajectories, depth back-projection, PLY, JSON, mesh sampling
  report.py             the required summary tables
  config.py             seeding + RunManifest (captures your run conditions)

  tests/                must pass from day one: `pytest rob498/tests`

lab1/  dataset.py (provided loader)
       segmentation.py splatting.py feedforward.py downstream.py  run_lab1.py
```

`lab1/tests/test_contracts.py` checks your code against the conventions. Run it early and often.

## Lab interfaces

Each function's docstring gives the part, the points, and what it must return. The handout's
point values are per part, and a part's report questions are graded alongside
its code.

| Part | File | Implement | Provided, use these |
|---|---|---|---|
| B1 (12) | `lab1/segmentation.py` | `build_model`, `train`, `evaluate` | `voxelize`, `SegmentationResult.metrics` |
| B2 (7) | `lab1/segmentation.py` | `voxel_size_ablation` | |
| B3 (6) | `lab1/segmentation.py` | nothing new; report questions | `SegmentationResult.subset_miou` |
| C1 (8) | `lab1/splatting.py` | `fit_splats` | `SplatModel` (with `validate`, `memory_mb`), `psnr` |
| C2 (6) | `lab1/splatting.py` | `extract_surface` | `filter_floaters` |
| C3 (6) | `lab1/splatting.py` | `evaluate_geometry` | `rob498.metrics` |
| D1 (5) | `lab1/feedforward.py` | `run_vggt` (no poses, no intrinsics) | `FeedForwardResult` |
| D2 (5) | `lab1/feedforward.py` | nothing new; report questions | `align_to_ground_truth`, `apply_sim3` |
| D3 (5) | `lab1/feedforward.py` | `evaluate_geometry` (takes D2's `sim3`) | `rob498.metrics` |
| E1 (8) | `lab1/downstream.py` | `label_ground_truth_occupancy` | `sample_task_configurations` (the 2,000 test positions, already restricted to observed space) |
| E2 (18) | `lab1/downstream.py` | `__init__`, `is_occupied` and `memory_mb` on each of `SegmentationOccupancy`, `SplatOccupancy`, `FeedForwardOccupancy`, and the `TSDFOccupancy` baseline | `evaluate_representations`, `time_queries` (the fixed query harness; do not modify) |
| E3 (10) | `lab1/downstream.py` | nothing new; explain the mechanism | `find_ranking_flip` |
| E4 (4) | report only | | |

The runner wires the parts together in `_run_part` in `lab1/run_lab1.py`.

```bash
python lab1/run_lab1.py --data data/lab1 --out results/ --part b   # or c, d, e, all
```

## The contract tests

```bash
pytest lab1/tests -v
```

They check **conventions and shapes, not correctness**. They cannot tell you
your occupancy query is right. They can tell you that your poses are inverted,
that a splat model stores log-scales where metres are expected, or that a
query returns the wrong shape — which is where people lose points on work they actually did.
`pytest rob498/tests` covers the provided package and must pass before you start.

Tests for functions you have not written yet **skip** rather than fail, so the
suite stays useful throughout.

## Conventions, in one place

Read the `rob498/se3.py` docstring before writing any code. The short version:

- A pose `T_wc` maps points **from** the child frame **into** the parent:
  `p_w = T_wc @ p_c`.
- Twists are ordered **`(v, omega)` — translation first.** Much of the
  literature uses the opposite, and so does GTSAM. Mix them and an adjoint comes
  out silently block-transposed.
- Perturbations are right: `T = T_bar @ exp(xi)`.
- Metres, radians, right-handed.
- Quaternions are `(qx, qy, qz, qw)` — **scalar last** — because that is what
  the TUM format specifies.

## Reporting numbers

The handout is blunt about this: a row reading `VGGT: 0.03` is worth nothing; one
that names the sequence, the trial count, the seed, and the hardware is worth
full marks even if the number is bad.

`RunManifest` captures all of that automatically:

```python
from rob498.config import RunManifest
m = RunManifest(run_name="vggt_scene0", seed=0)
m.add_param("n_frames", 32)
m.add_result("ate_rmse_m", 0.031)
m.save("results/vggt_scene0")
print(m.conditions_line())
# seed=0, n_frames=32, NVIDIA A40
```

`Table.to_markdown()` **refuses to render without conditions set.** That is
deliberate. Pass `strict=False` only for a table that genuinely has no run
conditions.

## Environments

One `environment.yml` covers the lab, on Great Lakes and on a laptop. Conda
provides only Python; every package is installed by pip, with the versions
pinned that matter for reproducibility (torch 2.5.1, open3d 0.18.0, gsplat
1.5.3, a fixed VGGT commit).

**Great Lakes (where the graded runs happen).** Parts B, C and D need a GPU with
≥16 GB. Create the environment once on a login node, then on a GPU node:

```bash
module load cuda/12.x                 # any 12.x -- `module avail cuda`; needed once, for gsplat
conda activate rob498
python scripts/check_env.py --gpu     # first run compiles gsplat's kernels: several minutes
```

The torch wheel carries its own CUDA runtime, so the CUDA module matters only
for that one gsplat compile. Colab will not carry a 3DGS fit or a long VGGT
forward pass, and you will lose a day discovering that.

**Laptop (macOS on Apple silicon, or Linux).** The same commands work; gsplat
and spconv are Linux + CUDA only and are skipped on macOS. Every contract test,
the data loader, and the Part E queries run on CPU, so you can develop there and
send the heavy runs to Great Lakes. Intel Macs are not supported (PyTorch no
longer publishes wheels for them).

**VGGT weights.** Part D downloads the 1B-parameter checkpoint (~5 GB) from
Hugging Face on first use. If a compute node cannot reach Hugging Face, download
it once on a login node (`hf download facebook/VGGT-1B`) or save
`model.pt` somewhere and `export VGGT_WEIGHTS=/path/to/model.pt`.

Run `lab1/fetch_data.py` **the day the lab is released**. The ScanNet++
data needs you to have accepted the dataset terms, which takes time to approve.
`lab1/fetch_data.py` downloads, verifies and unpacks to `data/lab1/`;
`lab1/dataset.py` documents the layout and loads it -- including the camera
convention (OpenCV axes, camera-to-world), which is the one ScanNet++'s own
`transforms.json` does *not* use.

## Generative AI

Permitted, per the course policy. You are responsible for everything you submit:
if you cannot explain a line of your code in office hours, it does not count as
yours. Note in your README where you used it substantially.

Worth saying plainly: these stubs are unusually detailed about *why* each piece
is hard, and an assistant can turn a detailed docstring into plausible code very
quickly. The parts of the lab that carry the most points — the mechanistic
explanation in Lab 1 C3 and the ranking flip in Lab 1 E3 — are the parts where plausible is worth nothing and only having looked
at your own results helps.

## Getting help

Bring the failing test, the command you ran, and the traceback. "Lab 1 doesn't
work" is hard to help with; `pytest lab1/tests -k floater` and its output is easy.
