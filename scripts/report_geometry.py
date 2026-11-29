"""Reproduce and plot the C/D collision disagreements from a completed run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab1.dataset import load_eval_scene
from lab1.downstream import (
    FeedForwardOccupancy, SplatOccupancy, label_ground_truth_occupancy,
    sample_task_configurations,
)
from lab1.feedforward import FeedForwardResult
from lab1.run_lab1 import eval_scene_digest
from lab1.splatting import SplatModel
from rob498.metrics import binary_rates


def results_for_geometry(run, occupancy_file, out):
    original = run / "results"
    occupancy = json.loads(occupancy_file.read_text())
    scene = load_eval_scene(run / "data")
    c_meta = json.loads((original / "splats.json").read_text())
    d_meta = json.loads((original / "vggt.json").read_text())[-1]
    digest = eval_scene_digest(scene)
    if any(record["scene_digest"] != digest for record in (c_meta, d_meta)):
        raise ValueError("C/D artifacts are from a different evaluation scene")

    with np.load(original / "splats.npz", allow_pickle=False) as saved:
        fields = {name: saved[name] for name in saved.files}
    splats = SplatModel(**fields)
    with np.load(original / "vggt.npz", allow_pickle=False) as saved:
        sim3 = saved["sim3"]
        vggt = FeedForwardResult(**{name: saved[name] for name in saved.files if name != "sim3"})
    radius = occupancy["radius_m"]
    seed = occupancy["seed"]
    points = sample_task_configurations(scene, n=occupancy["n_queries"], seed=seed,
                                       robot_radius_m=radius)
    gt = label_ground_truth_occupancy(points, *scene.gt_mesh(), robot_radius_m=radius)
    c = SplatOccupancy(splats, radius).is_occupied(points)
    d = FeedForwardOccupancy(vggt, sim3, radius).is_occupied(points)
    for name, predictions in (("3dgs", c), ("vggt", d)):
        observed = binary_rates(predictions, gt)
        expected = occupancy["representations"][name]
        if any(observed[key] != expected[key] for key in ("tp", "tn", "fp", "fn")):
            raise ValueError(f"{name} collision counts do not reproduce Part E")
    c_only = gt & c & ~d
    d_only = gt & d & ~c
    both_miss = gt & ~c & ~d
    gt_surface = scene.gt_points(n=40_000, seed=seed)
    np.savetxt(out / "collision_queries.csv", np.column_stack([points, gt, c, d]),
               header="x_m,y_m,z_m,gt_collision,gs_collision,vggt_collision",
               fmt=["%.7f"] * 3 + ["%d"] * 3, delimiter=",", comments="")
    (out / "collision_disagreements.json").write_text(json.dumps({
        "n_queries": len(points), "seed": seed, "radius_m": radius,
        "collision_positions": int(gt.sum()),
        "only_3dgs_detected": int(c_only.sum()), "only_vggt_detected": int(d_only.sum()),
        "both_missed": int(both_miss.sum()), "both_detected": int((gt & c & d).sum()),
    }, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    for ax, vertical, label in zip(axes, (1, 2), ("Y", "Z"), strict=True):
        ax.scatter(gt_surface[:, 0], gt_surface[:, vertical], s=1,
                   c="#c5cbd1", alpha=0.30, linewidths=0, rasterized=True)
        for mask, color, name in (
            (c_only, "#1775a0", "Only 3DGS detected"),
            (d_only, "#cf682c", "Only VGGT detected"),
            (both_miss, "#5a4a78", "Both missed"),
        ):
            ax.scatter(points[mask, 0], points[mask, vertical], s=13, c=color,
                       linewidths=0, label=f"{name} ({mask.sum()})")
        ax.set(xlabel="X (m)", ylabel=f"{label} (m)", aspect="equal")
    axes[0].legend(loc="best", fontsize=8, frameon=True)
    fig.savefig(out / "collision_disagreements.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained", sharex=True,
                             sharey="row")
    lo, hi = gt_surface.min(axis=0) - 0.20, gt_surface.max(axis=0) + 0.20
    rng = np.random.default_rng(seed)
    for col, (stem, name) in enumerate((("splat", "3DGS"), ("vggt", "VGGT"))):
        with np.load(original / f"{stem}_errors.npz", allow_pickle=False) as saved:
            selection = rng.choice(len(saved["points"]), min(30_000, len(saved["points"])),
                                   replace=False)
            coords = saved["points"][selection]
            error = saved["distance_m"][selection]
        for (row, vertical, label) in ((0, 1, "Y"), (1, 2, "Z")):
            ax = axes[row, col]
            ax.scatter(gt_surface[:, 0], gt_surface[:, vertical], s=1, c="#abb4bd",
                       alpha=0.35, linewidths=0, rasterized=True)
            image = ax.scatter(coords[:, 0], coords[:, vertical], c=error * 100, s=2,
                               cmap="magma", vmin=0, vmax=10, alpha=0.75, linewidths=0,
                               rasterized=True)
            ax.set(xlabel="X (m)", ylabel=f"{label} (m)", aspect="equal")
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[vertical], hi[vertical])
            if row == 0:
                ax.set_title(name)
    fig.colorbar(image, ax=axes, label="Distance to sampled GT surface (cm)", extend="max")
    fig.savefig(out / "geometry_against_gt.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("occupancy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results_for_geometry(args.run, args.occupancy, args.output)


if __name__ == "__main__":
    main()
