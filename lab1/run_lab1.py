#!/usr/bin/env python3
"""Lab 1 driver.

    python lab1/run_lab1.py --data data/lab1 --out results/ --part all

`--data` is the directory fetch_data.py unpacked; lab1/dataset.py documents its
layout and loads it.

Produces results/tables.md containing the representation-comparison table that
the handout calls "the centre of the report", plus manifest.json.

Part E needs B, C, and D to have run -- it compares them. Run the earlier parts
first and cache their outputs to --out.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rob498 import report                          # noqa: E402
from rob498.config import RunManifest              # noqa: E402

PARTS = ["b", "c", "d", "e"]


def eval_scene_digest(scene):
    """Identify identical scene inputs across different compute hosts."""
    digest = hashlib.sha256()
    paths = [scene.root / "cameras.json", scene.root / "mesh.ply"]
    for name in scene.names:
        paths.extend([scene.image_path(name), scene.root / "depth" / f"{name}.png"])
    for path in paths:
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--part", choices=[*PARTS, "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seg-patience", type=int)
    ap.add_argument("--seg-min-epochs", type=int, default=0)
    ap.add_argument("--splat-iterations", type=int, default=30_000)
    ap.add_argument("--splat-early-stop", action="store_true",
                    help="select 3DGS checkpoint on a validation subset of training views")
    ap.add_argument("--vggt-views", type=int, nargs="+", default=[4, 8, 16, 24])
    ap.add_argument("--vggt-warmup", action="store_true",
                    help="warm up VGGT once per input shape before reporting inference timing")
    ap.add_argument("--gt-samples", type=int, default=200_000,
                    help="number of sampled mesh points for the shared C/D metric")
    ap.add_argument("--obstacle-class", action="append", type=int,
                    help="Part E obstacle class ID; repeat for each class (default: all)")
    ap.add_argument("--tsdf-voxel-size", type=float, default=0.04)
    ap.add_argument("--tsdf-max-resolution", type=int, default=256,
                    help="maximum number of TSDF cells per axis in Part E")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recon-threshold", type=float, default=0.05,
                    help="One threshold for C3 and D3, so the splat and "
                         "feed-forward numbers are comparable.")
    ap.add_argument("--robot-radius", type=float, default=0.15,
                    help="Part E: radius (m) of the spherical "
                         "robot, the same for every representation and the GT.")
    args = ap.parse_args()
    if args.gt_samples < 1:
        ap.error("--gt-samples must be positive")
    if args.tsdf_max_resolution < 1:
        ap.error("--tsdf-max-resolution must be positive")

    if not args.data.exists():
        print(f"error: {args.data} does not exist. Run fetch_data.py. Note the "
              f"ScanNet++ subset needs you to have accepted the dataset terms, "
              f"which takes time to approve.", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(run_name="lab1", seed=args.seed)
    manifest.add_param("data", str(args.data.resolve()))
    manifest.add_param("recon_threshold_m", args.recon_threshold)
    manifest.add_param("gt_samples", args.gt_samples)
    manifest.add_param("robot_radius_m", args.robot_radius)

    table = report.lab1_summary_table()
    table.notes = ("Fidelity is validation mIoU for segmentation and geometric F-score "
                   "for 3DGS/VGGT. Compare only rows using the same fidelity metric. "
                   "Task metric is collision classification accuracy.")
    parts = PARTS if args.part == "all" else [args.part]
    completed, failed = [], []

    for part in parts:
        print(f"\n=== Part {part.upper()} " + "=" * 50)
        if part == "e" and failed:
            print("  skipped because a prerequisite part failed in this run")
            failed.append(part)
            continue
        try:
            _run_part(part, args, manifest, table)
            completed.append(part)
        except NotImplementedError as e:
            print(f"  not implemented: {e}")
            failed.append(part)
        except Exception:
            print("  FAILED with an exception:")
            traceback.print_exc()
            failed.append(part)

    manifest.save(args.out)
    table.conditions = manifest.conditions_line()
    report.write_report_bundle(args.out, [table])
    print("\n" + "=" * 62)
    print(f"completed: {completed or 'none'}   outstanding: {failed or 'none'}")
    return int(bool(failed))


def _run_part(part, args, manifest, table) -> None:
    import torch
    from dataclasses import asdict

    import dataset
    import downstream
    import feedforward
    import segmentation
    import splatting
    from rob498.io3d import write_json, write_ply_points

    def save_json(name, values):
        def plain(value):
            if isinstance(value, np.generic):
                return plain(value.item())
            if isinstance(value, float) and not np.isfinite(value):
                return None
            if isinstance(value, np.ndarray):
                return plain(value.tolist())
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            return value
        write_json(args.out / f"{name}.json", plain(values))

    def plot_tradeoff(name, x, x_label, y1, y1_label, y2, y2_label):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(7, 3), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        for axis, y, label in zip(axes, (y1, y2), (y1_label, y2_label), strict=True):
            axis.plot(x, y, marker="o")
            axis.set(xlabel=x_label, ylabel=label)
            axis.grid(alpha=0.3)
        figure.savefig(args.out / f"{name}.png", dpi=150)

    torch.manual_seed(args.seed)
    if part == "b":
        from collections.abc import Sequence

        class FileSceneSequence(Sequence):
            def __init__(self, paths, label_remap):
                self.paths = paths
                self.label_remap = label_remap

            def __len__(self):
                return len(self.paths)

            def __getitem__(self, index):
                return dataset.load_seg_scene(self.paths[index], self.label_remap)

        classes = dataset.load_class_names(args.data)
        label_remap = dataset.load_label_remap(args.data)
        train = FileSceneSequence(dataset.segmentation_paths(args.data, "train"), label_remap)
        val = FileSceneSequence(dataset.segmentation_paths(args.data, "val"), label_remap)
        train_ids = {path.stem for path in train.paths}
        val_ids = {path.stem for path in val.paths}
        if train_ids & val_ids:
            raise ValueError("segmentation train/val scene IDs overlap")
        models, histories = {}, {}
        start = time.perf_counter()
        for size in (0.02, 0.05, 0.10):
            def log_epoch(record):
                print(f"segmentation {size*100:g} cm: {record}", flush=True)

            print(f"Training segmentation at {size*100:g} cm", flush=True)
            model = segmentation.build_model(num_classes=len(classes)).to(args.device)
            models[size], histories[str(size)] = segmentation.train(
                model, train, val, epochs=args.epochs, voxel_size=size, seed=args.seed,
                patience=args.seg_patience, min_epochs=args.seg_min_epochs,
                min_delta=0.0001, on_epoch=log_epoch)
            filename = "segmentation.pt" if size == 0.05 else f"segmentation_{size*100:g}cm.pt"
            torch.save(models[size].state_dict(), args.out / filename)
        build_time = time.perf_counter() - start
        rows = segmentation.voxel_size_ablation(models, val)
        obstacle = args.obstacle_class if args.obstacle_class is not None else list(range(len(classes)))
        if any(i < 0 or i >= len(classes) for i in obstacle):
            raise ValueError("obstacle class is outside the dataset class list")
        for row in rows:
            iou = np.asarray(row["per_class_iou"])[obstacle]
            row["obstacle_miou"] = float(np.nanmean(iou)) if np.isfinite(iou).any() else None
        save_json("segmentation", dict(classes=classes, train=sorted(train_ids),
                                       val=sorted(val_ids), epochs=histories, ablation=rows,
                                       obstacle_classes=obstacle, build_time_s=build_time,
                                       voxel_size_m=0.05, seed=args.seed,
                                       early_stopping=dict(patience=args.seg_patience,
                                                           min_epochs=args.seg_min_epochs,
                                                           min_delta=0.0001)))
        plot_tradeoff("segmentation_ablation", [row["voxel_size_m"] * 100 for row in rows],
                      "Voxel size (cm)", [row["miou"] for row in rows], "Validation mIoU",
                      [row["latency_ms"] for row in rows], "Inference (ms/scene)")
        table.rows[0][1:4] = [rows[1]["miou"], None, build_time]
        return

    scene = dataset.load_eval_scene(args.data)
    scene_digest = eval_scene_digest(scene)
    manifest.add_param("eval_data", str(scene.root.resolve()))
    manifest.add_param("train_views", len(scene.train))
    manifest.add_param("test_views", len(scene.test))
    if part == "c":
        fit_names = scene.train
        val_names = []
        val_history = []
        fit_options = {}
        if args.splat_early_stop:
            val_names = scene.splat_validation or scene.train[3::7]
            fit_names = [name for name in scene.train if name not in val_names]
            if not val_names or not fit_names:
                raise ValueError("need at least four training views for a 3DGS validation split")
            def log_validation(record):
                val_history.append(record)
                print(f"3DGS validation: {record}", flush=True)

            fit_options = dict(validation=(scene.images(val_names), scene.poses(val_names)),
                               on_validation=log_validation)
        init_names = scene.splat_initialization or fit_names
        xyz, rgb = scene.fused_points(init_names)
        model = splatting.fit_splats(scene.images(fit_names), scene.poses(fit_names), scene.K,
                                    args.splat_iterations, initial_points=xyz,
                                    initial_colors=rgb, device=args.device, seed=args.seed, **fit_options)
        surface = splatting.extract_surface(model)
        geometry = splatting.evaluate_geometry(surface, scene.gt_points(n=args.gt_samples, seed=args.seed),
                                               args.recon_threshold)
        scores = splatting.score_held_out(model, scene, args.device)
        np.savez_compressed(args.out / "splats.npz", **asdict(model))
        write_ply_points(args.out / "splat_surface.ply", surface)
        np.savez_compressed(args.out / "splat_errors.npz", points=surface,
                            distance_m=geometry.dist_pred_to_gt)
        save_json("splats", dict(**model.summary(), **scores, geometry=geometry.summary(),
                                 train_views=fit_names, validation_views=val_names,
                                 initialization_views=init_names,
                                 test_views=scene.test, iterations=model.fit_steps,
                                 best_iteration=model.best_step,
                                 iteration_cap=args.splat_iterations, validation_history=val_history,
                                 stop_reason=("validation_plateau" if val_history and
                                              val_history[-1]["checks_without_improvement"] >= 5
                                              else "iteration_cap"),
                                 eval_root=str(scene.root.resolve()),
                                 scene_digest=scene_digest,
                                 gt_samples=args.gt_samples, gt_seed=args.seed))
        table.rows[1][1:4] = [geometry.f_score, model.memory_mb(), model.fit_time_s]
        return
    if part == "d":
        if min(args.vggt_views) < 3 or max(args.vggt_views) > len(scene.train):
            raise ValueError("--vggt-views counts require 3 to len(train) views")
        import os
        from vggt.models.vggt import VGGT

        weights = os.environ.get("VGGT_WEIGHTS")
        if weights:
            model = VGGT()
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        else:
            model = VGGT.from_pretrained("facebook/VGGT-1B")
        model.to(args.device).eval()
        order = np.random.default_rng(args.seed).permutation(len(scene.train))
        rows = []
        gt = scene.gt_points(n=args.gt_samples, seed=args.seed)
        for count in sorted(set(args.vggt_views)):
            ids = [scene.train[i] for i in sorted(order[:count])]
            image_paths = scene.image_paths(ids)
            if args.vggt_warmup:
                feedforward.run_vggt(image_paths, view_ids=ids, device=args.device, model=model)
            result = feedforward.run_vggt(image_paths, view_ids=ids,
                                          device=args.device, model=model)
            alignment = feedforward.align_to_ground_truth(result.poses, scene.poses(ids))
            sim3 = alignment.pop("sim3")
            geometry = feedforward.evaluate_geometry(result, gt, args.recon_threshold, sim3)
            rows.append(dict(**result.summary(), alignment=alignment, geometry=geometry.summary(),
                             view_ids=ids, sim3=sim3, warmup=args.vggt_warmup))
            print(f"VGGT {count} views: geometry F-score={geometry.f_score:.4f}", flush=True)
        data = asdict(result)
        np.savez_compressed(args.out / "vggt.npz", **data, sim3=sim3)
        aligned = feedforward.apply_sim3(sim3, result.points)
        write_ply_points(args.out / "vggt_aligned.ply", aligned)
        np.savez_compressed(args.out / "vggt_errors.npz", points=aligned,
                            distance_m=geometry.dist_pred_to_gt)
        for row in rows:
            row["eval_root"] = str(scene.root.resolve())
            row["scene_digest"] = scene_digest
            row["gt_samples"] = args.gt_samples
            row["gt_seed"] = args.seed
        save_json("vggt", rows)
        plot_tradeoff("vggt_scaling", [row["n_views"] for row in rows], "Input views",
                      [row["wall_clock_s"] for row in rows], "Forward time (s)",
                      [row["peak_gpu_mb"] for row in rows], "Peak GPU allocation (MiB)")
        table.rows[2][1:4] = [geometry.f_score, result.memory_mb(), result.wall_clock_s]
        return
    if part == "e":
        import json

        seg_meta = json.loads((args.out / "segmentation.json").read_text())
        splat_meta = json.loads((args.out / "splats.json").read_text())
        vggt_meta = json.loads((args.out / "vggt.json").read_text())[-1]
        if any((meta["scene_digest"] != scene_digest if "scene_digest" in meta
                else meta["eval_root"] != str(scene.root.resolve())) or
               meta.get("gt_samples", 200_000) != args.gt_samples or
               meta.get("gt_seed", args.seed) != args.seed or
               meta["geometry"]["threshold_m"] != args.recon_threshold
               for meta in (splat_meta, vggt_meta)):
            raise ValueError("Part E requires Parts C/D outputs for the same scene and threshold")
        with np.load(args.out / "splats.npz", allow_pickle=False) as saved:
            fields = dict(saved)
            for key in ("fit_time_s", "peak_gpu_mb"):
                fields[key] = float(fields[key])
            splats = splatting.SplatModel(**fields)
        with np.load(args.out / "vggt.npz", allow_pickle=False) as saved:
            result = feedforward.FeedForwardResult(**{key: saved[key] for key in saved if key != "sim3"})
            sim3 = saved["sim3"]
        classes = dataset.load_class_names(args.data)
        if classes != seg_meta["classes"]:
            raise ValueError("Part E class list differs from the segmentation checkpoint")
        model = segmentation.build_model(num_classes=len(classes)).to(args.device)
        model.load_state_dict(torch.load(args.out / "segmentation.pt", map_location=args.device,
                                         weights_only=True))
        model.eval()
        xyz, _ = scene.fused_points()
        obstacle = args.obstacle_class if args.obstacle_class is not None else seg_meta["obstacle_classes"]
        if any(i < 0 or i >= len(classes) for i in obstacle):
            raise ValueError("obstacle class is outside the dataset class list")
        with torch.inference_mode():
            labels = segmentation.predict_labels(model, xyz, 0.05).cpu().numpy()
        radius = args.robot_radius
        start = time.perf_counter()
        tsdf = downstream.TSDFOccupancy([scene.depth(view) for view in scene.train],
                                        scene.poses(scene.train), scene.K,
                                        voxel_size_m=args.tsdf_voxel_size, robot_radius_m=radius,
                                        max_resolution=args.tsdf_max_resolution)
        tsdf_s = time.perf_counter() - start
        queries = [downstream.SegmentationOccupancy(xyz, labels, obstacle, radius),
                   downstream.SplatOccupancy(splats, radius),
                   downstream.FeedForwardOccupancy(result, sim3, radius), tsdf]
        points = downstream.sample_task_configurations(scene, n=2000, seed=args.seed,
                                                       robot_radius_m=radius)
        gt = downstream.label_ground_truth_occupancy(points, *scene.gt_mesh(), robot_radius_m=radius)
        stats = downstream.evaluate_representations(queries, points, gt)
        fidelity = {"3dgs": splat_meta["geometry"]["f_score"],
                    "vggt": vggt_meta["geometry"]["f_score"]}
        flips = downstream.find_ranking_flip(
            fidelity, {key: row["false_negative_rate"] for key, row in stats.items()},
            higher_is_better_task=False)
        rows = zip(queries, [seg_meta["ablation"][1]["miou"], *fidelity.values(), None],
                   [seg_meta["build_time_s"], splats.fit_time_s, result.wall_clock_s, tsdf_s],
                   strict=True)
        for index, (query, score, seconds) in enumerate(rows):
            row = stats[query.name]
            table.rows[index][1:] = [score, row["memory_mb"], float(seconds),
                                     row["query_latency_ms"], row["accuracy"],
                                     row["false_negative_rate"]]
        save_json("occupancy", dict(radius_m=radius, seed=args.seed, n_queries=len(points),
                                   obstacle_classes=obstacle, tsdf_voxel_size_m=args.tsdf_voxel_size,
                                   tsdf_resolution=tsdf.tsdf.shape[0],
                                   tsdf_max_resolution=args.tsdf_max_resolution,
                                   representations=stats, lower_fn_rate_ranking_flips=flips))


if __name__ == "__main__":
    raise SystemExit(main())
