"""Stage the course ScanNet++ subset in a private directory on Great Lakes."""
import argparse
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab1.dataset import GL_TO_CV, load_eval_scene


def stage_segmentation(source, target, scene_id, seed, train_count, val_count,
                       include=None, top100=None):
    rng = np.random.default_rng(seed)
    scenes = {}
    include = {} if include is None else include
    for split, count in (("train", train_count), ("val", val_count)):
        available = {p.stem: p for p in sorted((source / split).glob("*.npz"))
                     if scene_id not in p.stem}
        required = set(include.get(split, ()))
        if required - available.keys():
            raise ValueError(f"{split}: existing scene(s) missing or excluded: "
                             f"{sorted(required - available.keys())}")
        if not len(required) <= count <= len(available):
            raise ValueError(f"{split}: wanted {count}, need {len(required)}, have {len(available)}")
        remaining = sorted(available.keys() - required)
        additional = rng.choice(remaining, count - len(required), replace=False)
        entries = [available[key] for key in sorted(required | set(additional))]
        (target / split).mkdir(parents=True)
        for path in entries:
            if not path.is_file():
                raise FileNotFoundError(path)
            (target / split / path.name).symlink_to(path)
        scenes[split] = [path.stem for path in entries]
    if set(scenes["train"]) & set(scenes["val"]):
        raise ValueError("segmentation train and validation overlap")
    if top100 is None:
        (target / "classes.txt").symlink_to(source / "classes.txt")
    else:
        classes = [name.strip() for name in top100.read_text().splitlines() if name.strip()]
        if len(classes) != 100 or len(set(classes)) != 100:
            raise ValueError(f"{top100}: expected 100 distinct class names")
        raw = [name.strip() for name in (source / "classes.txt").read_text().splitlines()
               if name.strip()]
        index = {name: i for i, name in enumerate(classes)}
        remap = np.array([index.get(name, -100) for name in raw], dtype=np.int64)
        if not np.any(remap >= 0):
            raise ValueError(f"{top100}: no names match the course class list")
        (target / "classes.txt").write_text("\n".join(classes) + "\n")
        np.save(target / "label_remap.npy", remap, allow_pickle=False)
    return scenes


def frame_index(key):
    match = re.search(r"(\d+)(?:\.[^./]+)?$", str(key))
    if match is None:
        raise ValueError(f"cannot map pose key {key!r} to a video frame")
    return int(match[1])


def load_poses(path):
    meta = json.loads(path.read_text())
    aligned = meta.get("aligned_poses", meta.get("aligned_pose"))
    if "intrinsic" in meta and aligned is not None:
        pairs = aligned.items() if isinstance(aligned, dict) else enumerate(aligned)
        records = ((key, pose, meta["intrinsic"]) for key, pose in pairs)
    else:
        records = ((key, value.get("aligned_pose"), value.get("intrinsic"))
                   for key, value in meta.items() if isinstance(value, dict))
    intrinsics, poses = {}, {}
    for key, value, intrinsic in records:
        if value is None or intrinsic is None:
            continue
        pose = np.asarray(value, dtype=float).reshape(4, 4)
        K = np.asarray(intrinsic, dtype=float).reshape(3, 3)
        if not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
            continue
        if not np.isfinite(K).all() or not np.allclose(K[2], [0, 0, 1]) or min(K[0, 0], K[1, 1]) <= 0:
            continue
        u, singular, vt = np.linalg.svd(pose[:3, :3])
        if singular.min() < 1e-6 or np.linalg.det(u @ vt) < 0:
            continue
        pose[:3, :3] = u @ vt
        index = frame_index(key)
        poses[index] = pose
        intrinsics[index] = K
    if not poses:
        raise ValueError(f"no frames with aligned_pose and intrinsic in {path}; "
                         f"sample keys: {list(meta)[:5]}")
    return intrinsics, poses


def depth_frames(path, wanted):
    """Extract selected iPhone sensor-depth frames, in millimetres."""
    shape = (192, 256)
    result = {}

    def metres_to_mm(buffer):
        values = np.frombuffer(buffer, dtype="<f4").reshape(shape)
        values = np.where(np.isfinite(values), values, 0)
        return np.clip(values * 1000, 0, 65535).astype(np.uint16)

    try:
        raw = zlib.decompress(path.read_bytes(), wbits=-zlib.MAX_WBITS)
    except zlib.error:
        raw = None
    if raw is not None:
        size = shape[0] * shape[1] * 4
        if len(raw) % size:
            raise ValueError("global depth stream has an invalid byte count")
        return {i: metres_to_mm(raw[i*size:(i+1)*size])
                for i in wanted if (i+1)*size <= len(raw)}
    import lz4.block

    with path.open("rb") as stream:
        for index in range(max(wanted) + 1):
            header = stream.read(4)
            if not header:
                break
            if len(header) != 4:
                raise ValueError("truncated depth header")
            size = int.from_bytes(header, "little")
            if index not in wanted:
                stream.seek(size, 1)
                continue
            compressed = stream.read(size)
            if len(compressed) != size:
                raise ValueError(f"truncated sensor depth frame {index}")
            try:
                buffer = lz4.block.decompress(compressed, uncompressed_size=np.prod(shape).item()*2)
                result[index] = np.frombuffer(buffer, dtype="<u2").reshape(shape)
            except (lz4.block.LZ4BlockError, ValueError):
                result[index] = metres_to_mm(zlib.decompress(compressed, wbits=-zlib.MAX_WBITS))
    return result


def choose_eval_frames(pose_ids, stride, max_frames, reference):
    """Subsample the capture while preserving all pilot view assignments."""
    known = set(pose_ids)
    if stride < 1 or max_frames < 32:
        raise ValueError("frame stride must be positive and the cap at least 32")
    pilot_train = {frame_index(name) for name in reference.get("train", ())}
    pilot_test = {frame_index(name) for name in reference.get("test", ())}
    fixed = pilot_train | pilot_test
    if pilot_train & pilot_test or fixed - known or len(fixed) > max_frames:
        raise ValueError("reference frames overlap, lack poses, or exceed the frame cap")
    candidates = [i for i in sorted(known)[::stride] if i not in fixed]
    slots = max_frames - len(fixed)
    if len(candidates) > slots:
        candidates = [candidates[i] for i in
                      np.linspace(0, len(candidates) - 1, slots, dtype=int)]
    wanted = sorted(fixed | set(candidates))
    if len(wanted) < 32:
        raise ValueError("scene needs at least 32 selected frames")
    test = pilot_test | (set(wanted[7::8]) - pilot_train)
    return wanted, test


def stage_eval(source, root, scene_id, stride, max_frames, width, reference=None):
    import cv2
    import open3d as o3d
    from lab1.downstream import _raycasting_scene

    intrinsics, poses = load_poses(source / "iphone" / "pose_intrinsic_imu.json")
    reference = reference or {}
    if reference.get("scene_id", scene_id) != scene_id:
        raise ValueError("reference evaluation split is for a different scene")
    wanted, test_ids = choose_eval_frames(poses, stride, max_frames, reference)
    # Use a shared pinhole camera derived from training views. Reproject each
    # frame onto it so per-frame ARKit calibration stays consistent with RGB-D.
    reference_K = np.median([intrinsics[i] for i in wanted if i not in test_ids], axis=0)
    depth = depth_frames(source / "iphone" / "depth.bin", set(wanted))
    if set(wanted) - depth.keys():
        raise ValueError("some aligned pose frame indices lack sensor depth")
    target = root / "eval_scene"
    for directory in ("images", "depth"):
        (target / directory).mkdir(parents=True)
    (target / "mesh.ply").symlink_to(source / "scans" / "mesh_aligned_0.05.ply")
    capture = cv2.VideoCapture(str(source / "iphone" / "rgb.mkv"))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the iPhone RGB video")
    frames = []
    try:
        for index in range(wanted[-1] + 1):
            if not capture.grab():
                raise ValueError(f"RGB video ended at frame {index}")
            if index not in depth:
                continue
            ok, rgb = capture.retrieve()
            if not ok:
                raise ValueError(f"could not decode RGB frame {index}")
            raw_height, raw_width = rgb.shape[:2]
            height = round(raw_height * width / raw_width)
            name = f"frame_{index:06d}"
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            z = cv2.resize(depth[index], (width, height), interpolation=cv2.INTER_NEAREST)
            resize_K = np.diag([width / raw_width, height / raw_height, 1])
            K = resize_K @ reference_K
            frame_K = resize_K @ intrinsics[index]
            if not np.allclose(frame_K, K):
                warp = K @ np.linalg.inv(frame_K)
                rgb = cv2.warpPerspective(rgb, warp, (width, height), flags=cv2.INTER_LINEAR)
                z = cv2.warpPerspective(z, warp, (width, height), flags=cv2.INTER_NEAREST)
            if not (cv2.imwrite(str(target / "images" / f"{name}.jpg"), rgb)
                    and cv2.imwrite(str(target / "depth" / f"{name}.png"), z)):
                raise OSError(f"could not write frame {name}")
            frames.append(dict(name=name, T_wc=poses[index].tolist()))
    finally:
        capture.release()
    train = [frame["name"] for i, frame in zip(wanted, frames) if i not in test_ids]
    test = [frame["name"] for i, frame in zip(wanted, frames) if i in test_ids]
    metadata = dict(scene_id=scene_id, width=width, height=height, K=K.tolist(),
                    depth_scale=1000, frames=frames, train=train, test=test)
    if reference.get("train"):
        pilot_train = reference["train"]
        validation = pilot_train[3::7]
        metadata["splat_validation"] = validation
        metadata["splat_initialization"] = [name for name in pilot_train if name not in validation]
    camera_file = target / "cameras.json"
    camera_file.write_text(json.dumps(metadata))
    scene = load_eval_scene(root)
    raycasting = _raycasting_scene(*scene.gt_mesh())
    sample = train[::max(1, len(train)//5)][:5]

    def alignment_error(axis_change):
        for name, frame in zip(scene.names, frames, strict=True):
            scene.T_wc[name] = np.asarray(frame["T_wc"]) @ axis_change
        xyz, _ = scene.fused_points(sample, stride=12, voxel=None)
        if len(xyz) < 100:
            raise ValueError("too few measured LiDAR points to assess alignment")
        distance = raycasting.compute_distance(o3d.core.Tensor(xyz.astype(np.float32)))
        return float(np.median(distance.numpy()))

    candidates = [alignment_error(np.eye(4)), alignment_error(GL_TO_CV)]
    print(f"RGB-D alignment median distances (as-is / axis flip): {candidates}", flush=True)
    if not np.isfinite(candidates).all() or min(candidates) > 0.15:
        raise ValueError("RGB-D alignment exceeds 15 cm; inspect the pose and intrinsics conventions")
    flip = candidates[1] < candidates[0]
    if flip:
        for frame in frames:
            frame["T_wc"] = (np.asarray(frame["T_wc"]) @ GL_TO_CV).tolist()
    metadata.update(axis_flip=bool(flip), alignment_median_m=min(candidates))
    camera_file.write_text(json.dumps(metadata, indent=2))
    return {key: metadata[key] for key in ("scene_id", "train", "test", "axis_flip",
                                          "alignment_median_m", "splat_validation",
                                          "splat_initialization") if key in metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", default="a08dda47a8")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--val-count", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--segmentation-only", action="store_true")
    parser.add_argument("--top100", action="store_true",
                        help="use the official ScanNet++ benchmark class order")
    parser.add_argument("--include-split", type=Path,
                        help="preserve the scene IDs and any evaluation view assignments")
    args = parser.parse_args()
    shared, root = args.shared.resolve(strict=True), args.out.resolve()
    root.mkdir(parents=True)
    previous = json.loads(args.include_split.read_text()) if args.include_split else {}
    scannet = shared / "scannet_plus_plus"
    top100 = scannet / "metadata" / "semantic_benchmark" / "top100.txt"
    splits = stage_segmentation(shared / "segmentation", root / "segmentation",
                                args.scene, args.seed, args.train_count, args.val_count,
                                include=previous.get("segmentation"),
                                top100=top100 if args.top100 else None)
    if args.segmentation_only:
        (root / "splits.json").write_text(json.dumps(dict(
            seed=args.seed, segmentation=splits, excluded_scene=args.scene), indent=2))
        print(f"Staged {args.train_count}/{args.val_count} segmentation scenes at {root}", flush=True)
        return
    evaluation = stage_eval(scannet / "data" / args.scene, root, args.scene, args.frame_stride,
                            args.max_frames, args.width, previous.get("evaluation"))
    (root / "splits.json").write_text(json.dumps(dict(seed=args.seed, segmentation=splits,
                                                    evaluation=evaluation), indent=2))
    print(f"Staged {args.train_count}/{args.val_count} scenes and {len(evaluation['train'])}/"
          f"{len(evaluation['test'])} train/test views at {root}", flush=True)


if __name__ == "__main__":
    main()
