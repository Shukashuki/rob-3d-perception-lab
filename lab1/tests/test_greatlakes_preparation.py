import json
from pathlib import Path

import numpy as np
import pytest

from lab1.dataset import load_class_names, load_segmentation_split
from scripts.prepare_greatlakes import choose_eval_frames, frame_index, stage_segmentation


def test_top100_preserves_class_order_and_ignores_other_labels(tmp_path):
    source = tmp_path / "course"
    class_names = ["ceiling", "wall", *[f"class {i}" for i in range(98)]]
    top100 = tmp_path / "top100.txt"
    top100.write_text("\n".join(class_names))
    for split in ("train", "val"):
        folder = source / split
        folder.mkdir(parents=True)
        np.savez(folder / f"{split}_scene.npz", coord=np.zeros((6, 3)),
                 color=np.zeros((6, 3), dtype=np.uint8),
                 segment=[0, 1, 2, -1, -100, 3])
    (source / "classes.txt").write_text("wall\nrare class\nceiling\n")
    root = tmp_path / "data"

    stage_segmentation(source, root / "segmentation", "held_out", 0, 1, 1, top100=top100)

    assert load_class_names(root) == class_names
    for split in ("train", "val"):
        scene, = load_segmentation_split(root, split)
        assert scene.segment.tolist() == [1, -100, 0, -100, -100, -100]


def test_dense_split_retains_pilot_assignments():
    config_path = Path(__file__).resolve().parents[2] / "configs" / "lab1_split.json"
    config = json.loads(config_path.read_text())
    evaluation = config["evaluation"]
    train = {frame_index(name) for name in evaluation["train"]}
    held_out = {frame_index(name) for name in evaluation["test"]}
    wanted, test = choose_eval_frames(range(10_251), 10, 200, evaluation)

    assert len(set(wanted)) == len(wanted) == 200
    assert train <= set(wanted) - test
    assert held_out <= test < set(wanted)
    assert test == held_out | (set(wanted[7::8]) - train)
    assert not set(config["segmentation"]["train"]) & set(config["segmentation"]["val"])
    assert all(evaluation["scene_id"] not in split for split in config["segmentation"].values())

    with pytest.raises(ValueError, match="lack poses"):
        choose_eval_frames(range(100), 1, 200, evaluation)
