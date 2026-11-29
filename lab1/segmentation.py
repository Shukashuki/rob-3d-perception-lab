"""Lab 1 Part B -- Learned segmentation.  [25 pts]

B1 permits starting from released weights, and says: if you do, SAY SO and
report both fine-tuned and zero-shot numbers. Do that. A fine-tuned number
presented as if trained from scratch is the kind of thing that unravels in
office hours.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentationResult:
    """Predictions plus everything the summary table needs."""

    pred_labels: np.ndarray            # (N,) per-point predicted class
    gt_labels: np.ndarray              # (N,) per-point ground truth, -1 = ignore
    inference_latency_ms: float
    peak_memory_mb: float
    voxel_size_m: float
    from_pretrained: bool = False      # B1: you must report this

    def metrics(self, num_classes: int) -> dict:
        """PROVIDED. mIoU and per-class IoU via the shared metrics module."""
        from rob498.metrics import confusion_matrix, iou_from_confusion

        cm = confusion_matrix(self.pred_labels, self.gt_labels, num_classes)
        return iou_from_confusion(cm)

    def subset_miou(self, class_ids: list[int], num_classes: int) -> float:
        """PROVIDED. mIoU restricted to the classes your Part E task needs. [B3]

        B3 asks whether mIoU was a good proxy for what you actually needed. Run
        this with your task's classes and compare against the full mIoU. If they
        diverge -- and they usually do, because mIoU is dominated by large easy
        classes like floor and wall -- that divergence IS the answer to B3.
        """
        iou = self.metrics(num_classes)["per_class_iou"]
        sel = iou[class_ids]
        return float(np.nanmean(sel))


def voxelize(points: np.ndarray, voxel_size: float):
    """PROVIDED. Quantize points to a voxel grid.

    Returns (coords (M, 3) int32, inverse (N,) int) where `inverse` maps each
    original point to its voxel, so you can push per-voxel predictions back to
    per-point labels for evaluation.

    Evaluate at POINT level, not voxel level. Voxel-level mIoU at 10 cm looks
    much better than it is, and B2's whole finding -- which classes degrade
    fastest as resolution coarsens -- disappears if you evaluate in the same
    coarsened space you predicted in.
    """
    pts = np.asarray(points, dtype=float)
    coords = np.floor(pts / voxel_size).astype(np.int32)
    uniq, inverse = np.unique(coords, axis=0, return_inverse=True)
    # numpy 2.0.0 returned `inverse` as (N, 1) when `axis` is given; flatten so
    # the documented (N,) shape holds on every numpy version.
    return uniq, inverse.reshape(-1)


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
def build_model(architecture: str = "minkowski", num_classes: int = 20, **kwargs):
    """Build a sparse-conv net (MinkowskiNet) or point transformer (PTv3). [B1]"""
    import spconv.pytorch as spconv
    import torch
    from torch import nn

    if architecture != "minkowski":
        raise ValueError("supported architecture: minkowski (sparse U-Net)")
    channels = kwargs.pop("channels", 32)
    if kwargs:
        raise TypeError(f"unexpected model options: {sorted(kwargs)}")

    class SparseUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = num_classes
            self.encoder = spconv.SubMConv3d(3, channels, 3, padding=1, indice_key="fine")
            self.down = spconv.SparseConv3d(channels, 2 * channels, 2, stride=2, indice_key="down")
            self.low = spconv.SubMConv3d(2 * channels, 2 * channels, 3, padding=1)
            self.up = spconv.SparseInverseConv3d(2 * channels, channels, 2, indice_key="down")
            self.fuse = spconv.SubMConv3d(2 * channels, channels, 3, padding=1, indice_key="fine")
            self.head = nn.Linear(channels, num_classes)

        def encode(self, features, indices, shape):
            x = spconv.SparseConvTensor(features, indices, shape, 1)
            skip = self.encoder(x)
            skip = skip.replace_feature(skip.features.relu())
            x = self.down(skip)
            x = self.low(x.replace_feature(x.features.relu()))
            x = self.up(x.replace_feature(x.features.relu()))
            x = self.fuse(x.replace_feature(torch.cat([x.features, skip.features], dim=1)))
            return x.features.relu()

        def forward(self, features, indices, shape):
            return self.head(self.encode(features, indices, shape))

    return SparseUNet()


def _sparse_inputs(model, points, voxel_size):
    import torch

    points = np.asarray(points)
    if not len(points) or voxel_size <= 0:
        raise ValueError("need nonempty points and positive voxel size")
    device = next(model.parameters()).device
    coords, inverse = voxelize(points - points.min(axis=0), voxel_size)
    features = np.zeros((len(coords), 3), dtype=np.float32)
    centred = points - points.mean(axis=0)
    np.add.at(features, inverse, centred)
    features /= np.bincount(inverse)[:, None]
    indices = np.pad(coords, ((0, 0), (1, 0)))
    shape = ((coords.max(axis=0) // 2 + 1) * 2).tolist()
    return (torch.as_tensor(features, device=device),
            torch.as_tensor(indices, dtype=torch.int32, device=device), shape,
            torch.as_tensor(inverse, device=device))


def predict_logits(model, points, voxel_size):
    """Return per-point logits for a bounded training sample."""
    features, indices, shape, inverse = _sparse_inputs(model, points, voxel_size)
    return model(features, indices, shape)[inverse]


def predict_labels(model, points, voxel_size):
    """Compute class argmax in voxel chunks before mapping labels back to points."""
    import torch

    features, indices, shape, inverse = _sparse_inputs(model, points, voxel_size)
    encoded = model.encode(features, indices, shape)
    labels = torch.cat([model.head(chunk).argmax(dim=1) for chunk in encoded.split(4096)])
    return labels[inverse]


def train(model, train_loader, val_loader, epochs: int = 50, **kwargs):
    """Train and return the fitted model plus a training log.  [B1, 12 pts]

    Log per-epoch train and val mIoU and keep the curve for your report. If val
    mIoU peaks at epoch 12 and decays after, report the peak and say you
    early-stopped -- do not quietly report the last epoch.
    """
    import copy
    from collections.abc import Sequence
    import torch
    from rob498.metrics import iou_from_confusion

    voxel_size = kwargs.pop("voxel_size", 0.05)
    lr = kwargs.pop("lr", 1e-3)
    rng = np.random.default_rng(kwargs.pop("seed", 0))
    max_train_points = kwargs.pop("max_train_points", 32768)
    patience = kwargs.pop("patience", None)
    min_delta = kwargs.pop("min_delta", 0.0)
    min_epochs = kwargs.pop("min_epochs", 0)
    on_epoch = kwargs.pop("on_epoch", None)
    if max_train_points < 1:
        raise ValueError("max_train_points must be positive")
    if (patience is not None and patience < 1) or min_delta < 0 or min_epochs < 0:
        raise ValueError("invalid early stopping settings")
    if kwargs or epochs < 1:
        raise ValueError(f"invalid training options: {sorted(kwargs)}")
    train_scenes = train_loader if isinstance(train_loader, Sequence) else list(train_loader)
    val_scenes = val_loader if isinstance(val_loader, Sequence) else list(val_loader)
    if not train_scenes or not val_scenes:
        raise ValueError("train and validation loaders must contain scenes")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best_score, best_state = -np.inf, None
    if patience is not None:
        best_score = evaluate(model, val_scenes, voxel_size).metrics(model.num_classes)["miou"]
        best_state = copy.deepcopy(model.state_dict())
    improvement_reference = best_score
    stale_epochs = 0
    log = []
    for epoch in range(epochs):
        model.train()
        confusion = np.zeros((model.num_classes, model.num_classes), dtype=np.int64)
        losses = []
        for index in rng.permutation(len(train_scenes)):
            scene = train_scenes[index]
            points, labels = scene.coord, scene.segment
            if len(points) > max_train_points:
                selected = rng.choice(len(points), max_train_points, replace=False)
                points, labels = points[selected], labels[selected]
            valid = (labels >= 0) & (labels < model.num_classes)
            if not valid.any():
                continue
            logits = predict_logits(model, points, voxel_size)
            y = torch.as_tensor(labels[valid], dtype=torch.long, device=device)
            loss = torch.nn.functional.cross_entropy(logits[valid], y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            predictions = logits.detach().argmax(dim=1).cpu().numpy()
            np.add.at(confusion, (labels[valid], predictions[valid]), 1)
        if not losses:
            raise ValueError("no supervised points in training split")
        score = evaluate(model, val_scenes, voxel_size).metrics(model.num_classes)["miou"]
        record = dict(epoch=epoch + 1, loss=float(np.mean(losses)),
                      train_miou=float(iou_from_confusion(confusion)["miou"]),
                      val_miou=float(score))
        if best_state is None or score > best_score:
            best_score, best_state = score, copy.deepcopy(model.state_dict())
        if patience is not None:
            if score > improvement_reference + min_delta:
                improvement_reference = score
                stale_epochs = 0
            else:
                stale_epochs += 1
            record["epochs_without_improvement"] = stale_epochs
        log.append(record)
        if on_epoch is not None:
            on_epoch(record)
        if patience is not None and epoch + 1 >= min_epochs and stale_epochs >= patience:
            break
    model.load_state_dict(best_state)
    return model, log


def evaluate(model, loader, voxel_size: float) -> SegmentationResult:
    """Run inference and package a SegmentationResult.  [B1]

    Measure latency and peak GPU memory here rather than estimating them later:
    ``torch.cuda.max_memory_allocated`` after ``reset_peak_memory_stats``, and
    ``torch.cuda.synchronize()`` before you stop the clock. Without the
    synchronize you are timing kernel launches, not kernels, and the number will
    be absurdly good.
    """
    import time
    import torch

    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    model.eval()
    preds, targets, times = [], [], []
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for scene in loader:
            start = time.perf_counter()
            pred = predict_labels(model, scene.coord, voxel_size)
            if cuda:
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - start)
            preds.append(pred.cpu().numpy())
            targets.append(scene.segment)
    if not preds:
        raise ValueError("evaluation loader is empty")
    peak = torch.cuda.max_memory_allocated(device) / 1024 ** 2 if cuda else float("nan")
    return SegmentationResult(np.concatenate(preds), np.concatenate(targets),
                              1000 * float(np.mean(times)), peak, voxel_size)


def voxel_size_ablation(models, loader, voxel_sizes=(0.02, 0.05, 0.10)) -> list:
    """Ablate voxel size; plot mIoU and latency against it.  [B2, 7 pts]

    `models` maps each voxel size to a model TRAINED at that voxel size. Running
    one model at voxel sizes it was not trained at measures train/test mismatch
    -- its kernels' receptive field in metres changes with the voxel -- rather
    than what the resolution costs, so train once per size. Returns one record
    per voxel size: mIoU, per-class IoU, and latency.

    B2 asks which classes degrade fastest as resolution coarsens and what they
    have in common. Sort per-class IoU by the drop from 2 cm to 10 cm and look
    at the top of that list before you write the explanation -- the answer is a
    property of the objects, and it will be obvious once you see them together.
    """
    from collections.abc import Sequence

    scenes = loader if isinstance(loader, Sequence) else list(loader)
    rows = []
    for voxel_size in voxel_sizes:
        model = models[voxel_size]
        result = evaluate(model, scenes, voxel_size)
        rows.append(dict(voxel_size_m=voxel_size, latency_ms=result.inference_latency_ms,
                         peak_memory_mb=result.peak_memory_mb,
                         **result.metrics(model.num_classes)))
    return rows
