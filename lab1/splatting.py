"""Lab 1 Part C -- Per-scene optimization (3D Gaussian Splatting).  [20 pts]

You are not asked to write a rasterizer. Use an existing 3DGS implementation and
record its version and commit -- C1's numbers are not reproducible without it.

C3 is the part that carries the lab's argument: report accuracy and completeness
against ground truth AT THE LAB'S FIXED THRESHOLD (``--recon-threshold``, the same
one D3 uses for the feed-forward reconstruction) so the numbers are comparable, then comment on the relationship between your PSNR and your
geometric accuracy. "They are not the same ordering, and the gap is the
finding."
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SplatModel:
    """A fitted 3DGS model, in the course conventions.

    Attributes:
        means: (N, 3) Gaussian centres, world frame, metres.
        scales: (N, 3) per-axis standard deviations in METRES (linear, > 0).
        rotations: (N, 4) unit quaternions ``(qx, qy, qz, qw)``, scalar LAST,
            mapping the Gaussian's local axes into the world frame.
        opacities: (N,) in [0, 1] (after the sigmoid).
        sh_coeffs: (N, K, 3) spherical-harmonic colour coefficients.

    Rasterizers store something else: gsplat and the reference 3DGS code keep
    LOG scales, LOGIT opacities, and SCALAR-FIRST ``(w, x, y, z)`` quaternions.
    Convert when you build this object -- ``exp``, ``sigmoid``, and a roll of
    the quaternion -- because every provided function, including
    :func:`filter_floaters`, reads these fields in the units above.
    :meth:`validate` catches the common slip of passing raw log-scales.
    """

    means: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacities: np.ndarray
    sh_coeffs: np.ndarray
    fit_time_s: float = float("nan")
    peak_gpu_mb: float = float("nan")
    fit_steps: int = 0
    best_step: int = 0

    @property
    def n_gaussians(self) -> int:
        return len(self.means)

    def validate(self) -> None:
        """PROVIDED. Raise if a field is not in the units documented above."""
        n = len(self.means)
        shapes = {"means": (self.means, (n, 3)), "scales": (self.scales, (n, 3)),
                  "rotations": (self.rotations, (n, 4)), "opacities": (self.opacities, (n,))}
        for name, (a, want) in shapes.items():
            if np.shape(a) != want:
                raise ValueError(f"SplatModel.{name} has shape {np.shape(a)}, expected {want}")
        if np.shape(self.sh_coeffs)[:1] != (n,) or np.ndim(self.sh_coeffs) != 3:
            raise ValueError(f"SplatModel.sh_coeffs has shape {np.shape(self.sh_coeffs)}, "
                             f"expected ({n}, K, 3)")
        if n and np.min(self.scales) <= 0:
            raise ValueError("SplatModel.scales must be linear standard deviations in metres "
                             "(> 0). Negative values mean log-scales were passed: apply exp().")
        if n and (np.min(self.opacities) < 0 or np.max(self.opacities) > 1):
            raise ValueError("SplatModel.opacities must be in [0, 1]. Values outside mean "
                             "logits were passed: apply a sigmoid.")
        if n and not np.allclose(np.linalg.norm(self.rotations, axis=1), 1.0, atol=1e-3):
            raise ValueError("SplatModel.rotations must be unit quaternions (qx, qy, qz, qw).")

    def memory_mb(self) -> float:
        """PROVIDED. Resident bytes of the fitted parameters held here.

        This counts the arrays a downstream consumer must keep -- means, scales,
        rotations, opacities, SH coefficients -- at their stored dtype, which is
        the representation's cost at query time (Part E). It deliberately
        excludes training-time state (Adam moments, gradient accumulators,
        densification counters), which can be several times larger: report that
        as ``peak_gpu_mb`` from the fit, and say which number the memory column
        of your summary table holds.
        """
        return sum(np.asarray(a).nbytes for a in
                   (self.means, self.scales, self.rotations,
                    self.opacities, self.sh_coeffs)) / 1024 ** 2

    def summary(self) -> dict[str, float]:
        return {"n_gaussians": self.n_gaussians, "memory_mb": self.memory_mb(),
                "fit_time_s": self.fit_time_s, "peak_gpu_mb": self.peak_gpu_mb}


def psnr(pred: np.ndarray, gt: np.ndarray, max_val: float = 1.0) -> float:
    """PROVIDED. PSNR in dB between two images in [0, max_val]."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    mse = float(np.mean((pred - gt) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(max_val ** 2 / mse))


def filter_floaters(
    model: SplatModel, opacity_threshold: float = 0.1,
    max_scale_m: float = 0.5, k_neighbors: int = 8, max_neighbor_dist_m: float = 0.3
) -> np.ndarray:
    """PROVIDED. A defensible floater filter, returning a keep mask.

    Removes Gaussians that are (a) nearly transparent, (b) implausibly large, or
    (c) isolated from any neighbour. Provided so that everyone starts from the
    same baseline -- but C2 requires you to DOCUMENT THE PROCEDURE PRECISELY, so
    if you tune these thresholds, report the values you used and what changed.

    A splat fit always produces floaters. They barely affect PSNR, because they
    are nearly invisible from the training views, and they wreck geometric
    accuracy and collision checking. That asymmetry is the mechanism behind the
    ranking flip Part E3 asks you to find -- so do not silently tune them away
    and then report that no flip exists.
    """
    from scipy.spatial import cKDTree

    model.validate()          # linear scales and [0, 1] opacities, or this is meaningless
    keep = model.opacities > opacity_threshold
    keep &= np.max(model.scales, axis=1) < max_scale_m
    if keep.sum() > k_neighbors:
        pts = model.means[keep]
        d, _ = cKDTree(pts).query(pts, k=min(k_neighbors + 1, len(pts)))
        isolated = d[:, 1:].mean(axis=1) > max_neighbor_dist_m
        idx = np.where(keep)[0]
        keep[idx[isolated]] = False
    return keep


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
def fit_splats(images, poses, intrinsics, n_iterations: int = 30_000, **kwargs) -> SplatModel:
    """Fit 3DGS to the evaluation scene.  [C1, 8 pts]

    `images` (V, H, W, 3) in [0, 1], `poses` (V, 4, 4) camera-to-world with
    OpenCV axes (``dataset.EvalScene`` provides both), `intrinsics` (3, 3). Pass the
    TRAINING views only. gsplat's ``rasterization`` wants world-to-camera
    ``viewmats``: invert the poses with ``rob498.se3.inverse``.

    C1 wants PSNR, SSIM, and LPIPS on the HELD-OUT views, the final Gaussian
    count, wall-clock fit time, and peak GPU memory. Held-out means held out --
    if the fit ever saw those views, every number in your report is optimistic
    and the comparison against the other two representations is void.
    """
    import time

    import torch
    from gsplat import rasterization
    from scipy.spatial import cKDTree

    device = torch.device(kwargs.pop("device", "cuda"))
    initial_points = np.asarray(kwargs.pop("initial_points", None))
    initial_colors = kwargs.pop("initial_colors", None)
    max_gaussians = kwargs.pop("max_gaussians", 50_000)
    rng = np.random.default_rng(kwargs.pop("seed", 0))
    validation = kwargs.pop("validation", None)
    check_every = kwargs.pop("check_every", 500)
    patience = kwargs.pop("patience", 5)
    min_delta_db = kwargs.pop("min_delta_db", 0.02)
    on_validation = kwargs.pop("on_validation", None)
    if kwargs or n_iterations < 1 or max_gaussians < 1:
        raise ValueError(f"invalid fit options: {sorted(kwargs)}")
    if initial_points.ndim != 2 or initial_points.shape[1] != 3 or not len(initial_points):
        raise ValueError("initial_points must be a nonempty (N, 3) training-view cloud")
    indices = rng.choice(len(initial_points), min(len(initial_points), max_gaussians),
                         replace=False)
    xyz = initial_points[indices]
    if len(xyz) > 1:
        scale = cKDTree(xyz).query(xyz, k=2)[0][:, 1].clip(0.003, 0.10)
    else:
        scale = np.full(1, 0.01)
    rgb = np.full_like(xyz, 0.5, dtype=float)
    if initial_colors is not None:
        colors = np.asarray(initial_colors)
        rgb = colors[indices].astype(float) / (255 if colors.dtype == np.uint8 else 1)
    if device.type != "cuda":
        raise ValueError("gsplat fitting requires CUDA")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    target = np.asarray(images, dtype=np.float32)
    views, height, width, _ = target.shape
    K = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)[None]
    matrices = torch.as_tensor(np.linalg.inv(poses), device=device, dtype=torch.float32)
    if validation is not None:
        val_images, val_poses = validation
        val_images = torch.as_tensor(val_images, device=device, dtype=torch.float32)
        val_matrices = torch.as_tensor(np.linalg.inv(val_poses), device=device, dtype=torch.float32)
        if not len(val_images) or len(val_images) != len(val_matrices):
            raise ValueError("validation needs matching images and poses")
        if check_every < 1 or patience < 1 or min_delta_db < 0:
            raise ValueError("invalid splat early stopping settings")

    def parameter(value):
        return torch.nn.Parameter(torch.tensor(value, device=device, dtype=torch.float32))

    means = parameter(xyz)
    scales = parameter(np.log(np.repeat(scale[:, None], 3, axis=1)))
    rotations = parameter(np.tile([1, 0, 0, 0], (len(xyz), 1)))
    opacity = parameter(np.full(len(xyz), -1.4))
    colors = parameter(np.log(rgb.clip(0.01, 0.99) / (1 - rgb.clip(0.01, 0.99))))
    optimizer = torch.optim.Adam([
        {"params": [means], "lr": 0.00016},
        {"params": [scales, rotations], "lr": 0.005},
        {"params": [opacity, colors], "lr": 0.01},
    ])
    parameters = (means, scales, rotations, opacity, colors)
    best_state, best_score, reference = None, -float("inf"), -float("inf")
    best_step, stale = 0, 0
    for step in range(1, n_iterations + 1):
        view = int(rng.integers(views))
        pred, _, _ = rasterization(means, torch.nn.functional.normalize(rotations, dim=1),
                                    scales.exp(), opacity.sigmoid(), colors.sigmoid(),
                                    matrices[view:view+1], K, width, height, packed=True)
        truth = torch.as_tensor(target[view], device=device)
        optimizer.zero_grad(set_to_none=True)
        (pred[0] - truth).abs().mean().backward()
        optimizer.step()
        with torch.no_grad():
            scales.clamp_(min=np.log(0.001), max=np.log(0.5))
        if validation is not None and (step % check_every == 0 or step == n_iterations):
            with torch.no_grad():
                scores = []
                quats = torch.nn.functional.normalize(rotations, dim=1)
                for matrix, image in zip(val_matrices, val_images, strict=True):
                    rendered, _, _ = rasterization(means, quats, scales.exp(), opacity.sigmoid(),
                                                    colors.sigmoid(), matrix[None], K, width, height,
                                                    packed=True)
                    mse = (rendered[0].clamp(0, 1) - image).square().mean()
                    scores.append(-10 * mse.clamp_min(1e-12).log10())
                score = torch.stack(scores).mean().item()
                if not np.isfinite(score):
                    raise ValueError(f"non-finite validation PSNR at step {step}")
                if score > best_score:
                    best_score, best_step = score, step
                    best_state = [p.detach().clone() for p in parameters]
            if score > reference + min_delta_db:
                reference, stale = score, 0
            else:
                stale += 1
            if on_validation is not None:
                on_validation(dict(step=step, psnr_db=score, checks_without_improvement=stale))
            if stale >= patience:
                break
    if best_state is not None:
        with torch.no_grad():
            for param, state in zip(parameters, best_state, strict=True):
                param.copy_(state)
    else:
        best_step = step
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    with torch.no_grad():
        sh0 = (colors.sigmoid() - 0.5) / 0.28209479177387814
        return SplatModel(means.cpu().numpy(), scales.exp().cpu().numpy(),
                          torch.nn.functional.normalize(rotations, dim=1).roll(-1, 1).cpu().numpy(),
                          opacity.sigmoid().cpu().numpy(), sh0[:, None].cpu().numpy(),
                          elapsed, peak, step, best_step)


def score_held_out(model, scene, device="cuda"):
    """Render test views and aggregate PSNR, SSIM and LPIPS per image."""
    import lpips
    import torch
    from gsplat import rasterization
    from skimage.metrics import structural_similarity

    if not scene.test:
        raise ValueError("evaluation scene has no held-out views")
    model.validate()
    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    means, rotations, scales, opacity, sh = map(
        tensor, (model.means, model.rotations, model.scales, model.opacities, model.sh_coeffs))
    colors = (0.5 + 0.28209479177387814 * sh[:, 0]).clamp(0, 1)
    metric = lpips.LPIPS(net="alex").eval().to(device)
    rows = []
    with torch.inference_mode():
        for view in scene.test:
            truth = scene.image(view)
            pred, _, _ = rasterization(means, rotations.roll(1, 1), scales, opacity, colors,
                                        tensor(np.linalg.inv(scene.pose(view)))[None],
                                        tensor(scene.K)[None], scene.width, scene.height)
            image = pred[0].clamp(0, 1)
            rgb = image.cpu().numpy()
            perceptual = metric(image.permute(2, 0, 1)[None],
                                tensor(truth).permute(2, 0, 1)[None], normalize=True)
            rows.append((psnr(rgb, truth), structural_similarity(
                rgb, truth, channel_axis=2, data_range=1), perceptual.item()))
    return dict(zip(("psnr_db", "ssim", "lpips"), np.mean(rows, axis=0), strict=True))


def extract_surface(model: SplatModel, method: str = "opacity_threshold", **kwargs):
    """Extract a surface or occupancy estimate from the splats.  [C2, 6 pts]

    Returns (vertices, faces) or a point set -- state which and why.

    C2 requires the procedure documented precisely: the opacity threshold, how
    you treat ANISOTROPIC Gaussians, and how you handle floaters. The
    anisotropic question is the substantive one: a Gaussian that is long and
    thin is a legitimate surface element viewed edge-on, or an artefact
    stretched along a viewing ray, and distinguishing them is the whole problem.
    Whatever rule you adopt, state it as a predicate on the scales and show what
    it removes.
    """
    from scipy.spatial.transform import Rotation

    if method != "opacity_threshold":
        raise ValueError(f"unknown surface extraction method: {method}")
    max_elongation = kwargs.pop("max_elongation", 12.0)
    keep = filter_floaters(model, **kwargs)
    axes = np.argsort(model.scales, axis=1)
    ordered = np.take_along_axis(model.scales, axes, axis=1)
    # Reject needle-like splats. Keep flat discs and sample their tangent plane.
    keep &= ordered[:, 2] <= max_elongation * ordered[:, 1]
    if not keep.any():
        return np.empty((0, 3))
    rotations = Rotation.from_quat(model.rotations[keep]).as_matrix()
    tangent_axes = np.take_along_axis(rotations, axes[keep, None, 1:], axis=2)
    angles = np.arange(8) * np.pi / 4
    unit_circle = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    offsets = ordered[keep, None, 1:] * unit_circle
    ring = model.means[keep, None, :] + offsets @ tangent_axes.transpose(0, 2, 1)
    return np.concatenate([model.means[keep], ring.reshape(-1, 3)])


def evaluate_geometry(surface_points: np.ndarray, gt_mesh_points: np.ndarray,
                      threshold: float = 0.05):
    """Accuracy and completeness against ground truth.  [C3, 6 pts]

    Call ``rob498.metrics.accuracy_completeness`` with the lab's fixed threshold
    (``--recon-threshold``), the same one D3 uses -- the point of holding it
    fixed is that the splat and feed-forward numbers become comparable -- and
    return its ``ReconResult``.

    Then answer the actual question: how does your PSNR ordering relate to your
    geometric accuracy ordering? If the model with the best PSNR does not have
    the best accuracy, say why. The mechanism is usually that view synthesis is
    rewarded for reproducing appearance from the training viewpoints and is
    indifferent to where the geometry actually sits along the ray.
    """
    from rob498.metrics import accuracy_completeness

    return accuracy_completeness(surface_points, gt_mesh_points, threshold)
