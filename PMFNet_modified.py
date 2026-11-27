import os
import json
import time
import csv
import copy
import random
import warnings
import argparse
from functools import partial
from itertools import product, combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ConvertToMultiChannelBasedOnBratsClassesd,
    Spacingd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandAdjustContrastd,
    NormalizeIntensityd,
    EnsureTyped,
)
from monai.utils.enums import MetricReduction

warnings.filterwarnings("ignore")


# =========================================================
# Tuned defaults
# =========================================================
DEFAULT_DATA_DIR = r"/mnt/proj/BraTS2021_Training_Data/BraTS2021_Training_Data"
DEFAULT_JSON_LIST = r"/mnt/proj/brats21_folds.json"
DEFAULT_OUTPUT_DIR =  r"/mnt/proj/new_pmf"

seed = 42
fold = 1

batch_size = 1
sw_batch_size = 1
# --- Speed knobs below: none of these change what is computed, only how ---
# --- fast the data pipeline / optimizer runs. Defaults kept conservative ---
# --- because this env previously hit shared-memory errors with          ---
# --- num_workers > 0 on AutoDL. If your current container has enough    ---
# --- /dev/shm (or was started with --ipc=host / --shm-size), raising     ---
# --- these is the single biggest speedup available and is numerically   ---
# --- safe (it only changes how the SAME transforms are computed/cached,---
# --- not the transforms or the random augmentation logic themselves):   ---
#   --num_workers 8 --persistent_workers --prefetch_factor 4
# cache_rate caches everything before the random-crop/augmentation step
# (Load/Orientation/Spacing/Normalize), so every epoch after the first
# skips re-decoding the NIfTI volumes. This is pure caching, not a change
# to the transforms, so results are unaffected; RAM use scales with
# cache_rate * dataset size, so lower it if you hit OOM on host RAM.
#   --cache_rate 1.0
num_workers = 0
cache_rate = 0
prefetch_factor = 2
persistent_workers = False

# Default 3D input patch for training and sliding-window inference.
roi_size = (128, 128, 128)

max_epochs = 100
val_every = 5

lr = 1.5e-4
weight_decay = 1e-5
infer_overlap = 0.625

use_amp = True
use_tta = True
tta_flips = 4  # 4 = identity/x/y/z, 8 = all flip combinations
use_post_process = True

crop_num_samples = 2
base_ch = 32
fusion_type = "efficient"
use_bcam_guidance = True   # BCAM -> CSRR cross-stage guidance (set False for fixed-fusion ablation)
routing_mode = "full"      # full / global / spatial / local / fixed
shuffle_guidance = False   # ablation: destroy bottleneck-to-decoder guidance correspondence
route_cooperation = True   # pass decoder-stage route state from coarse to fine
lightweight_refinement = True  # use a depthwise-separable residual block at decoder stage 1
use_tf32 = False
use_channels_last = False  # memory-format speedup on Ampere/Ada GPUs (e.g. 4090); numerically equivalent
save_every = 5
hd95_every = 5
hd95_chunk_size = 2048

# TC / WT / ET. ET is intentionally lower because your run showed ET recall is the bottleneck.
pred_thresholds = (0.50, 0.45, 0.40)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data_dir = DEFAULT_DATA_DIR
json_list = DEFAULT_JSON_LIST
output_dir = DEFAULT_OUTPUT_DIR


# =========================================================
# Utilities
# =========================================================
def set_seed(seed_: int = 42) -> None:
    random.seed(seed_)
    np.random.seed(seed_)
    torch.manual_seed(seed_)
    torch.cuda.manual_seed_all(seed_)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def patch_torch_dynamo_import_issue() -> None:
    """
    Some environments have mismatched torch._dynamo files. In those cases,
    torch optimizer wrappers may import torch._dynamo and fail before training
    starts. Unwrapping those wrappers keeps eager-mode optimizer behavior and
    avoids the broken import.
    """
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    try:
        import torch.optim.optimizer as optim_optimizer

        def unwrap(fn):
            return getattr(fn, "__wrapped__", None) or fn

        optim_optimizer.Optimizer.add_param_group = unwrap(optim_optimizer.Optimizer.add_param_group)
        optim_optimizer.Optimizer.zero_grad = unwrap(optim_optimizer.Optimizer.zero_grad)

        def safe_step(raw_step):
            if getattr(raw_step, "_pmf_no_grad_step", False):
                return raw_step

            def wrapped_step(self, *args, **kwargs):
                with torch.no_grad():
                    return raw_step(self, *args, **kwargs)

            wrapped_step.__name__ = getattr(raw_step, "__name__", "step")
            wrapped_step.__doc__ = getattr(raw_step, "__doc__", None)
            wrapped_step.__wrapped__ = raw_step
            wrapped_step._pmf_no_grad_step = True
            return wrapped_step

        for optimizer_cls in (torch.optim.AdamW, torch.optim.Adam):
            optimizer_cls.step = safe_step(unwrap(optimizer_cls.step))
    except Exception:
        pass


def configure_torch_runtime() -> None:
    patch_torch_dynamo_import_issue()

    if device.type != "cuda":
        return

    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    torch.backends.cudnn.allow_tf32 = use_tf32
    if use_tf32:
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def init_file(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8"):
        pass


def log_print(msg: str, log_file: str | None = None) -> None:
    print(msg)
    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = None
        self.count = None
        self.avg = None

    def update(self, val, n=1):
        val = np.asarray(val, dtype=np.float64)
        n = np.asarray(n, dtype=np.float64)

        if self.sum is None:
            self.sum = val * n
            self.count = n
        else:
            self.sum += val * n
            self.count += n

        self.avg = np.divide(
            self.sum,
            np.maximum(self.count, 1e-8),
            out=np.zeros_like(self.sum, dtype=np.float64),
            where=self.count > 0,
        )


class DiceCounter:
    """Fast Dice counter for threshold search, matching ignore-empty behavior."""

    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.sum = np.zeros(self.num_classes, dtype=np.float64)
        self.count = np.zeros(self.num_classes, dtype=np.float64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor):
        preds = preds.detach().float()
        target = target.detach().float()

        dims = tuple(range(2, preds.ndim))
        intersection = (preds * target).sum(dim=dims)
        pred_sum = preds.sum(dim=dims)
        target_sum = target.sum(dim=dims)
        valid = target_sum > 0

        dice = (2.0 * intersection) / torch.clamp(pred_sum + target_sum, min=1e-8)
        dice = torch.where(valid, dice, torch.zeros_like(dice))

        self.sum += (dice * valid.float()).sum(dim=0).cpu().numpy()
        self.count += valid.float().sum(dim=0).cpu().numpy()

    def values(self):
        return np.divide(
            self.sum,
            np.maximum(self.count, 1e-8),
            out=np.zeros_like(self.sum, dtype=np.float64),
            where=self.count > 0,
        )

    def mean(self):
        return float(np.mean(self.values()))


class PRCounter:
    """Micro-average Precision / Recall for TC / WT / ET."""

    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.tp = np.zeros(self.num_classes, dtype=np.float64)
        self.fp = np.zeros(self.num_classes, dtype=np.float64)
        self.fn = np.zeros(self.num_classes, dtype=np.float64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor):
        preds = preds.detach().float()
        target = target.detach().float()

        dims = tuple(range(2, preds.ndim))
        tp = (preds * target).sum(dim=dims).sum(dim=0)
        fp = (preds * (1.0 - target)).sum(dim=dims).sum(dim=0)
        fn = ((1.0 - preds) * target).sum(dim=dims).sum(dim=0)

        self.tp += tp.cpu().numpy()
        self.fp += fp.cpu().numpy()
        self.fn += fn.cpu().numpy()

    def precision(self):
        denom = self.tp + self.fp
        return np.divide(
            self.tp,
            denom,
            out=np.zeros_like(self.tp, dtype=np.float64),
            where=denom > 0,
        )

    def recall(self):
        denom = self.tp + self.fn
        return np.divide(
            self.tp,
            denom,
            out=np.zeros_like(self.tp, dtype=np.float64),
            where=denom > 0,
        )


def metric_triplet(values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        arr = np.pad(arr, (0, 3 - arr.size), mode="constant", constant_values=0.0)
    return float(arr[0]), float(arr[1]), float(arr[2])


def thresholds_tensor(thresholds, ref_tensor):
    return torch.tensor(thresholds, device=ref_tensor.device, dtype=ref_tensor.dtype).view(1, 3, 1, 1, 1)


def save_metrics_csv(csv_path, epoch, train_loss, metrics, thresholds=None):
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0

    d = metric_triplet(metrics["dice"])
    h = metric_triplet(metrics["hd95"])
    p = metric_triplet(metrics["precision"])
    r = metric_triplet(metrics["recall"])
    thresholds = thresholds or pred_thresholds

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "threshold_tc": thresholds[0],
        "threshold_wt": thresholds[1],
        "threshold_et": thresholds[2],
        "dice_tc": d[0],
        "dice_wt": d[1],
        "dice_et": d[2],
        "hd95_tc": h[0],
        "hd95_wt": h[1],
        "hd95_et": h[2],
        "precision_tc": p[0],
        "precision_wt": p[1],
        "precision_et": p[2],
        "recall_tc": r[0],
        "recall_wt": r[1],
        "recall_et": r[2],
        "mean_dice": metrics["mean_dice"],
        "mean_hd95": metrics["mean_hd95"],
        "mean_precision": metrics["mean_precision"],
        "mean_recall": metrics["mean_recall"],
    }

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def resolve_case_path(path: str, basedir: str) -> str:
    path = os.path.normpath(path)
    if os.path.exists(path):
        return path

    candidates = []
    training_prefix = os.path.normpath(os.path.join(basedir, "TrainingData"))
    if path.startswith(training_prefix + os.sep):
        candidates.append(os.path.join(basedir, path[len(training_prefix) + 1 :]))

    for candidate in candidates:
        candidate = os.path.normpath(candidate)
        if os.path.exists(candidate):
            return candidate

    return os.path.normpath(candidates[0]) if candidates else path


def join_case_path(basedir: str, value: str) -> str:
    path = value if os.path.isabs(value) else os.path.join(basedir, value)
    return resolve_case_path(path, basedir)


def datafold_read(datalist: str, basedir: str, fold_id: int = 0, key: str = "training"):
    with open(datalist, "r", encoding="utf-8") as f:
        json_data = json.load(f)[key]

    for d in json_data:
        for k in d:
            if isinstance(d[k], list):
                d[k] = [join_case_path(basedir, iv) for iv in d[k]]
            elif isinstance(d[k], str):
                d[k] = join_case_path(basedir, d[k]) if len(d[k]) > 0 else d[k]

    tr, val = [], []
    for d in json_data:
        if "fold" in d and d["fold"] == fold_id:
            val.append(d)
        else:
            tr.append(d)

    return tr, val


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_dice, filename):
    save_path = os.path.join(output_dir, filename)
    torch.save(
        {
            "epoch": epoch,
            "best_dice": float(best_dice),
            "roi_size": roi_size,
            "base_ch": base_ch,
            "fusion_type": fusion_type,
            "route_cooperation": model.route_cooperation,
            "lightweight_refinement": model.lightweight_refinement,
            "thresholds": pred_thresholds,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        },
        save_path,
    )
    print(f"Saving checkpoint: {save_path}")


def load_model_checkpoint(model, ckpt_path, strict=True):
    checkpoint = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
        ckpt_epoch = int(checkpoint.get("epoch", 0))
        best_dice = float(checkpoint.get("best_dice", 0.0))
    else:
        model.load_state_dict(checkpoint, strict=strict)
        ckpt_epoch = 0
        best_dice = 0.0
    return checkpoint, ckpt_epoch, best_dice


# =========================================================
# BCRF-Net modules
# =========================================================
class ConvNormAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = ConvNormAct(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
        )

        if in_ch != out_ch or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
        else:
            self.downsample = nn.Identity()

        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        identity = self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        out = self.act(out)
        return out


class LightweightResidualBlock3D(nn.Module):
    """Depthwise-separable residual refinement for a same-width 3D feature."""

    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv3d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.norm1 = nn.InstanceNorm3d(channels, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(channels, affine=True)

    def forward(self, x):
        residual = self.depthwise(x)
        residual = self.act(self.norm1(residual))
        residual = self.norm2(self.pointwise(residual))
        return self.act(x + residual)


class PyramidContextModule(nn.Module):
    """
    Bottleneck Context Aggregation Module (BCAM).

    Two additions relative to the original fixed-concat version:
    1. Spatial gating: instead of concatenating the local + multi-scale
       pooling branches with fixed, uniform weight, a 1x1x1 conv predicts
       one weight map per branch from the concatenated features, and a
       softmax over branches (per voxel) re-weights each branch before
       fusion. This lets the network decide, at every spatial location,
       how much local / regional / global context to use.
    2. A pooled global context vector is exposed so that downstream CSRR
       blocks can be guided by what BCAM learned at the bottleneck
       (bottleneck-guided receptive-field modulation).
    """

    def __init__(self, in_ch, out_ch, pool_scales=(1, 2, 4)):
        super().__init__()
        inter_ch = max(in_ch // 4, 32)
        self.pool_scales = pool_scales
        self.branches = nn.ModuleList()
        gn_groups = 8 if inter_ch % 8 == 0 else 1

        for s in pool_scales:
            self.branches.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool3d((s, s, s)),
                    nn.Conv3d(in_ch, inter_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(gn_groups, inter_ch),
                    nn.LeakyReLU(0.01, inplace=True),
                )
            )

        self.local = ConvNormAct(in_ch, inter_ch, kernel_size=3, padding=1)

        num_branches = len(pool_scales) + 1
        # Predicts one gate logit per branch at every voxel; softmax over
        # branches keeps the fused feature on the same scale as the
        # original equal-weight concatenation.
        self.gate = nn.Conv3d(inter_ch * num_branches, num_branches, kernel_size=1)

        self.fuse = nn.Sequential(
            nn.Conv3d(inter_ch * num_branches, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

        self.context_pool = nn.AdaptiveAvgPool3d(1)
        self.context_proj = nn.Linear(out_ch, out_ch)

    def forward(self, x):
        size = x.shape[2:]
        feats = [self.local(x)]

        for branch in self.branches:
            b = branch(x)
            b = F.interpolate(b, size=size, mode="trilinear", align_corners=False)
            feats.append(b)

        cat_feats = torch.cat(feats, dim=1)

        gate_logits = self.gate(cat_feats)                # [B, num_branches, D, H, W]
        gate_weights = torch.softmax(gate_logits, dim=1)   # per-voxel branch weights
        num_branches = len(feats)

        gated = [feats[i] * gate_weights[:, i : i + 1] for i in range(num_branches)]
        gated_cat = torch.cat(gated, dim=1)

        out = self.fuse(gated_cat)

        context_vec = self.context_pool(out).flatten(1)   # [B, out_ch]
        context_vec = self.context_proj(context_vec)

        # out: fused bottleneck feature (same shape/role as before)
        # context_vec: global semantic descriptor, fed to every CSRR stage
        # gate_weights: kept for analysis/visualization (not used downstream)
        return out, context_vec, gate_weights


class CrossStageRoutingGate(nn.Module):
    """
    Generate voxel-wise routing weights for dilation-specific branches.

    The routing logits at decoder stage i are jointly conditioned on:
      1. stage-specific local branch responses F_i;
      2. the bottleneck spatial scale-prior map A_B;
      3. the bottleneck global semantic descriptor z.

    This implements the paper's key distinction:
        A_i = softmax(local_i(F_i) + prior_i(Up_i(A_B)) + semantic_i(z))
    rather than letting each decoder block make an isolated routing
    decision from its own input.
    """

    VALID_MODES = {"full", "global", "spatial", "local", "fixed"}

    def __init__(
        self,
        branch_ch,
        num_branches=3,
        guidance_ch=None,
        scale_prior_ch=4,
        routing_mode="full",
        route_cooperation=False,
    ):
        super().__init__()
        if routing_mode not in self.VALID_MODES:
            raise ValueError(
                f"Unsupported routing_mode={routing_mode!r}; "
                f"expected one of {sorted(self.VALID_MODES)}"
            )

        self.num_branches = num_branches
        self.guidance_ch = guidance_ch
        self.scale_prior_ch = scale_prior_ch
        self.routing_mode = routing_mode
        self.route_cooperation = bool(route_cooperation)
        self.capture_routing = False
        self.last_route_weights = None

        # A stage-specific transform lets the current decoder stage reinterpret
        # the previous stage's routing distribution at its own resolution.
        # Zero initialization preserves the independent-router behavior at
        # initialization while allowing this pathway to learn immediately.
        if self.route_cooperation:
            self.route_state_proj = nn.Conv3d(
                num_branches, num_branches, kernel_size=1, bias=False
            )
            nn.init.zeros_(self.route_state_proj.weight)
            self.route_state_scale = nn.Parameter(torch.ones(()))
        else:
            self.route_state_proj = None
            self.register_parameter("route_state_scale", None)

        # Stage-local evidence: every voxel observes all dilation-specific
        # branch responses before deciding which receptive field to prefer.
        self.local_router = nn.Conv3d(
            branch_ch * num_branches,
            num_branches,
            kernel_size=1,
        )

        # Map the four BCAM scale preferences (local/1/2/4) to the three
        # decoder dilation branches (1/2/3). Each decoder stage owns an
        # independent projection, so it can reinterpret the shared prior.
        self.scale_prior_proj = nn.Conv3d(
            scale_prior_ch,
            num_branches,
            kernel_size=1,
        )

        if guidance_ch is not None:
            hidden = max(guidance_ch // 2, 8)
            self.semantic_router = nn.Sequential(
                nn.Linear(guidance_ch, hidden),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Linear(hidden, num_branches),
            )
        else:
            self.semantic_router = None

        # Uniform routing at initialization preserves the scale of the old
        # fixed-concatenation implementation while allowing all three terms
        # to learn immediately.
        nn.init.zeros_(self.local_router.weight)
        nn.init.zeros_(self.local_router.bias)
        nn.init.zeros_(self.scale_prior_proj.weight)
        nn.init.zeros_(self.scale_prior_proj.bias)
        if self.semantic_router is not None:
            nn.init.zeros_(self.semantic_router[-1].weight)
            nn.init.zeros_(self.semantic_router[-1].bias)

    def set_capture(self, enabled=True):
        self.capture_routing = bool(enabled)
        if not self.capture_routing:
            self.last_route_weights = None

    def forward(
        self,
        branches,
        guidance=None,
        scale_prior=None,
        previous_route=None,
        return_route=False,
    ):
        if len(branches) != self.num_branches:
            raise ValueError(
                f"Expected {self.num_branches} receptive-field branches, "
                f"got {len(branches)}"
            )

        reference = branches[0]
        batch_size = reference.shape[0]
        spatial_size = reference.shape[2:]
        logits = None

        if self.routing_mode in {"full", "local"}:
            local_logits = self.local_router(torch.cat(branches, dim=1))
            logits = local_logits

        if self.routing_mode in {"full", "spatial"}:
            if scale_prior is None:
                raise ValueError(
                    f"routing_mode={self.routing_mode!r} requires the BCAM spatial scale prior"
                )
            if scale_prior.shape[1] != self.scale_prior_ch:
                raise ValueError(
                    f"Expected scale_prior with {self.scale_prior_ch} channels, "
                    f"got shape {tuple(scale_prior.shape)}"
                )
            resized_prior = F.interpolate(
                scale_prior,
                size=spatial_size,
                mode="trilinear",
                align_corners=False,
            )
            prior_logits = self.scale_prior_proj(resized_prior)
            logits = prior_logits if logits is None else logits + prior_logits

        if self.routing_mode in {"full", "global"}:
            if self.semantic_router is None or guidance is None:
                raise ValueError(
                    f"routing_mode={self.routing_mode!r} requires the BCAM global descriptor"
                )
            semantic_logits = self.semantic_router(guidance).view(
                batch_size,
                self.num_branches,
                1,
                1,
                1,
            )
            logits = semantic_logits if logits is None else logits + semantic_logits

        if (
            self.route_cooperation
            and previous_route is not None
            and self.routing_mode != "fixed"
        ):
            if previous_route.shape[1] != self.num_branches:
                raise ValueError(
                    f"Expected previous_route with {self.num_branches} channels, "
                    f"got shape {tuple(previous_route.shape)}"
                )
            previous_route = F.interpolate(
                previous_route,
                size=spatial_size,
                mode="trilinear",
                align_corners=False,
            )
            previous_logits = self.route_state_proj(
                torch.log(previous_route.clamp_min(1e-6))
            )
            logits = previous_logits if logits is None else logits + (
                self.route_state_scale * previous_logits
            )

        if logits is None:
            # Fixed-fusion control: uniform routing probabilities become a
            # unit gain after multiplying by the number of branches.
            route_probabilities = reference.new_full(
                (batch_size, self.num_branches, *spatial_size),
                1.0 / float(self.num_branches),
            )
        else:
            route_probabilities = torch.softmax(logits, dim=1)

        if self.capture_routing:
            # Store normalized probabilities for interpretable routing maps.
            self.last_route_weights = route_probabilities.detach()

        # Mean branch gain remains 1, matching the magnitude of the original
        # concatenation-based fusion when routing is uniform.
        branch_gains = route_probabilities * float(self.num_branches)
        weighted_branches = [
            branch * branch_gains[:, index : index + 1]
            for index, branch in enumerate(branches)
        ]
        if return_route:
            return weighted_branches, route_probabilities
        return weighted_branches


class CrossStageReceptiveFieldRouter(nn.Module):
    """
    Cross-Stage Receptive-Field Router (CSRR).

    Three dilation-specific decoder branches are routed at every voxel by
    the joint evidence produced by CrossStageRoutingGate.
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        guidance_ch=None,
        scale_prior_ch=4,
        routing_mode="full",
        route_cooperation=False,
    ):
        super().__init__()
        self.b1 = ConvNormAct(in_ch, out_ch, kernel_size=3, padding=1, dilation=1)
        self.b2 = ConvNormAct(in_ch, out_ch, kernel_size=3, padding=2, dilation=2)
        self.b3 = ConvNormAct(in_ch, out_ch, kernel_size=3, padding=3, dilation=3)

        self.router = CrossStageRoutingGate(
            branch_ch=out_ch,
            num_branches=3,
            guidance_ch=guidance_ch,
            scale_prior_ch=scale_prior_ch,
            routing_mode=routing_mode,
            route_cooperation=route_cooperation,
        )

        self.fuse = nn.Sequential(
            nn.Conv3d(out_ch * 3, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    @property
    def last_route_weights(self):
        return self.router.last_route_weights

    def set_routing_capture(self, enabled=True):
        self.router.set_capture(enabled)

    def forward(
        self,
        x,
        guidance=None,
        scale_prior=None,
        previous_route=None,
        return_route=False,
    ):
        branches = [self.b1(x), self.b2(x), self.b3(x)]
        branches, route_state = self.router(
            branches,
            guidance=guidance,
            scale_prior=scale_prior,
            previous_route=previous_route,
            return_route=True,
        )
        fused = self.fuse(torch.cat(branches, dim=1))
        return (fused, route_state) if return_route else fused


class DepthwiseSeparableConv3D(nn.Module):
    def __init__(self, in_ch, out_ch, dilation=1):
        super().__init__()
        padding = dilation
        self.block = nn.Sequential(
            nn.Conv3d(
                in_ch,
                in_ch,
                kernel_size=3,
                padding=padding,
                dilation=dilation,
                groups=in_ch,
                bias=False,
            ),
            nn.InstanceNorm3d(in_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ChannelSE3D(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(ch, hidden, kernel_size=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(hidden, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class EfficientCrossStageReceptiveFieldRouter(nn.Module):
    """Lower-FLOPs CSRR with depthwise-separable dilation branches."""

    def __init__(
        self,
        in_ch,
        out_ch,
        guidance_ch=None,
        scale_prior_ch=4,
        routing_mode="full",
        route_cooperation=False,
    ):
        super().__init__()
        inter_ch = max(out_ch // 2, 16)
        self.reduce = ConvNormAct(in_ch, inter_ch, kernel_size=1, padding=0)
        self.b1 = DepthwiseSeparableConv3D(inter_ch, inter_ch, dilation=1)
        self.b2 = DepthwiseSeparableConv3D(inter_ch, inter_ch, dilation=2)
        self.b3 = DepthwiseSeparableConv3D(inter_ch, inter_ch, dilation=3)

        self.router = CrossStageRoutingGate(
            branch_ch=inter_ch,
            num_branches=3,
            guidance_ch=guidance_ch,
            scale_prior_ch=scale_prior_ch,
            routing_mode=routing_mode,
            route_cooperation=route_cooperation,
        )

        self.fuse = nn.Sequential(
            nn.Conv3d(inter_ch * 3, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            ChannelSE3D(out_ch),
        )

    @property
    def last_route_weights(self):
        return self.router.last_route_weights

    def set_routing_capture(self, enabled=True):
        self.router.set_capture(enabled)

    def forward(
        self,
        x,
        guidance=None,
        scale_prior=None,
        previous_route=None,
        return_route=False,
    ):
        x = self.reduce(x)
        branches = [self.b1(x), self.b2(x), self.b3(x)]
        branches, route_state = self.router(
            branches,
            guidance=guidance,
            scale_prior=scale_prior,
            previous_route=previous_route,
            return_route=True,
        )
        fused = self.fuse(torch.cat(branches, dim=1))
        return (fused, route_state) if return_route else fused


# Backward-compatible import names for auxiliary scripts. The paper/module
# name is CSRR; keeping these aliases avoids breaking existing local tools.
MultiScaleFusionBlock = CrossStageReceptiveFieldRouter
EfficientMultiScaleFusionBlock = EfficientCrossStageReceptiveFieldRouter


class UpBlock(nn.Module):
    def __init__(
        self,
        in_ch,
        skip_ch,
        out_ch,
        fusion="msf",
        guidance_ch=None,
        scale_prior_ch=4,
        routing_mode="full",
        route_cooperation=False,
        lightweight_refinement=False,
    ):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        if fusion == "msf":
            self.fuse = CrossStageReceptiveFieldRouter(
                out_ch + skip_ch,
                out_ch,
                guidance_ch=guidance_ch,
                scale_prior_ch=scale_prior_ch,
                routing_mode=routing_mode,
                route_cooperation=route_cooperation,
            )
        elif fusion == "efficient":
            self.fuse = EfficientCrossStageReceptiveFieldRouter(
                out_ch + skip_ch,
                out_ch,
                guidance_ch=guidance_ch,
                scale_prior_ch=scale_prior_ch,
                routing_mode=routing_mode,
                route_cooperation=route_cooperation,
            )
        else:
            raise ValueError(f"Unsupported fusion type: {fusion}")
        self.res = (
            LightweightResidualBlock3D(out_ch)
            if lightweight_refinement
            else ResidualBlock3D(out_ch, out_ch)
        )

    def forward(
        self,
        x,
        skip,
        guidance=None,
        scale_prior=None,
        previous_route=None,
        return_route=False,
    ):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        fused = self.fuse(
            x,
            guidance=guidance,
            scale_prior=scale_prior,
            previous_route=previous_route,
            return_route=return_route,
        )
        if return_route:
            x, route_state = fused
        else:
            x = fused
        x = self.res(x)
        return (x, route_state) if return_route else x


class BCRFNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, base_ch=32, fusion="msf",
                 use_bcam_guidance=True, shuffle_guidance=False, routing_mode="full",
                 route_cooperation=False, lightweight_refinement=False):
        super().__init__()
        if routing_mode not in CrossStageRoutingGate.VALID_MODES:
            raise ValueError(
                f"Unsupported routing_mode={routing_mode!r}; "
                f"expected one of {sorted(CrossStageRoutingGate.VALID_MODES)}"
            )

        # --no_bcam_guidance retains the old fixed-fusion control behavior.
        if not use_bcam_guidance:
            routing_mode = "fixed"

        self.shuffle_guidance = shuffle_guidance
        self.routing_mode = routing_mode
        self.route_cooperation = bool(route_cooperation)
        self.lightweight_refinement = bool(lightweight_refinement)
        self.capture_routing = False
        self.last_bottleneck_scale_weights = None
        self.stem = ResidualBlock3D(in_channels, base_ch)
        self.enc2 = ResidualBlock3D(base_ch, base_ch * 2, stride=2)
        self.enc3 = ResidualBlock3D(base_ch * 2, base_ch * 4, stride=2)
        self.enc4 = ResidualBlock3D(base_ch * 4, base_ch * 8, stride=2)

        # BCAM is called explicitly (rather than via nn.Sequential) because
        # it now returns (feature, context_vec, gate_weights) instead of a
        # single tensor.
        self.bcam = PyramidContextModule(base_ch * 8, base_ch * 8)
        self.bcam_res = ResidualBlock3D(base_ch * 8, base_ch * 8)

        self.use_bcam_guidance = use_bcam_guidance
        guidance_ch = (base_ch * 8) if use_bcam_guidance else None
        scale_prior_ch = len(self.bcam.pool_scales) + 1

        self.dec3 = UpBlock(
            base_ch * 8,
            base_ch * 4,
            base_ch * 4,
            fusion=fusion,
            guidance_ch=guidance_ch,
            scale_prior_ch=scale_prior_ch,
            routing_mode=routing_mode,
            route_cooperation=self.route_cooperation,
        )
        self.dec2 = UpBlock(
            base_ch * 4,
            base_ch * 2,
            base_ch * 2,
            fusion=fusion,
            guidance_ch=guidance_ch,
            scale_prior_ch=scale_prior_ch,
            routing_mode=routing_mode,
            route_cooperation=self.route_cooperation,
        )
        self.dec1 = UpBlock(
            base_ch * 2,
            base_ch,
            base_ch,
            fusion=fusion,
            guidance_ch=guidance_ch,
            scale_prior_ch=scale_prior_ch,
            routing_mode=routing_mode,
            route_cooperation=self.route_cooperation,
            # Scheme 2 is applied only at the highest-resolution decoder stage
            # so its effect can be isolated from the other refinement blocks.
            lightweight_refinement=self.lightweight_refinement,
        )

        self.out_head = nn.Conv3d(base_ch, out_channels, kernel_size=1)
        self.aux_head2 = nn.Conv3d(base_ch * 2, out_channels, kernel_size=1)
        self.aux_head3 = nn.Conv3d(base_ch * 4, out_channels, kernel_size=1)

    def set_routing_capture(self, enabled=True):
        """
        Enable only for inference/visualization. Captured maps are detached
        but remain on the current device until the next forward pass.
        """
        self.capture_routing = bool(enabled)
        if not self.capture_routing:
            self.last_bottleneck_scale_weights = None
        for decoder in (self.dec3, self.dec2, self.dec1):
            decoder.fuse.set_routing_capture(enabled)

    def get_routing_maps(self):
        """Return the latest BCAM scale map and three decoder routing maps."""
        return {
            "bottleneck_scale": self.last_bottleneck_scale_weights,
            "decoder_stage_3": self.dec3.fuse.last_route_weights,
            "decoder_stage_2": self.dec2.fuse.last_route_weights,
            "decoder_stage_1": self.dec1.fuse.last_route_weights,
        }

    @staticmethod
    def _destroy_guidance_correspondence(context_vec, scale_prior):
        """
        Guidance-shuffling ablation that also works when batch_size == 1.

        For B>1, both guidance sources are assigned to another case. For
        B==1, the spatial prior is rolled along all three axes, destroying
        anatomical alignment while keeping its value distribution intact.
        """
        if context_vec.shape[0] > 1:
            perm = torch.roll(
                torch.arange(context_vec.shape[0], device=context_vec.device),
                shifts=1,
            )
            return context_vec[perm], scale_prior[perm]

        spatial_size = scale_prior.shape[2:]
        shifts = tuple(max(size // 2, 1) for size in spatial_size)
        shuffled_prior = torch.roll(scale_prior, shifts=shifts, dims=(2, 3, 4))
        return context_vec, shuffled_prior

    def forward(self, x):
        e1 = self.stem(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b, context_vec, scale_prior = self.bcam(e4)
        b = self.bcam_res(b)

        if self.capture_routing:
            self.last_bottleneck_scale_weights = scale_prior.detach()

        guidance = context_vec if self.use_bcam_guidance else None
        decoder_prior = scale_prior if self.use_bcam_guidance else None
        if guidance is not None and self.shuffle_guidance:
            guidance, decoder_prior = self._destroy_guidance_correspondence(
                guidance,
                decoder_prior,
            )

        if self.route_cooperation:
            d3, route3 = self.dec3(
                b,
                e3,
                guidance=guidance,
                scale_prior=decoder_prior,
                return_route=True,
            )
            d2, route2 = self.dec2(
                d3,
                e2,
                guidance=guidance,
                scale_prior=decoder_prior,
                previous_route=route3,
                return_route=True,
            )
            d1, _route1 = self.dec1(
                d2,
                e1,
                guidance=guidance,
                scale_prior=decoder_prior,
                previous_route=route2,
                return_route=True,
            )
        else:
            d3 = self.dec3(
                b,
                e3,
                guidance=guidance,
                scale_prior=decoder_prior,
            )
            d2 = self.dec2(
                d3,
                e2,
                guidance=guidance,
                scale_prior=decoder_prior,
            )
            d1 = self.dec1(
                d2,
                e1,
                guidance=guidance,
                scale_prior=decoder_prior,
            )

        out = self.out_head(d1)

        if self.training:
            aux2 = self.aux_head2(d2)
            aux3 = self.aux_head3(d3)
            aux2 = F.interpolate(aux2, size=out.shape[2:], mode="trilinear", align_corners=False)
            aux3 = F.interpolate(aux3, size=out.shape[2:], mode="trilinear", align_corners=False)
            return out, aux2, aux3

        return out


# Existing helper scripts import PMFNet. Keep the alias while using BCRF-Net
# as the paper-facing architecture name.
PMFNet = BCRFNet


# =========================================================
# EMA
# =========================================================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.ema = copy.deepcopy(model).to(device)
        self.ema.eval()

        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        model_state = model.state_dict()
        ema_state = self.ema.state_dict()

        for k, v in ema_state.items():
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + model_state[k] * (1.0 - self.decay))
            else:
                v.copy_(model_state[k])


# =========================================================
# Data
# =========================================================
def data_loader_kwargs(shuffle=False, batch_size_=1):
    kwargs = {
        "batch_size": batch_size_,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
        kwargs["prefetch_factor"] = prefetch_factor
    return kwargs


def get_loader():
    train_files, val_files = datafold_read(json_list, data_dir, fold_id=fold, key="training")

    print(f"Train cases: {len(train_files)}")
    print(f"Val cases: {len(val_files)}")

    train_transform = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys="image"),
        ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=(1.0, 1.0, 1.0),
            mode=("bilinear", "nearest"),
        ),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=roi_size,
            pos=2,
            neg=1,
            num_samples=crop_num_samples,
            image_key="image",
            image_threshold=0,
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandRotate90d(
            keys=["image", "label"],
            prob=0.5,
            max_k=3,
            spatial_axes=(0, 1),
        ),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        RandGaussianNoised(
            keys="image",
            prob=0.15,
            mean=0.0,
            std=0.01,
        ),
        RandGaussianSmoothd(
            keys="image",
            prob=0.10,
            sigma_x=(0.5, 1.0),
            sigma_y=(0.5, 1.0),
            sigma_z=(0.5, 1.0),
        ),
        RandAdjustContrastd(
            keys="image",
            prob=0.15,
            gamma=(0.7, 1.5),
        ),
        NormalizeIntensityd(
            keys="image",
            nonzero=True,
            channel_wise=True,
        ),
        EnsureTyped(
            keys=["image", "label"],
            device=None,
            track_meta=False,
        ),
    ])

    val_transform = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys="image"),
        ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=(1.0, 1.0, 1.0),
            mode=("bilinear", "nearest"),
        ),
        NormalizeIntensityd(
            keys="image",
            nonzero=True,
            channel_wise=True,
        ),
        EnsureTyped(
            keys=["image", "label"],
            device=None,
            track_meta=False,
        ),
    ])

    train_ds = CacheDataset(
        data=train_files,
        transform=train_transform,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    val_ds = CacheDataset(
        data=val_files,
        transform=val_transform,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    if len(train_ds) > 0:
        train_loader = DataLoader(
            train_ds,
            **data_loader_kwargs(shuffle=True),
        )
    else:
        train_loader = None

    val_loader = DataLoader(
        val_ds,
        **data_loader_kwargs(shuffle=False),
    )

    return train_loader, val_loader

    return train_loader, val_loader


# =========================================================
# Loss
# =========================================================
class DeepSupervisionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_loss = DiceFocalLoss(
            sigmoid=True,
            squared_pred=True,
            lambda_dice=0.7,
            lambda_focal=0.3,
        )
        self.weights = [1.0, 0.5, 0.25]

    def forward(self, outputs, target):
        if isinstance(outputs, (tuple, list)):
            total = 0.0
            for i, out in enumerate(outputs):
                total = total + self.weights[i] * self.base_loss(out, target)
            return total / sum(self.weights)

        return self.base_loss(outputs, target)


# =========================================================
# TTA + post-processing
# =========================================================
def tta_flip_dims(mode=4):
    axes = [2, 3, 4]
    if mode <= 1:
        return [()]
    if mode == 4:
        return [(), (2,), (3,), (4,)]
    if mode == 8:
        dims = [()]
        for r in range(1, 4):
            dims.extend(tuple(c) for c in combinations(axes, r))
        return dims
    raise ValueError("--tta_flips only supports 1, 4, or 8")


@torch.no_grad()
def tta_inference(inputs, inferer, mode=4):
    preds = []
    for dims in tta_flip_dims(mode):
        if len(dims) == 0:
            pred = inferer(inputs)
        else:
            flipped_in = torch.flip(inputs, dims=list(dims))
            pred = inferer(flipped_in)
            pred = torch.flip(pred, dims=list(dims))
        preds.append(pred)
    return torch.stack(preds, dim=0).mean(dim=0)


def largest_connected_component(mask):
    try:
        from scipy.ndimage import label
    except Exception:
        return mask

    labeled, num = label(mask)
    if num <= 1:
        return mask

    max_size = 0
    max_idx = 0
    for i in range(1, num + 1):
        size = (labeled == i).sum()
        if size > max_size:
            max_size = size
            max_idx = i

    return (labeled == max_idx).astype(mask.dtype)


def post_process_predictions(pred, et_min_size=0):
    """
    pred: [B, 3, H, W, D], binary {0, 1}
    channel order: 0=TC, 1=WT, 2=ET

    Tuned change:
    - WT keeps largest component.
    - ET is restricted to WT.
    - TC is restricted to WT but also absorbs ET, so ET is not accidentally removed
      by an overly conservative TC threshold.
    """
    pred_np = pred.detach().cpu().numpy().astype(np.uint8)

    for b in range(pred_np.shape[0]):
        wt = largest_connected_component(pred_np[b, 1])
        tc = pred_np[b, 0] * wt
        et = pred_np[b, 2] * wt

        if et.sum() > 0:
            et_lcc = largest_connected_component(et)
            if et_min_size > 0 and et_lcc.sum() < et_min_size:
                et = np.zeros_like(et)
            else:
                et = et_lcc

        tc = np.maximum(tc, et) * wt

        pred_np[b, 1] = wt
        pred_np[b, 0] = tc
        pred_np[b, 2] = et

    return torch.from_numpy(pred_np).to(pred.device).float()


def surface_mask_3d(mask):
    mask = mask.bool()
    if mask.sum() == 0:
        return mask
    x = mask.float().view(1, 1, *mask.shape)
    kernel = torch.ones((1, 1, 3, 3, 3), device=mask.device, dtype=x.dtype)
    neighbor_count = F.conv3d(x, kernel, padding=1).view_as(mask)
    eroded = neighbor_count == 27
    return mask & ~eroded


def min_distances_chunked(src, dst, chunk_size=None):
    chunk_size = int(chunk_size or hd95_chunk_size)
    chunks = []
    for start in range(0, src.shape[0], chunk_size):
        dist = torch.cdist(src[start : start + chunk_size], dst)
        chunks.append(dist.min(dim=1).values)
    return torch.cat(chunks, dim=0)


def hd95_pair_fallback(pred, target):
    target = target.bool()
    pred = pred.bool()

    if target.sum() == 0:
        return 0.0, 0.0

    image_diag = float(np.sqrt(sum((s - 1) ** 2 for s in target.shape)))
    if pred.sum() == 0:
        return image_diag, 1.0

    pred_surface = surface_mask_3d(pred)
    target_surface = surface_mask_3d(target)
    if pred_surface.sum() == 0 or target_surface.sum() == 0:
        return image_diag, 1.0

    pred_pts = torch.nonzero(pred_surface, as_tuple=False).float()
    target_pts = torch.nonzero(target_surface, as_tuple=False).float()

    d_pred_to_target = min_distances_chunked(pred_pts, target_pts)
    d_target_to_pred = min_distances_chunked(target_pts, pred_pts)
    distances = torch.cat([d_pred_to_target, d_target_to_pred], dim=0)
    return float(torch.quantile(distances, 0.95).item()), 1.0


@torch.no_grad()
def hd95_fallback_batch(preds, target):
    preds = preds.detach()
    target = target.detach()
    num_classes = preds.shape[1]
    sums = np.zeros(num_classes, dtype=np.float64)
    counts = np.zeros(num_classes, dtype=np.float64)

    for b in range(preds.shape[0]):
        for c in range(num_classes):
            value, valid = hd95_pair_fallback(preds[b, c], target[b, c])
            if valid > 0:
                sums[c] += value
                counts[c] += valid

    values = np.divide(
        sums,
        np.maximum(counts, 1e-8),
        out=np.zeros_like(sums),
        where=counts > 0,
    )
    return values, counts


# =========================================================
# Train / val
# =========================================================
def train_epoch(model, ema, loader, optimizer, scheduler, scaler, loss_func, epoch, log_file=None):
    model.train()
    run_loss = AverageMeter()
    start = time.time()

    for idx, batch_data in enumerate(loader):
        data = batch_data["image"].to(device, non_blocking=True)
        target = batch_data["label"].to(device, non_blocking=True)
        if use_channels_last and device.type == "cuda":
            data = data.to(memory_format=torch.channels_last_3d)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            outputs = model(data)
            loss = loss_func(outputs, target)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)
        scaler.step(optimizer)
        scaler.update()

        if ema is not None:
            ema.update(model)

        run_loss.update(loss.item(), data.shape[0])

        if idx % 20 == 0 or idx == len(loader) - 1:
            log_print(
                f"Epoch {epoch:03d}/{max_epochs:03d} "
                f"Step {idx:03d}/{len(loader):03d} "
                f"loss={float(run_loss.avg):.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.6e} "
                f"time={time.time() - start:.2f}s",
                log_file,
            )

        start = time.time()

    scheduler.step()
    return float(run_loss.avg)


@torch.no_grad()
def val_epoch(model, loader, inferer, epoch, thresholds=None, log_file=None, compute_hd95=True):
    model.eval()
    thresholds = thresholds or pred_thresholds

    dice_meter = AverageMeter()
    hd95_meter = AverageMeter()
    pr_counter = PRCounter(num_classes=3)

    dice_metric = DiceMetric(
        include_background=True,
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
    )

    hd95_metric = None
    if compute_hd95:
        hd95_metric = HausdorffDistanceMetric(
            include_background=True,
            percentile=95,
            reduction=MetricReduction.MEAN_BATCH,
            get_not_nans=True,
        )
    hd95_fallback_reason = None

    start = time.time()

    for idx, batch_data in enumerate(loader):
        data = batch_data["image"].to(device, non_blocking=True)
        target = batch_data["label"].to(device, non_blocking=True).float()

        logits = tta_inference(data, inferer, mode=tta_flips) if use_tta else inferer(data)
        probs = torch.sigmoid(logits)
        preds = (probs > thresholds_tensor(thresholds, probs)).float()

        if use_post_process:
            preds = post_process_predictions(preds)

        pred_list = decollate_batch(preds)
        label_list = decollate_batch(target)

        dice_metric.reset()
        dice_metric(y_pred=pred_list, y=label_list)
        dice_val, dice_not_nans = dice_metric.aggregate()
        dice_meter.update(dice_val.cpu().numpy(), dice_not_nans.cpu().numpy())

        if compute_hd95:
            if hd95_metric is not None:
                try:
                    hd95_metric.reset()
                    hd95_metric(y_pred=pred_list, y=label_list)
                    hd95_val, hd95_not_nans = hd95_metric.aggregate()
                    hd95_meter.update(hd95_val.cpu().numpy(), hd95_not_nans.cpu().numpy())
                except Exception as e:
                    hd95_fallback_reason = repr(e)
                    hd95_metric = None
                    log_print(
                        f"[WARN] MONAI HD95 failed, using PyTorch fallback. reason={hd95_fallback_reason}",
                        log_file,
                    )

            if hd95_metric is None:
                hd95_val, hd95_not_nans = hd95_fallback_batch(preds, target)
                hd95_meter.update(hd95_val, hd95_not_nans)

        pr_counter.update(preds, target)

        if idx % 10 == 0 or idx == len(loader) - 1:
            d = metric_triplet(dice_meter.avg)
            h = metric_triplet(hd95_meter.avg if compute_hd95 else [float("nan")] * 3)
            p = metric_triplet(pr_counter.precision())
            r = metric_triplet(pr_counter.recall())

            log_print(
                f"Val epoch={epoch:03d} "
                f"Step {idx:03d}/{len(loader):03d} | "
                f"thr(TC/WT/ET)=({thresholds[0]:.2f}, {thresholds[1]:.2f}, {thresholds[2]:.2f}) | "
                f"Dice(TC/WT/ET)=({d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f}) | "
                f"HD95(TC/WT/ET)=({h[0]:.4f}, {h[1]:.4f}, {h[2]:.4f}) | "
                f"Prec(TC/WT/ET)=({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}) | "
                f"Recall(TC/WT/ET)=({r[0]:.4f}, {r[1]:.4f}, {r[2]:.4f}) | "
                f"time={time.time() - start:.2f}s",
                log_file,
            )
            start = time.time()

    dice_avg = np.asarray(dice_meter.avg, dtype=np.float64)
    hd95_avg = np.asarray(
        hd95_meter.avg if compute_hd95 else [float("nan")] * 3,
        dtype=np.float64,
    )
    precision_avg = pr_counter.precision()
    recall_avg = pr_counter.recall()

    return {
        "dice": dice_avg,
        "hd95": hd95_avg,
        "precision": precision_avg,
        "recall": recall_avg,
        "mean_dice": float(np.mean(dice_avg)),
        "mean_hd95": float(np.nanmean(hd95_avg)) if compute_hd95 else float("nan"),
        "mean_precision": float(np.mean(precision_avg)),
        "mean_recall": float(np.mean(recall_avg)),
    }


def make_inferer(predictor):
    return partial(
        sliding_window_inference,
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        predictor=predictor,
        overlap=infer_overlap,
        mode="gaussian",
    )


def should_compute_hd95(epoch):
    if hd95_every <= 0:
        return False
    return epoch == max_epochs or epoch % (val_every * hd95_every) == 0


def build_model():
    model = BCRFNet(
        in_channels=4,
        out_channels=3,
        base_ch=base_ch,
        fusion=fusion_type,
        use_bcam_guidance=use_bcam_guidance,
        shuffle_guidance=shuffle_guidance,
        routing_mode=routing_mode,
        route_cooperation=route_cooperation,
        lightweight_refinement=lightweight_refinement,
    ).to(device)
    if use_channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)
    return model


def main(args):
    set_seed(seed)
    configure_torch_runtime()
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir, "train.log")
    metrics_csv = os.path.join(output_dir, "metrics.csv")

    if not args.append_log:
        init_file(log_file)
        init_file(metrics_csv)

    log_print("==== BCRF-Net Training on BraTS2021 ====", log_file)
    log_print(f"CUDA available: {torch.cuda.is_available()}", log_file)
    if torch.cuda.is_available():
        log_print(f"GPU: {torch.cuda.get_device_name(0)}", log_file)

    log_print(
        f"Config | fold={fold}, roi={roi_size}, batch_size={batch_size}, "
        f"crop_num_samples={crop_num_samples}, base_ch={base_ch}, "
        f"fusion_type={fusion_type}, routing_mode={routing_mode}, "
        f"route_cooperation={route_cooperation}, "
        f"lightweight_refinement={lightweight_refinement}, "
        f"use_bcam_guidance={use_bcam_guidance}, "
        f"shuffle_guidance={shuffle_guidance}, use_channels_last={use_channels_last}, "
        f"max_epochs={max_epochs}, val_every={val_every}, lr={lr}, "
        f"weight_decay={weight_decay}, infer_overlap={infer_overlap}, "
        f"use_tta={use_tta}, tta_flips={tta_flips}, "
        f"use_post_process={use_post_process}, thresholds={pred_thresholds}, "
        f"num_workers={num_workers}, cache_rate={cache_rate}, "
        f"persistent_workers={persistent_workers}, prefetch_factor={prefetch_factor}, "
        f"use_tf32={use_tf32}, save_every={save_every}, hd95_every={hd95_every}, "
        f"hd95_chunk_size={hd95_chunk_size}",
        log_file,
    )
    log_print(f"data_dir={data_dir}", log_file)
    log_print(f"json_list={json_list}", log_file)
    log_print(f"output_dir={output_dir}", log_file)

    train_loader, val_loader = get_loader()

    model = build_model()
    loss_func = DeepSupervisionLoss()

    # fused=True (or foreach=True as fallback) launches one fused CUDA kernel
    # for the whole parameter list instead of one kernel per tensor. This is
    # mathematically identical to the default AdamW step, just faster.
    optimizer_kwargs = dict(lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    try:
        optimizer = torch.optim.AdamW(model.parameters(), fused=(device.type == "cuda"), **optimizer_kwargs)
    except TypeError:
        try:
            optimizer = torch.optim.AdamW(model.parameters(), foreach=True, **optimizer_kwargs)
        except TypeError:
            optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)

    # CosineAnnealingLR avoids late warm restarts that can disturb a nearly converged model.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs,
        eta_min=5e-7,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=(use_amp and device.type == "cuda"),
    )

    start_epoch = 1
    best_dice = 0.0

    if args.checkpoint:
        checkpoint, ckpt_epoch, ckpt_best = load_model_checkpoint(model, args.checkpoint, strict=True)
        log_print(f"Loaded checkpoint: {args.checkpoint}", log_file)
        log_print(f"Checkpoint epoch: {ckpt_epoch}, checkpoint best dice: {ckpt_best:.6f}", log_file)

        if args.resume_state and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if checkpoint.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if checkpoint.get("scaler_state_dict") is not None:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            start_epoch = ckpt_epoch + 1
            best_dice = ckpt_best
            log_print(f"Resume optimizer/scheduler/scaler from epoch {ckpt_epoch}", log_file)
        else:
            log_print("Fine-tune mode: model weights loaded, optimizer/scheduler reset.", log_file)

    ema = ModelEMA(model, decay=args.ema_decay)
    inferer = make_inferer(ema.ema)

    for epoch in range(start_epoch, max_epochs + 1):
        log_print("=" * 100, log_file)

        train_loss = train_epoch(
            model=model,
            ema=ema,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            loss_func=loss_func,
            epoch=epoch,
            log_file=log_file,
        )

        log_print(f"Train loss: {train_loss:.4f}", log_file)

        if epoch % val_every == 0:
            compute_hd95 = hd95_every > 0 and should_compute_hd95(epoch)
            metrics = val_epoch(
                model=ema.ema,
                loader=val_loader,
                inferer=inferer,
                epoch=epoch,
                thresholds=pred_thresholds,
                log_file=log_file,
                compute_hd95=compute_hd95,
            )

            d = metric_triplet(metrics["dice"])
            h = metric_triplet(metrics["hd95"])
            p = metric_triplet(metrics["precision"])
            r = metric_triplet(metrics["recall"])

            log_print(
                f"[Validation @ epoch {epoch}] "
                f"Dice(TC/WT/ET)=({d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f}) | "
                f"HD95(TC/WT/ET)=({h[0]:.4f}, {h[1]:.4f}, {h[2]:.4f}) | "
                f"Precision(TC/WT/ET)=({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}) | "
                f"Recall(TC/WT/ET)=({r[0]:.4f}, {r[1]:.4f}, {r[2]:.4f}) | "
                f"Mean Dice={metrics['mean_dice']:.4f} | "
                f"Mean HD95={metrics['mean_hd95']:.4f} | "
                f"Mean Precision={metrics['mean_precision']:.4f} | "
                f"Mean Recall={metrics['mean_recall']:.4f}",
                log_file,
            )

            save_metrics_csv(
                csv_path=metrics_csv,
                epoch=epoch,
                train_loss=train_loss,
                metrics=metrics,
                thresholds=pred_thresholds,
            )

            log_print(f"Metrics saved to: {metrics_csv}", log_file)

            if metrics["mean_dice"] > best_dice:
                log_print(
                    f"New best Mean Dice: {best_dice:.6f} -> {metrics['mean_dice']:.6f}",
                    log_file,
                )
                best_dice = metrics["mean_dice"]
                save_checkpoint(
                    model=ema.ema,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    best_dice=best_dice,
                    filename="best_model.pt",
                )

        if save_every > 0 and (epoch % save_every == 0 or epoch == max_epochs):
            save_checkpoint(
                model=ema.ema,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_dice=best_dice,
                filename="last_model.pt",
            )

    log_print(f"Training Finished! Best Mean Dice: {best_dice:.6f}", log_file)


def validate_only(args):
    set_seed(seed)
    configure_torch_runtime()
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir, "validate_tuned.log")
    metrics_csv = os.path.join(output_dir, "validate_tuned_metrics.csv")
    init_file(log_file)
    init_file(metrics_csv)

    log_print("==== BCRF-Net Validate Only ====", log_file)
    log_print(f"CUDA available: {torch.cuda.is_available()}", log_file)
    if torch.cuda.is_available():
        log_print(f"GPU: {torch.cuda.get_device_name(0)}", log_file)

    _, val_loader = get_loader()

    model = build_model()
    ckpt_path = args.checkpoint or os.path.join(output_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    _, ckpt_epoch, best_dice = load_model_checkpoint(model, ckpt_path, strict=True)
    model.eval()

    log_print(f"Loaded checkpoint: {ckpt_path}", log_file)
    log_print(f"Checkpoint epoch: {ckpt_epoch}", log_file)
    log_print(f"Checkpoint best dice: {best_dice}", log_file)
    log_print(f"Thresholds: {pred_thresholds}", log_file)

    inferer = make_inferer(model)

    metrics = val_epoch(
        model=model,
        loader=val_loader,
        inferer=inferer,
        epoch=ckpt_epoch,
        thresholds=pred_thresholds,
        log_file=log_file,
    )

    d = metric_triplet(metrics["dice"])
    h = metric_triplet(metrics["hd95"])
    p = metric_triplet(metrics["precision"])
    r = metric_triplet(metrics["recall"])

    log_print("=" * 100, log_file)
    log_print(
        f"[Tuned Validation Result] "
        f"Dice(TC/WT/ET)=({d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f}) | "
        f"HD95(TC/WT/ET)=({h[0]:.4f}, {h[1]:.4f}, {h[2]:.4f}) | "
        f"Precision(TC/WT/ET)=({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}) | "
        f"Recall(TC/WT/ET)=({r[0]:.4f}, {r[1]:.4f}, {r[2]:.4f}) | "
        f"Mean Dice={metrics['mean_dice']:.4f} | "
        f"Mean HD95={metrics['mean_hd95']:.4f} | "
        f"Mean Precision={metrics['mean_precision']:.4f} | "
        f"Mean Recall={metrics['mean_recall']:.4f}",
        log_file,
    )

    save_metrics_csv(
        csv_path=metrics_csv,
        epoch=ckpt_epoch,
        train_loss=0.0,
        metrics=metrics,
        thresholds=pred_thresholds,
    )

    log_print(f"Tuned validation metrics saved to: {metrics_csv}", log_file)


def parse_threshold_grid(grid_text):
    if grid_text is None or grid_text.strip() == "":
        return [
            [0.45, 0.50, 0.55],
            [0.40, 0.45, 0.50],
            [0.30, 0.35, 0.40, 0.45],
        ]

    parts = grid_text.split(";")
    if len(parts) != 3:
        raise ValueError("--threshold_grid must look like '0.45,0.50;0.40,0.45;0.30,0.35,0.40'")
    return [[float(x) for x in part.split(",") if x.strip()] for part in parts]


@torch.no_grad()
def threshold_search(args):
    set_seed(seed)
    configure_torch_runtime()
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir, "threshold_search.log")
    result_csv = os.path.join(output_dir, "threshold_search.csv")
    init_file(log_file)
    init_file(result_csv)

    log_print("==== BCRF-Net Threshold Search ====", log_file)
    log_print(f"CUDA available: {torch.cuda.is_available()}", log_file)
    if torch.cuda.is_available():
        log_print(f"GPU: {torch.cuda.get_device_name(0)}", log_file)

    _, val_loader = get_loader()

    model = build_model()
    ckpt_path = args.checkpoint or os.path.join(output_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    _, ckpt_epoch, best_dice = load_model_checkpoint(model, ckpt_path, strict=True)
    model.eval()

    grid = parse_threshold_grid(args.threshold_grid)
    threshold_sets = [tuple(x) for x in product(grid[0], grid[1], grid[2])]

    log_print(f"Loaded checkpoint: {ckpt_path}", log_file)
    log_print(f"Checkpoint epoch: {ckpt_epoch}, best dice: {best_dice}", log_file)
    log_print(f"Threshold candidates: {len(threshold_sets)}", log_file)

    counters = {
        th: {
            "dice": DiceCounter(num_classes=3),
            "pr": PRCounter(num_classes=3),
        }
        for th in threshold_sets
    }

    inferer = make_inferer(model)
    start = time.time()

    for idx, batch_data in enumerate(val_loader):
        data = batch_data["image"].to(device, non_blocking=True)
        target = batch_data["label"].to(device, non_blocking=True).float()

        logits = tta_inference(data, inferer, mode=tta_flips) if use_tta else inferer(data)
        probs = torch.sigmoid(logits)

        for th in threshold_sets:
            preds = (probs > thresholds_tensor(th, probs)).float()
            if use_post_process:
                preds = post_process_predictions(preds)
            counters[th]["dice"].update(preds, target)
            counters[th]["pr"].update(preds, target)

        if idx % 10 == 0 or idx == len(val_loader) - 1:
            log_print(
                f"Threshold search Step {idx:03d}/{len(val_loader):03d} "
                f"time={time.time() - start:.2f}s",
                log_file,
            )
            start = time.time()

    rows = []
    for th, counter in counters.items():
        dice = counter["dice"].values()
        precision = counter["pr"].precision()
        recall = counter["pr"].recall()
        rows.append({
            "threshold_tc": th[0],
            "threshold_wt": th[1],
            "threshold_et": th[2],
            "dice_tc": dice[0],
            "dice_wt": dice[1],
            "dice_et": dice[2],
            "mean_dice": float(np.mean(dice)),
            "precision_tc": precision[0],
            "precision_wt": precision[1],
            "precision_et": precision[2],
            "recall_tc": recall[0],
            "recall_wt": recall[1],
            "recall_et": recall[2],
            "mean_precision": float(np.mean(precision)),
            "mean_recall": float(np.mean(recall)),
        })

    rows = sorted(rows, key=lambda x: x["mean_dice"], reverse=True)

    with open(result_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    log_print(f"Threshold search saved to: {result_csv}", log_file)
    log_print("Top 10 threshold sets:", log_file)
    for row in rows[:10]:
        log_print(
            f"thr=({row['threshold_tc']:.2f}, {row['threshold_wt']:.2f}, {row['threshold_et']:.2f}) | "
            f"Dice=({row['dice_tc']:.4f}, {row['dice_wt']:.4f}, {row['dice_et']:.4f}) | "
            f"Mean Dice={row['mean_dice']:.4f} | "
            f"Recall=({row['recall_tc']:.4f}, {row['recall_wt']:.4f}, {row['recall_et']:.4f})",
            log_file,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="BCRF-Net BraTS2021 training / validation.")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "val", "threshold_search"])
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--json_list", type=str, default=DEFAULT_JSON_LIST)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path for val, threshold_search, resume, or fine-tune")
    parser.add_argument("--resume_state", action="store_true", help="also resume optimizer/scheduler/scaler")
    parser.add_argument("--append_log", action="store_true", help="append train.log/metrics.csv instead of clearing them")

    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--fold", type=int, default=fold)
    parser.add_argument("--max_epochs", type=int, default=max_epochs)
    parser.add_argument("--val_every", type=int, default=val_every)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--weight_decay", type=float, default=weight_decay)
    parser.add_argument("--base_ch", type=int, default=base_ch)
    parser.add_argument("--fusion_type", type=str, default=fusion_type, choices=["msf", "efficient"])
    parser.add_argument(
        "--routing_mode",
        type=str,
        default=routing_mode,
        choices=["full", "global", "spatial", "local", "fixed"],
        help="CSRR ablation: full uses local response + spatial prior + global semantics",
    )
    parser.add_argument(
        "--no_bcam_guidance",
        action="store_true",
        help="legacy ablation alias: disable BCAM guidance and use fixed fusion",
    )
    parser.add_argument(
        "--shuffle_guidance",
        action="store_true",
        help="ablation: destroy the bottleneck-to-decoder guidance correspondence",
    )
    parser.add_argument(
        "--no_route_cooperation",
        action="store_false",
        dest="route_cooperation",
        help="ablation: disable previous-stage routing-state input",
    )
    parser.add_argument(
        "--standard_refinement",
        action="store_false",
        dest="lightweight_refinement",
        help="use the original full 3x3x3 residual block at decoder stage 1",
    )
    parser.set_defaults(
        route_cooperation=route_cooperation,
        lightweight_refinement=lightweight_refinement,
    )

    parser.add_argument("--batch_size", type=int, default=batch_size)
    parser.add_argument("--sw_batch_size", type=int, default=sw_batch_size)
    parser.add_argument("--num_workers", type=int, default=num_workers)
    parser.add_argument("--cache_rate", type=float, default=cache_rate)
    parser.add_argument("--prefetch_factor", type=int, default=prefetch_factor)
    parser.add_argument("--persistent_workers", action="store_true", default=persistent_workers)
    parser.add_argument("--no_persistent_workers", action="store_false", dest="persistent_workers")
    parser.add_argument("--crop_num_samples", type=int, default=crop_num_samples)
    parser.add_argument("--roi_size", type=int, nargs=3, default=roi_size)

    parser.add_argument("--infer_overlap", type=float, default=infer_overlap)
    parser.add_argument("--thresholds", type=float, nargs=3, default=pred_thresholds, help="TC WT ET thresholds")
    parser.add_argument("--threshold_grid", type=str, default="", help="example: '0.45,0.50;0.40,0.45;0.30,0.35,0.40'")
    parser.add_argument("--tta_flips", type=int, default=tta_flips, choices=[1, 4, 8])
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--no_post_process", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--tf32", action="store_true", default=use_tf32)
    parser.add_argument("--no_tf32", action="store_false", dest="tf32")
    parser.add_argument("--channels_last", action="store_true", default=use_channels_last,
                         help="use channels_last_3d memory format (speed only, no effect on results)")
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--save_every", type=int, default=save_every, help="Save last_model.pt every N epochs. 0 disables periodic last checkpoints.")
    parser.add_argument("--hd95_every", type=int, default=hd95_every, help="Compute HD95 every N validation events. 0 skips HD95 during training validation.")
    parser.add_argument("--hd95_chunk_size", type=int, default=hd95_chunk_size, help="Chunk size for the exact PyTorch HD95 fallback.")

    return parser.parse_args()


def apply_args(args):
    global seed, fold, batch_size, sw_batch_size, num_workers, cache_rate
    global prefetch_factor, persistent_workers
    global roi_size, max_epochs, val_every, lr, weight_decay, infer_overlap
    global use_amp, use_tta, tta_flips, use_post_process, use_tf32, use_channels_last, crop_num_samples
    global base_ch, fusion_type, pred_thresholds, data_dir, json_list, output_dir
    global save_every, hd95_every, hd95_chunk_size
    global use_bcam_guidance, routing_mode, shuffle_guidance
    global route_cooperation, lightweight_refinement

    seed = args.seed
    fold = args.fold
    batch_size = args.batch_size
    sw_batch_size = args.sw_batch_size
    num_workers = args.num_workers
    cache_rate = args.cache_rate
    prefetch_factor = args.prefetch_factor
    persistent_workers = args.persistent_workers
    roi_size = tuple(args.roi_size)
    max_epochs = args.max_epochs
    val_every = args.val_every
    lr = args.lr
    weight_decay = args.weight_decay
    infer_overlap = args.infer_overlap
    use_amp = not args.no_amp
    use_tf32 = args.tf32
    use_channels_last = args.channels_last
    use_tta = not args.no_tta
    tta_flips = args.tta_flips
    use_post_process = not args.no_post_process
    crop_num_samples = args.crop_num_samples
    base_ch = args.base_ch
    fusion_type = args.fusion_type
    pred_thresholds = tuple(args.thresholds)
    data_dir = args.data_dir
    json_list = args.json_list
    output_dir = args.output_dir
    save_every = args.save_every
    hd95_every = args.hd95_every
    hd95_chunk_size = args.hd95_chunk_size
    use_bcam_guidance = not args.no_bcam_guidance
    routing_mode = "fixed" if args.no_bcam_guidance else args.routing_mode
    shuffle_guidance = args.shuffle_guidance
    route_cooperation = args.route_cooperation
    lightweight_refinement = args.lightweight_refinement


if __name__ == "__main__":
    args = parse_args()
    apply_args(args)


    if args.mode == "train":
        main(args)
    elif args.mode == "val":
        validate_only(args)
    else:
        threshold_search(args)

