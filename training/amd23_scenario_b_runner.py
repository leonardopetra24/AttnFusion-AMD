"""AMD23 Scenario B: auditable Colab training and held-out evaluation (ID 11215).

This code reconstructs the primary architecture described in the submitted
manuscript. Compare module details with the ORIGINAL training
notebooks before claiming an implementation-identical rerun.

The test split is not accessed during training. A separate, explicitly gated
function performs a one-time held-out evaluation after all 15 runs finish.
This is internal image-level testing, not independent external validation.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

LABELS = ("AMD", "Cataract", "DR", "Normal")
SEEDS = (42, 123, 2026)
MODELS = (
    "EfficientNet-B0", "ConvNeXt-Tiny", "Static feature fusion",
    "Independent CBAM", "AttnFusion-AMD",
)
COUNT_TARGETS = {
    "AMD": {"train": 370, "validation": 50, "test": 74},
    "Cataract": {"train": 375, "validation": 50, "test": 75},
    "DR": {"train": 375, "validation": 50, "test": 75},
    "Normal": {"train": 375, "validation": 50, "test": 75},
}
PARAMETER_TARGETS_M = {
    "EfficientNet-B0": 4.01,
    "ConvNeXt-Tiny": 27.82,
    "Static feature fusion": 31.84,
    "Independent CBAM": 32.11,
    "AttnFusion-AMD": 36.03,
}
SPLIT_ID = "attnfusion_holdout_11215_v1_seed11215"
SPLIT_SEED = 11215
CODE_VERSION = "scenario_b_runner_v1.1_20261109"


@dataclass(frozen=True)
class TrainConfig:
    split_root: str = "/content/drive/MyDrive/AMD23_SCENARIO_B_OUTPUT_ID11215"
    run_root: str = "/content/drive/MyDrive/AMD23_SCENARIO_B_TRAINING_ID11215"
    local_train_cache: str = "/content/amd23_scenario_b_cache"
    cache_images_locally: bool = True
    require_gpu: bool = True
    batch_size: int = 16
    eval_batch_size: int = 16
    num_workers: int = 2
    lr: float = 1e-4
    max_epochs: int = 50
    patience: int = 5
    image_size: int = 224
    dropout: float = 0.5
    gate_hidden_channels: int = 1024
    amp: bool = True
    training_seeds: tuple[int, ...] = SEEDS
    model_names: tuple[str, ...] = MODELS
    max_new_runs_per_session: int = 2
    bootstrap_iterations: int = 2000
    inference_metrics_seed: int = 11215


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stable_digest(value: dict) -> str:
    contents = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(contents.encode("utf-8")).hexdigest()


def atomic_json(path: str | Path, obj: dict | list) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_csv(path: str | Path, df: pd.DataFrame) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_torch_save(path: str | Path, obj: dict) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def model_slug(name: str) -> str:
    if name not in MODELS:
        raise ValueError(f"Unknown model name: {name}")
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def train_metadata(cfg: TrainConfig, manifest_sha: str) -> dict:
    # All experiment-defining properties are locked before training.
    return {
        "protocol": "AMD23 Scenario B - internal held-out evaluation",
        "code_version": CODE_VERSION,
        "runner_source_sha256": sha256_file(Path(__file__)),
        "split_id": SPLIT_ID,
        "manifest_sha256": manifest_sha,
        "architecture": "torchvision ConvNeXt-Tiny and EfficientNet-B0; 1024-channel 1x1 cross gates",
        "model_names": list(cfg.model_names),
        "seeds": list(cfg.training_seeds),
        "image_size": cfg.image_size,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "max_epochs": cfg.max_epochs,
        "patience": cfg.patience,
        "dropout": cfg.dropout,
        "gate_hidden_channels": cfg.gate_hidden_channels,
        "amp": cfg.amp,
        "optimizer": "Adam (default betas/epsilon, no weight decay)",
        "checkpoint_rule": "lowest validation loss",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
    }


def verify_manifest(cfg: TrainConfig, include_test_files: bool = False) -> tuple[pd.DataFrame, str]:
    """Inspect split metadata; check train/val files only until final testing."""
    root = Path(cfg.split_root)
    path = root / "split_manifest_v1.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    df = pd.read_csv(path, dtype={"sample_id": str, "split_id": str})
    expected_columns = {"split", "class", "class_index", "split_relative_path", "sample_id"}
    missing = expected_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing split manifest columns: {sorted(missing)}")
    if len(df) != 1994:
        raise ValueError(f"Expected 1,994 manifest rows; found {len(df)}")
    if "split_seed" not in df or not (df["split_seed"].astype(str) == "11215").all():
        raise ValueError("Split seed in manifest must be 11215 for every row.")
    if "split_id" not in df or not (df["split_id"] == SPLIT_ID).all():
        raise ValueError(f"Expected split ID {SPLIT_ID}; found a different split.")
    if df["sample_id"].duplicated().any():
        raise ValueError("Manifest contains repeated sample IDs.")
    if df["split_relative_path"].duplicated().any():
        raise ValueError("Manifest contains repeated destination image paths.")
    for class_name, targets in COUNT_TARGETS.items():
        for split, count in targets.items():
            actual = int(((df["class"] == class_name) & (df["split"] == split)).sum())
            if actual != count:
                raise ValueError(f"Unexpected {split}/{class_name} count: {actual} (expected {count})")
    for class_id, class_name in enumerate(LABELS):
        if not (df.loc[df["class"] == class_name, "class_index"].astype(int) == class_id).all():
            raise ValueError(f"Incorrect class_index for {class_name}: expected {class_id}")
    if set(df["split"]) != {"train", "validation", "test"}:
        raise ValueError("Split names must be train, validation, and test.")

    # No image duplicate, near-duplicate, or patient-overlap audit is performed.
    selected = df if include_test_files else df[df["split"].isin(["train", "validation"])]
    absent = []
    for row in selected.itertuples(index=False):
        file_path = root / "split_images" / row.split_relative_path
        if not file_path.is_file():
            absent.append(str(file_path))
            if len(absent) >= 5:
                break
    if absent:
        raise FileNotFoundError(f"Missing exported image(s): {absent}")
    if not include_test_files:
        print("Manifest verified. Training and validation files are present. Test images were not read.")
    else:
        print("Manifest and all 1,994 exported files verified for final evaluation.")
    return df, sha256_file(path)


def init_experiment(cfg: TrainConfig, manifest_sha: str) -> tuple[Path, str]:
    if tuple(cfg.model_names) != MODELS or tuple(cfg.training_seeds) != SEEDS:
        raise ValueError("Scenario B requires all five primary models and all three locked training seeds.")
    root = Path(cfg.run_root)
    root.mkdir(parents=True, exist_ok=True)
    meta = train_metadata(cfg, manifest_sha)
    digest = stable_digest(meta)
    lock_path = root / "experiment_lock.json"
    if lock_path.is_file():
        previous = json.loads(lock_path.read_text(encoding="utf-8"))
        if previous.get("experiment_digest") != digest:
            raise RuntimeError(
                "Experiment configuration or manifest has changed. Do not mix runs. "
                "Restore the original settings or choose a NEW RUN_ROOT. "
                f"Expected digest: {previous.get('experiment_digest')} / current: {digest}"
            )
    else:
        atomic_json(lock_path, {
            "experiment_digest": digest,
            "experiment_metadata": meta,
            "created_at_utc": utc_now(),
            "test_evaluation_status": "locked_until_15_runs_complete",
        })
    return root, digest


def train_transforms(cfg: TrainConfig):
    return transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def eval_transforms(cfg: TrainConfig):
    return transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def prepare_image_paths(cfg: TrainConfig, df: pd.DataFrame, splits=("train", "validation")) -> dict[str, list[Path]]:
    """Optionally stage only training/validation files to fast Colab storage."""
    local_root = Path(cfg.local_train_cache)
    split_root = Path(cfg.split_root) / "split_images"
    result: dict[str, list[Path]] = {}
    for split in splits:
        if split == "test":
            raise RuntimeError("Test images cannot be staged by the training preparation function.")
        subset = df[df["split"] == split].sort_values(["class_index", "sample_id"])
        local = []
        for n, row in enumerate(subset.itertuples(index=False), 1):
            source = split_root / row.split_relative_path
            target = local_root / row.split_relative_path if cfg.cache_images_locally else source
            if cfg.cache_images_locally:
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.is_file() or target.stat().st_size != source.stat().st_size:
                    tmp = target.with_name(target.name + ".part")
                    try:
                        shutil.copy2(source, tmp)
                        os.replace(tmp, target)
                    finally:
                        if tmp.exists():
                            tmp.unlink()
                if n % 400 == 0:
                    print(f"Staged {split}: {n}/{len(subset)} images")
            local.append(target)
        result[split] = local
        print(f"{split}: {len(local)} images available at " + (str(local_root) if cfg.cache_images_locally else str(split_root)))
    return result


class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, paths: list[Path], transform):
        self.df = df.reset_index(drop=True)
        self.paths = list(paths)
        self.transform = transform
        self.labels = self.df["class_index"].astype(int).to_numpy()
        if len(self.df) != len(self.paths):
            raise ValueError("Manifest row count and image path count do not match.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as img:
            image = img.convert("RGB")
            tensor = self.transform(image)
        return tensor, int(self.labels[index])


def sorted_partition(df: pd.DataFrame, split: str) -> pd.DataFrame:
    return df[df["split"] == split].sort_values(["class_index", "sample_id"]).reset_index(drop=True)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Match the legacy protocol: strict CUDA determinism is not enabled.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def seed_loader_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int,
                  num_workers: int, epoch: int = 0) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed) + epoch * 100003)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        worker_init_fn=seed_loader_worker,
        generator=generator,
        drop_last=False,
    )


# -----------------------------------------------------------------------------
# Models. Backbone + 1x1-gate parameter counts are checked against the PDF.
# -----------------------------------------------------------------------------
class SingleEfficientNet(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.network = models.efficientnet_b0(weights=weights)
        self.network.classifier[1] = nn.Linear(1280, 4)

    def forward(self, x):
        return self.network(x)


class SingleConvNeXt(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.network = models.convnext_tiny(weights=weights)
        self.network.classifier[2] = nn.Linear(768, 4)

    def forward(self, x):
        return self.network(x)


class FeaturePair(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        cw = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        ew = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.convnext = models.convnext_tiny(weights=cw).features
        self.efficientnet = models.efficientnet_b0(weights=ew).features

    def forward(self, x):
        return self.convnext(x), self.efficientnet(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.max(x, dim=1, keepdim=True)[0]
        gate = torch.sigmoid(self.conv(torch.cat((avg, mx), dim=1)))
        return x * gate


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction=16)
        self.spatial = SpatialAttention(kernel_size=7)

    def forward(self, x):
        return self.spatial(self.channel(x))


class CrossGuidedGate(nn.Module):
    """One directional 1x1-gate: source C and aligned context E -> alpha.

    Input projections have no bias; output 1x1 convolution has bias.
    Hidden channel width 1024 agrees with the paper's 36.03 M total.
    """
    def __init__(self, source_channels: int, context_channels: int, hidden: int = 1024):
        super().__init__()
        self.source_projection = nn.Conv2d(source_channels, hidden, kernel_size=1, bias=False)
        self.context_projection = nn.Conv2d(context_channels, hidden, kernel_size=1, bias=False)
        self.gate_projection = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)

    def forward(self, source: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        aligned = F.interpolate(context, size=source.shape[-2:], mode="bilinear", align_corners=False)
        gate = self.source_projection(source) + self.context_projection(aligned)
        gate = torch.sigmoid(self.gate_projection(F.relu(gate)))
        return source * gate


class FusionClassifier(nn.Module):
    def __init__(self, kind: str, pretrained: bool, dropout: float, hidden: int):
        super().__init__()
        if kind not in ("Static feature fusion", "Independent CBAM", "AttnFusion-AMD"):
            raise ValueError(f"Unsupported fusion type: {kind}")
        self.kind = kind
        self.pair = FeaturePair(pretrained=pretrained)
        if kind == "Independent CBAM":
            self.convnext_attention = CBAM(768)
            self.efficientnet_attention = CBAM(1280)
        elif kind == "AttnFusion-AMD":
            self.efficientnet_to_convnext = CrossGuidedGate(768, 1280, hidden)
            self.convnext_to_efficientnet = CrossGuidedGate(1280, 768, hidden)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(768 + 1280, 4)

    def forward(self, x):
        fc, fe = self.pair(x)
        if self.kind == "Independent CBAM":
            fc = self.convnext_attention(fc)
            fe = self.efficientnet_attention(fe)
        elif self.kind == "AttnFusion-AMD":
            # Both gates use the original (ungated) feature maps.
            fc_gated = self.efficientnet_to_convnext(fc, fe)
            fe_gated = self.convnext_to_efficientnet(fe, fc)
            fc, fe = fc_gated, fe_gated
        pooled = torch.cat([F.adaptive_avg_pool2d(fc, 1).flatten(1),
                            F.adaptive_avg_pool2d(fe, 1).flatten(1)], dim=1)
        return self.classifier(self.dropout(pooled))


def build_model(name: str, pretrained: bool = True,
                dropout: float = 0.5, hidden: int = 1024) -> nn.Module:
    if name == "EfficientNet-B0":
        return SingleEfficientNet(pretrained)
    if name == "ConvNeXt-Tiny":
        return SingleConvNeXt(pretrained)
    if name in ("Static feature fusion", "Independent CBAM", "AttnFusion-AMD"):
        return FusionClassifier(name, pretrained, dropout, hidden)
    raise ValueError(f"Unsupported model name: {name}")


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def audit_parameter_counts(cfg: TrainConfig) -> pd.DataFrame:
    """Create models without downloads to check architecture parameter counts."""
    rows = []
    for name in cfg.model_names:
        model = build_model(name, pretrained=False, dropout=cfg.dropout,
                            hidden=cfg.gate_hidden_channels)
        actual = parameter_count(model) / 1e6
        expected = PARAMETER_TARGETS_M[name]
        close = abs(actual - expected) <= 0.025
        rows.append({"model": name, "parameters_m": round(actual, 5),
                     "manuscript_parameters_m": expected, "within_tolerance": close})
        del model
    gc.collect()
    df = pd.DataFrame(rows)
    if not df["within_tolerance"].all():
        raise RuntimeError("Parameter counts disagree with the submitted manuscript; STOP and inspect model definitions.")
    return df


# -----------------------------------------------------------------------------
# Training engine with atomic per-epoch resume checkpoints.
# -----------------------------------------------------------------------------
def device_for_training(cfg: TrainConfig) -> torch.device:
    if cfg.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("GPU is required. In Colab choose Runtime > Change runtime type > T4 GPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    return device


def create_scaler(device: torch.device, cfg: TrainConfig):
    enabled = bool(device.type == "cuda" and cfg.amp)
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_for(device: torch.device, cfg: TrainConfig):
    if device.type == "cuda" and cfg.amp:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def optimizer_to(optimizer: torch.optim.Optimizer, device: torch.device):
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                state[name] = value.to(device)


def rng_capture() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def rng_restore(rng: dict) -> None:
    if not rng:
        return
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if torch.cuda.is_available() and rng.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(rng["torch_cuda"])


def epoch_train(model: nn.Module, loader: DataLoader, optimizer, scaler,
                device: torch.device, cfg: TrainConfig) -> tuple[float, float]:
    model.train()
    total_loss, total_right, total = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_for(device, cfg):
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss. The run has not been marked complete.")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        bs = batch_y.size(0)
        total_loss += float(loss.item()) * bs
        total_right += int((logits.argmax(dim=1) == batch_y).sum().item())
        total += bs
    return total_loss / total, total_right / total


@torch.inference_mode()
def epoch_validate(model: nn.Module, loader: DataLoader, device: torch.device,
                   cfg: TrainConfig) -> tuple[float, float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses, correct, total = 0.0, 0, 0
    truths, preds = [], []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        with autocast_for(device, cfg):
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
        bs = batch_y.size(0)
        losses += float(loss.item()) * bs
        prediction = logits.argmax(dim=1)
        correct += int((prediction == batch_y).sum().item())
        total += bs
        truths.extend(batch_y.cpu().tolist())
        preds.extend(prediction.cpu().tolist())
    return losses / total, correct / total, float(f1_score(truths, preds, average="macro", labels=[0,1,2,3], zero_division=0))


def run_dir(root: Path, name: str, seed: int) -> Path:
    return root / "runs" / model_slug(name) / f"seed_{seed}"


def is_complete(folder: Path, digest: str) -> bool:
    status_path = folder / "complete.json"
    best_path = folder / "best_model.pt"
    if not (status_path.is_file() and best_path.is_file()):
        return False
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("experiment_digest") != digest:
        raise RuntimeError(f"Completed run uses an incompatible experiment lock: {folder}")
    return bool(status.get("completed") is True)


def run_one(cfg: TrainConfig, manifest: pd.DataFrame, paths: dict,
            run_root: Path, digest: str, name: str, seed: int) -> dict:
    folder = run_dir(run_root, name, seed)
    if is_complete(folder, digest):
        status = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
        print(f"SKIP completed run: {name} | seed {seed}")
        return status
    folder.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*73)
    print(f"START/RESUME: {name} | training seed {seed}")
    print("="*73)
    device = device_for_training(cfg)
    train_df = sorted_partition(manifest, "train")
    val_df = sorted_partition(manifest, "validation")
    train_ds = FundusDataset(train_df, paths["train"], train_transforms(cfg))
    val_ds = FundusDataset(val_df, paths["validation"], eval_transforms(cfg))
    val_loader = create_loader(val_ds, cfg.eval_batch_size, shuffle=False,
                               seed=seed+991, num_workers=cfg.num_workers)

    seed_everything(seed)
    last_path = folder / "last_resume.pt"
    best_path = folder / "best_model.pt"
    # An interrupted run already has full weights in its own checkpoint.
    # Avoid unnecessary ImageNet re-download before loading that checkpoint.
    model = build_model(name, pretrained=not last_path.is_file(),
                        dropout=cfg.dropout, hidden=cfg.gate_hidden_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = create_scaler(device, cfg)
    params = parameter_count(model)
    start_epoch = 1
    best_loss = math.inf
    best_epoch = None
    epochs_without_improvement = 0
    history = []
    if last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state.get("experiment_digest") != digest or state.get("model_name") != name or int(state.get("training_seed", -1)) != seed:
            raise RuntimeError("Resume checkpoint does not match the locked experiment, model, and seed.")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        optimizer_to(optimizer, device)
        scaler.load_state_dict(state["scaler_state"])
        start_epoch = int(state["epoch_completed"]) + 1
        best_loss = float(state["best_validation_loss"])
        best_epoch = state["best_epoch"]
        epochs_without_improvement = int(state["epochs_without_improvement"])
        history = state.get("history", [])
        rng_restore(state.get("rng_state"))
        print(f"Resumed after completed epoch {start_epoch-1}; best epoch {best_epoch}")
    else:
        print("Starting from ImageNet backbone weights with newly initialized heads/gates.")

    try:
        for epoch in range(start_epoch, cfg.max_epochs+1):
            if epochs_without_improvement >= cfg.patience:
                break
            start_time = time.perf_counter()
            train_loader = create_loader(train_ds, cfg.batch_size, shuffle=True,
                                         seed=seed, num_workers=cfg.num_workers, epoch=epoch)
            train_loss, train_accuracy = epoch_train(model, train_loader, optimizer, scaler, device, cfg)
            val_loss, val_acc, val_f1 = epoch_validate(model, val_loader, device, cfg)
            if not math.isfinite(val_loss):
                raise FloatingPointError("Non-finite validation loss; cannot select checkpoint.")
            improved = val_loss < best_loss - 1e-12
            if improved:
                best_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                # Only the validation loss determines the checkpoint.
                atomic_torch_save(best_path, {
                    "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "model_name": name,
                    "training_seed": seed,
                    "epoch": epoch,
                    "validation_loss": val_loss,
                    "parameters": params,
                    "experiment_digest": digest,
                    "saved_at_utc": utc_now(),
                })
            else:
                epochs_without_improvement += 1
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc,
                "validation_macro_f1": val_f1,
                "is_new_best": improved,
                "epoch_seconds": time.perf_counter() - start_time,
            })
            # This atomic resume checkpoint is saved after EVERY full epoch.
            atomic_torch_save(last_path, {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "epoch_completed": epoch,
                "best_validation_loss": best_loss,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "rng_state": rng_capture(),
                "model_name": name,
                "training_seed": seed,
                "experiment_digest": digest,
                "saved_at_utc": utc_now(),
            })
            atomic_csv(folder / "training_history.csv", pd.DataFrame(history))
            print(f"epoch {epoch:02d} | train {train_loss:.4f}/{train_accuracy:.4%} | "
                  f"val {val_loss:.4f}/{val_acc:.4%} | macro-F1 {val_f1:.4%} | "
                  f"best {best_epoch} | patience {epochs_without_improvement}/{cfg.patience}")
        if best_epoch is None or not best_path.is_file():
            raise RuntimeError("No valid checkpoint selected. Run is not complete.")
        status = {
            "completed": True,
            "model": name,
            "seed": seed,
            "epochs_completed": int(history[-1]["epoch"]),
            "best_epoch": int(best_epoch),
            "best_validation_loss": float(best_loss),
            "parameters": int(params),
            "experiment_digest": digest,
            "best_checkpoint": str(best_path),
            "completed_at_utc": utc_now(),
            "test_evaluated": False,
        }
        atomic_json(folder / "complete.json", status)
        print(f"COMPLETE: {name} seed {seed}; selected epoch {best_epoch}")
        return status
    finally:
        del model, optimizer, scaler, train_ds, val_ds, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def plan_status(cfg: TrainConfig, digest: str) -> pd.DataFrame:
    root = Path(cfg.run_root)
    rows = []
    for model in cfg.model_names:
        for seed in cfg.training_seeds:
            folder = run_dir(root, model, seed)
            done = is_complete(folder, digest)
            rows.append({"model": model, "training_seed": seed,
                         "status": "complete" if done else "pending_or_interrupted",
                         "best_checkpoint": str(folder / "best_model.pt") if done else ""})
    return pd.DataFrame(rows)


def run_training_plan(cfg: TrainConfig, max_new_runs: int | None = None) -> pd.DataFrame:
    """Resume old runs and perform up to max_new_runs new (or partial) runs."""
    if max_new_runs is None:
        max_new_runs = cfg.max_new_runs_per_session
    if max_new_runs < 1:
        raise ValueError("max_new_runs must be >= 1")
    device_for_training(cfg)
    manifest, manifest_sha = verify_manifest(cfg, include_test_files=False)
    root, digest = init_experiment(cfg, manifest_sha)
    counts = audit_parameter_counts(cfg)
    atomic_csv(root / "architecture_parameter_audit.csv", counts)
    print("\nModel parameter consistency check:\n", counts.to_string(index=False))
    work = [(name, seed) for name in cfg.model_names for seed in cfg.training_seeds]
    remaining = [(name, seed) for name, seed in work if not is_complete(run_dir(root, name, seed), digest)]
    print(f"Completed: {len(work)-len(remaining)} / {len(work)}; remaining: {len(remaining)}")
    if not remaining:
        summary = plan_status(cfg, digest)
        atomic_csv(root / "training_run_plan_status.csv", summary)
        print("ALL 15 RUNS COMPLETE. The final test may now be unlocked in the separate evaluation cell.")
        return summary
    selected = remaining[:max_new_runs]
    print("Runs scheduled in this session:", selected)
    paths = prepare_image_paths(cfg, manifest, splits=("train", "validation"))
    for name, seed in selected:
        run_one(cfg, manifest, paths, root, digest, name, seed)
        atomic_csv(root / "training_run_plan_status.csv", plan_status(cfg, digest))
    summary = plan_status(cfg, digest)
    print("\nTraining status:\n", summary.to_string(index=False))
    if (summary["status"] == "complete").all():
        print("\nALL 15 RUNS COMPLETE. Test evaluation is now eligible.")
    else:
        print("\nRe-run this cell in another Colab session to continue remaining runs.")
    return summary


# -----------------------------------------------------------------------------
# Final test, physically and procedurally separated from checkpoint selection.
# -----------------------------------------------------------------------------
def _metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, labels=[0,1,2,3], average="macro", zero_division=0))
    prec = float(precision_score(y_true, y_pred, labels=[0,1,2,3], average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, labels=[0,1,2,3], average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2,3])
    sps = []
    for i in range(4):
        tp = int(cm[i,i])
        fn = int(cm[i,:].sum()-tp)
        fp = int(cm[:,i].sum()-tp)
        tn = int(cm.sum() - tp - fn - fp)
        sps.append(tn/(tn+fp) if tn+fp>0 else np.nan)
    try:
        aps = [average_precision_score((y_true==i).astype(int), probs[:,i]) for i in range(4)]
        auprc = float(np.mean(aps))
    except ValueError:
        auprc = float("nan")
    return {"accuracy": acc, "macro_f1": f1, "macro_precision": prec,
            "macro_recall": rec, "macro_specificity": float(np.mean(sps)),
            "macro_auprc": auprc, "n_test": int(len(y_true))}


@torch.inference_mode()
def predict_probabilities(model, loader, device, cfg: TrainConfig):
    model.eval()
    probs, targets = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with autocast_for(device, cfg):
            logits = model(images)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        targets.append(labels.numpy())
    all_probs = np.concatenate(probs)
    all_targets = np.concatenate(targets)
    return all_targets, all_probs


def holm_adjust(pvals: list[float]) -> list[float]:
    raw = np.asarray(pvals, dtype=float)
    n = raw.size
    ix = np.argsort(raw)
    sorted_adj = np.maximum.accumulate(raw[ix] * (n - np.arange(n)))
    out = np.empty(n, dtype=float)
    out[ix] = np.clip(sorted_adj, 0, 1)
    return out.tolist()


def paired_comparison_metrics(predictions: dict, labels: np.ndarray, iterations: int, seed: int):
    """Three-seed/class-stratified paired bootstrap, contrasts versus AttnFusion.

    Resamples observed seeds (n=3) and images within class. With only three
    seeds, it does NOT identify the full random-training distribution.
    """
    rng = np.random.default_rng(seed)
    result = []
    cls_idx = [np.flatnonzero(labels == i) for i in range(4)]
    if any(len(ii)==0 for ii in cls_idx):
        raise ValueError("Bootstrap requires each of the four classes to be present.")
    seeds = SEEDS
    for name in MODELS:
        if name == "AttnFusion-AMD":
            continue
        for metric in ("accuracy", "macro_f1"):
            values = []
            for s in seeds:
                prop = predictions[("AttnFusion-AMD", s)]
                comp = predictions[(name, s)]
                values.append(_metrics(labels, prop, np.eye(4)[prop])[metric] -
                              _metrics(labels, comp, np.eye(4)[comp])[metric])
            point = float(np.mean(values))
            samples = np.empty(iterations, dtype=float)
            for it in range(iterations):
                sampled_seeds = rng.integers(0, 3, size=3)
                deltas = []
                for seed_index in sampled_seeds:
                    ss = seeds[seed_index]
                    index = np.concatenate([rng.choice(ii, size=len(ii), replace=True) for ii in cls_idx])
                    target = labels[index]
                    p = predictions[("AttnFusion-AMD", ss)][index]
                    q = predictions[(name, ss)][index]
                    if metric == "accuracy":
                        deltas.append(float(np.mean(target == p) - np.mean(target == q)))
                    else:
                        deltas.append(float(f1_score(target, p, average="macro", labels=[0,1,2,3], zero_division=0)
                                            - f1_score(target, q, average="macro", labels=[0,1,2,3], zero_division=0)))
                samples[it] = np.mean(deltas)
            ci_low, ci_high = np.percentile(samples, [2.5, 97.5])
            # Avoid reporting an impossible exact zero from finite Monte Carlo draws.
            p_low = (int(np.count_nonzero(samples <= 0)) + 1) / (iterations + 1)
            p_high = (int(np.count_nonzero(samples >= 0)) + 1) / (iterations + 1)
            p_raw = min(1.0, 2.0 * min(p_low, p_high))
            result.append({"comparator": name, "metric": metric,
                           "delta_pp": point * 100, "ci_low_pp": ci_low * 100,
                           "ci_high_pp": ci_high * 100,
                           "bootstrap_two_sided_p_raw": p_raw,
                           "seed_count": 3, "bootstrap_iterations": iterations})
    # Holm within each metric family across the four comparisons.
    for metric in ("accuracy", "macro_f1"):
        positions = [i for i, row in enumerate(result) if row["metric"] == metric]
        adjusted = holm_adjust([result[i]["bootstrap_two_sided_p_raw"] for i in positions])
        for i, p in zip(positions, adjusted):
            result[i]["bootstrap_holm_p"] = p
    return pd.DataFrame(result)


def mcnemar_table(predictions: dict, labels: np.ndarray) -> pd.DataFrame:
    rows=[]
    for comp in MODELS:
        if comp == "AttnFusion-AMD":
            continue
        for seed in SEEDS:
            a = predictions[("AttnFusion-AMD", seed)] == labels
            b = predictions[(comp, seed)] == labels
            b01 = int(np.logical_and(a, ~b).sum())
            b10 = int(np.logical_and(~a, b).sum())
            discordant = b01+b10
            p = float(binomtest(b01, discordant, 0.5).pvalue) if discordant else 1.0
            rows.append({"comparator": comp, "seed": seed,
                         "attnfusion_correct_comp_wrong": b01,
                         "attnfusion_wrong_comp_correct": b10,
                         "raw_p": p, "accuracy_delta_pp": float((a.mean()-b.mean())*100),
                         "discordant_pairs": discordant})
    df=pd.DataFrame(rows)
    df["holm_adjusted_p_12_tests"] = holm_adjust(df["raw_p"].tolist())
    return df


def final_test_evaluation(cfg: TrainConfig, explicitly_unlock: bool = False,
                          rerun_if_exists: bool = False) -> dict:
    if not explicitly_unlock:
        raise RuntimeError("Test evaluation is locked. Set explicitly_unlock=True only after 15 runs have completed.")
    root = Path(cfg.run_root)
    final_dir = root / "FINAL_HELD_OUT_TEST"
    marker = final_dir / "FINAL_TEST_COMPLETE.json"
    if marker.is_file() and not rerun_if_exists:
        print("Final test has already been evaluated. Returning existing report without recomputing.")
        return json.loads(marker.read_text(encoding="utf-8"))
    # Do not inspect test-image files before the entire run plan is complete.
    manifest, sha = verify_manifest(cfg, include_test_files=False)
    root, digest = init_experiment(cfg, sha)
    status = plan_status(cfg, digest)
    incomplete = status[status["status"] != "complete"]
    if not incomplete.empty:
        raise RuntimeError(f"Final test locked until all 15 runs are complete. Remaining: {incomplete[['model','training_seed']].to_dict('records')}")
    manifest, sha = verify_manifest(cfg, include_test_files=True)
    device = device_for_training(cfg)
    test_df = sorted_partition(manifest, "test")
    test_paths = [Path(cfg.split_root)/"split_images"/rel for rel in test_df["split_relative_path"]]
    test_ds = FundusDataset(test_df, test_paths, eval_transforms(cfg))
    test_loader = create_loader(test_ds, cfg.eval_batch_size, shuffle=False,
                                seed=cfg.inference_metrics_seed, num_workers=cfg.num_workers)
    all_preds: dict[tuple[str,int], np.ndarray] = {}
    per_run = []
    temp_pred_frames = []
    for name in cfg.model_names:
        for seed in cfg.training_seeds:
            path = run_dir(root, name, seed) / "best_model.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if checkpoint.get("experiment_digest") != digest:
                raise RuntimeError(f"Incompatible selected checkpoint: {path}")
            model = build_model(name, pretrained=False, dropout=cfg.dropout,
                                hidden=cfg.gate_hidden_channels).to(device)
            model.load_state_dict(checkpoint["model_state"], strict=True)
            true, probs = predict_probabilities(model, test_loader, device, cfg)
            yhat = probs.argmax(axis=1).astype(int)
            expected = test_df["class_index"].to_numpy(dtype=int)
            if not np.array_equal(true, expected):
                raise RuntimeError(f"Test label order mismatch for {name}, seed {seed}.")
            met = _metrics(true, yhat, probs)
            per_run.append({"model":name,"seed":seed,**met,"checkpoint_epoch":int(checkpoint["epoch"])})
            all_preds[(name,seed)] = yhat
            pred_df = pd.DataFrame({
                "sample_id": test_df["sample_id"],
                "split_relative_path": test_df["split_relative_path"],
                "true_class_index": true,
                "true_class": [LABELS[i] for i in true],
                "predicted_class_index": yhat,
                "predicted_class": [LABELS[i] for i in yhat],
                "model": name, "seed": seed,
            })
            for i,cls in enumerate(LABELS):
                pred_df[f"prob_{cls}"] = probs[:,i]
            temp_pred_frames.append(pred_df)
            cm = confusion_matrix(true, yhat, labels=[0,1,2,3])
            final_dir.mkdir(parents=True, exist_ok=True)
            atomic_csv(final_dir / f"confusion_{model_slug(name)}_seed_{seed}.csv",
                       pd.DataFrame(cm, index=LABELS, columns=LABELS).rename_axis("true_class").reset_index())
            print(f"TEST: {name:23} seed {seed}: acc={met['accuracy']*100:.2f}% "
                  f"F1={met['macro_f1']*100:.2f}%")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    all_df = pd.DataFrame(per_run)
    summary=[]
    metrics = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "macro_specificity", "macro_auprc")
    for name, part in all_df.groupby("model", sort=False):
        record={"model": name, "seeds":len(part),"n_test":int(part.iloc[0]["n_test"])}
        for m in metrics:
            record[f"{m}_mean_pct"]=float(part[m].mean()*100)
            record[f"{m}_sd_pct"]=float(part[m].std(ddof=1)*100)
        summary.append(record)
    final_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(final_dir / "per_seed_test_metrics.csv", all_df)
    atomic_csv(final_dir / "three_seed_test_summary.csv", pd.DataFrame(summary))
    atomic_csv(final_dir / "test_predictions_all_models.csv", pd.concat(temp_pred_frames, ignore_index=True))
    labels = test_df["class_index"].to_numpy(dtype=int)
    atomic_csv(final_dir / "exact_mcnemar_12_tests_holm.csv", mcnemar_table(all_preds, labels))
    atomic_csv(final_dir / "hierarchical_paired_bootstrap.csv",
               paired_comparison_metrics(all_preds, labels, iterations=cfg.bootstrap_iterations,
                                         seed=cfg.inference_metrics_seed))
    info = {
        "status": "FINAL_TEST_COMPLETE",
        "completed_at_utc": utc_now(),
        "experiment_digest": digest,
        "manifest_sha256": sha,
        "test_size": int(len(test_df)),
        "models_evaluated":len(per_run),
        "results_folder":str(final_dir),
        "interpretation":"internal held-out image-level test; test not used for checkpoint choice; not external clinical validation",
        "caveat":"original full dataset was previously used during architectural development; patient overlap not audited",
    }
    atomic_json(marker, info)
    print("\nFINAL HELD-OUT TEST COMPLETE:\n", pd.DataFrame(summary).to_string(index=False))
    return info
