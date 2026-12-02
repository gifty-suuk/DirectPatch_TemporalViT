# ============================================================
# 0. COLAB INSTALLATION
# ============================================================
import importlib.util
import os
import sys
import subprocess

REQUIRED = {"torchgeo": "torchgeo", "timm": "timm", "pandas": "pandas", "matplotlib": "matplotlib"}
missing = [pkg for pkg, mod in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

# ============================================================
# 1. IMPORTS
# ============================================================
import copy
import gc
import glob
import json
import math
import random
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

import matplotlib.pyplot as plt

try:
    from timm.layers import DropPath
except Exception:
    from timm.models.layers import DropPath

# ============================================================
# 2. GOOGLE DRIVE + CONFIGURATION
# ============================================================
try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception as exc:
    print("Google Drive mount skipped:", exc)


@dataclass
class Config:
    # Data
    dataset_root: str = "/content/skippd_data"
    cache_dir: str = "/content/skippd_direct_patch_cache"
    image_size: int = 64
    sequence_length: int = 8
    patch_size: int = 8                 # 8x8 patches -> 64 tokens/frame
    max_raw_samples: Optional[int] = 30000
    cache_progress_interval: int = 5000
    max_allowed_gap_minutes: float = 2.5

    # Chronological split
    train_fraction_days: float = 0.70
    val_fraction_days: float = 0.15
    purge_days_between_splits: int = 1

    # Training (same protocol used in the TemporalViT work)
    batch_size: int = 16
    epochs: int = 100
    early_stop_patience: int = 70
    warmup_epochs: int = 3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    num_workers: int = 2
    use_amp: bool = False
    lr_cnn: float = 1e-4
    lr_transformer: float = 3e-4

    # Direct-patch model
    embed_dim: int = 128
    depth: int = 4
    heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.10
    drop_path_max: float = 0.10
    lstm_hidden: int = 128

    # Experiments
    seeds: Tuple[int, ...] = (42, 52, 62)
    horizons_minutes: Tuple[int, ...] = (10, 15, 20)
    main_horizon_minutes: int = 10
    run_main_benchmark: bool = True
    run_multi_horizon: bool = True
    run_ablations: bool = True
    force_retrain: bool = False
    continue_on_error: bool = True

    # Models for multi-horizon comparison
    multi_horizon_models: Tuple[str, ...] = (
        "persistence",
        "image_only_cnn_lstm",
        "multimodal_cnn_lstm",
        "direct_patch_temporalvit",
    )

    # Drive output
    project_folder_name: str = "DirectPatch_TemporalViT_PV"
    run_folder_name: str = "Seeded_10_15_20min_DirectPatch_v1_RGB"
    figure_folder_name: str = "publication_figures"
    figure_dpi: int = 350

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


CFG = Config()
DRIVE_ROOT = Path("/content/drive/MyDrive")
RUN_ROOT = DRIVE_ROOT / CFG.project_folder_name / CFG.run_folder_name
FIGURE_DIR = RUN_ROOT / CFG.figure_folder_name
CHECKPOINT_DIR = RUN_ROOT / "checkpoints"
TABLE_DIR = RUN_ROOT / "tables"
PREDICTION_DIR = RUN_ROOT / "predictions"
HISTORY_DIR = RUN_ROOT / "histories"
LOG_DIR = RUN_ROOT / "logs"
CACHE_DIR = Path(CFG.cache_dir)
for d in (RUN_ROOT, FIGURE_DIR, CHECKPOINT_DIR, TABLE_DIR, PREDICTION_DIR, HISTORY_DIR, LOG_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
with open(RUN_ROOT / "config.json", "w", encoding="utf-8") as f:
    json.dump(asdict(CFG), f, indent=2, default=str)

print("Device:", CFG.device)
print("Outputs:", RUN_ROOT)
print("Figures:", FIGURE_DIR)

# ============================================================
# 3. REPRODUCIBILITY + UTILITIES
# ============================================================
def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def seed_worker(_: int) -> None:
    s = torch.initial_seed() % (2**32)
    np.random.seed(s)
    random.seed(s)


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json(obj: Any, path: Path) -> None:
    def convert(x: Any) -> Any:
        if isinstance(x, dict): return {str(k): convert(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [convert(v) for v in x]
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(convert(obj), f, indent=2)


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kwargs = {"dpi": CFG.figure_dpi} if ext == "png" else {}
        fig.savefig(FIGURE_DIR / f"{name}.{ext}", bbox_inches="tight", **kwargs)
    plt.show()
    plt.close(fig)


plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linestyle": "--",
    "legend.frameon": False,
})

# ============================================================
# 4. LOAD SKIPP'D + BUILD A COMPACT CACHE
# ============================================================
from torchgeo.datasets import SKIPPD

print("Loading SKIPP'D...")
raw_dataset = SKIPPD(root=CFG.dataset_root, download=True, checksum=False)
print(raw_dataset)
print("Raw records:", len(raw_dataset))


def locate_times_file(root: str) -> Path:
    candidates = [Path(p) for p in glob.glob(os.path.join(root, "**", "times_*.npy"), recursive=True)]
    candidates += [Path(p) for p in glob.glob(os.path.join(root, "**", "*time*.npy"), recursive=True)]
    candidates = [p for p in candidates if p.exists()]
    if not candidates:
        raise FileNotFoundError("Could not find the SKIPP'D timestamp .npy file under " + root)
    return candidates[0]


TIMES_FILE = locate_times_file(CFG.dataset_root)
ALL_TIMES = pd.to_datetime(np.load(TIMES_FILE, allow_pickle=True)).to_numpy(dtype="datetime64[ns]")
print("Timestamp file:", TIMES_FILE)

resize_rgb = T.Compose([
    T.Resize((CFG.image_size, CFG.image_size)),
    T.PILToTensor(),
])


def find_image(sample: Dict[str, Any]) -> Any:
    for key in ("image", "sky_image", "sky", "img", "rgb", "input"):
        if key in sample:
            v = sample[key]
            if isinstance(v, Image.Image) or (torch.is_tensor(v) and v.ndim in (2, 3)):
                return v
    for v in sample.values():
        if isinstance(v, Image.Image) or (torch.is_tensor(v) and v.ndim in (2, 3)):
            return v
    raise KeyError(f"No image field found. Keys={list(sample.keys())}")


def find_power(sample: Dict[str, Any]) -> float:
    for key in ("power", "pv_power", "ac_power", "dc_power", "Power", "power_ac", "power_dc", "output_power", "target", "label", "y"):
        if key in sample:
            v = sample[key]
            if torch.is_tensor(v): return float(v.detach().cpu().reshape(-1)[0])
            if isinstance(v, (int, float, np.number)): return float(v)
    excluded = ("time", "date", "index", "id", "lat", "lon")
    for k, v in sample.items():
        if any(e in k.lower() for e in excluded):
            continue
        if isinstance(v, (int, float, np.number)): return float(v)
        if torch.is_tensor(v) and v.numel() == 1: return float(v.item())
    raise KeyError(f"No PV-power scalar found. Keys={list(sample.keys())}")


def image_to_uint8(x: Any) -> torch.Tensor:
    if torch.is_tensor(x):
        x = x.detach().cpu()
        if x.ndim == 2: x = x.unsqueeze(0)
        if x.shape[0] not in (1, 3): x = x.permute(2, 0, 1)
        if x.is_floating_point() and x.max().item() > 1.0:
            x = x.round().clamp(0, 255).to(torch.uint8)
        x = T.ToPILImage()(x)
    if not isinstance(x, Image.Image):
        raise TypeError(type(x))
    return resize_rgb(x.convert("RGB")).to(torch.uint8)


cache_tag = f"n{CFG.max_raw_samples or 'all'}_s{CFG.image_size}_rgb"
IMAGE_CACHE = CACHE_DIR / f"images_{cache_tag}.pt"
POWER_CACHE = CACHE_DIR / f"powers_{cache_tag}.pt"
TIME_CACHE = CACHE_DIR / f"times_{cache_tag}.npy"


def load_or_build_cache() -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    if IMAGE_CACHE.exists() and POWER_CACHE.exists() and TIME_CACHE.exists():
        print("Loading cached images and power values...")
        return torch.load(IMAGE_CACHE, map_location="cpu"), torch.load(POWER_CACHE, map_location="cpu"), np.load(TIME_CACHE)

    n = min(len(raw_dataset), len(ALL_TIMES))
    if CFG.max_raw_samples is not None:
        n = min(n, CFG.max_raw_samples)
    imgs, powers = [], []
    start = time.time()
    for i in range(n):
        sample = raw_dataset[i]
        imgs.append(image_to_uint8(find_image(sample)))
        powers.append(find_power(sample))
        if (i + 1) % CFG.cache_progress_interval == 0 or i + 1 == n:
            print(f"Cached {i+1:,}/{n:,} records ({time.time()-start:.1f}s)")
    images = torch.stack(imgs)
    power = torch.tensor(powers, dtype=torch.float32)
    times = ALL_TIMES[:n]
    torch.save(images, IMAGE_CACHE)
    torch.save(power, POWER_CACHE)
    np.save(TIME_CACHE, times)
    return images, power, times


CACHED_IMAGES, CACHED_POWER, CACHED_TIMES = load_or_build_cache()
print("Cache:", CACHED_IMAGES.shape, CACHED_POWER.shape, CACHED_TIMES.shape)

# ============================================================
# 5. LEAKAGE-RESISTANT SEQUENCES AND DAY SPLITS
# ============================================================
def nearest_index_at_or_after(times_ns: np.ndarray, desired: np.datetime64) -> Optional[int]:
    j = int(np.searchsorted(times_ns, desired, side="left"))
    return j if j < len(times_ns) else None


def make_sequence_records(horizon_minutes: int) -> pd.DataFrame:
    times = CACHED_TIMES.astype("datetime64[ns]")
    ts = pd.to_datetime(times)
    records: List[Dict[str, Any]] = []
    seq = CFG.sequence_length
    max_gap_ns = int(CFG.max_allowed_gap_minutes * 60 * 1e9)
    tolerance_ns = int(0.51 * 60 * 1e9)  # nearest target within ±31 seconds

    for end in range(seq - 1, len(times)):
        start = end - seq + 1
        window = times[start:end + 1]
        if pd.Timestamp(window[0]).date() != pd.Timestamp(window[-1]).date():
            continue
        gaps = np.diff(window.astype("int64"))
        if len(gaps) and np.max(gaps) > max_gap_ns:
            continue
        desired = times[end] + np.timedelta64(horizon_minutes, "m")
        target = nearest_index_at_or_after(times, desired)
        if target is None:
            continue
        if abs(int(times[target].astype("int64") - desired.astype("int64"))) > tolerance_ns:
            continue
        if pd.Timestamp(times[target]).date() != pd.Timestamp(times[end]).date():
            continue
        records.append({
            "start": start, "end": end, "target": target,
            "input_time": pd.Timestamp(times[end]),
            "target_time": pd.Timestamp(times[target]),
            "day": pd.Timestamp(times[end]).normalize(),
        })
    frame = pd.DataFrame(records)
    if frame.empty:
        raise RuntimeError(f"No valid sequences for {horizon_minutes} minutes.")
    return frame


def chronological_day_split(records: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    days = np.array(sorted(records["day"].unique()))
    if len(days) < 10:
        raise RuntimeError("Too few distinct days for train/validation/test splitting.")
    n_train = max(1, int(len(days) * CFG.train_fraction_days))
    n_val = max(1, int(len(days) * CFG.val_fraction_days))
    purge = CFG.purge_days_between_splits
    train_days = days[:n_train]
    val_start = min(len(days), n_train + purge)
    val_days = days[val_start:val_start + n_val]
    test_start = min(len(days), val_start + n_val + purge)
    test_days = days[test_start:]
    if not len(val_days) or not len(test_days):
        raise RuntimeError("Split produced an empty validation/test set; reduce purge days or fractions.")
    return {
        "train": records[records.day.isin(train_days)].reset_index(drop=True),
        "val": records[records.day.isin(val_days)].reset_index(drop=True),
        "test": records[records.day.isin(test_days)].reset_index(drop=True),
    }


class PVSequenceDataset(Dataset):
    def __init__(self, records: pd.DataFrame, power_mean: float, power_std: float):
        self.records = records.reset_index(drop=True)
        self.power_mean = float(power_mean)
        self.power_std = max(float(power_std), 1e-6)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        r = self.records.iloc[index]
        ids = torch.arange(int(r.start), int(r.end) + 1)
        images = CACHED_IMAGES[ids].float().div(127.5).sub(1.0)  # [T,3,H,W]
        power_raw = CACHED_POWER[ids].float()
        target_raw = CACHED_POWER[int(r.target)].float()
        power = (power_raw - self.power_mean) / self.power_std
        target = (target_raw - self.power_mean) / self.power_std
        return {
            "images": images,
            "power": power,
            "target": target.unsqueeze(0),
            "target_raw": target_raw.unsqueeze(0),
            "last_power_raw": power_raw[-1].unsqueeze(0),
            "target_time_ns": torch.tensor(pd.Timestamp(r.target_time).value, dtype=torch.long),
        }


def build_loaders(horizon: int, seed: int) -> Tuple[Dict[str, DataLoader], Dict[str, Any]]:
    records = make_sequence_records(horizon)
    split = chronological_day_split(records)
    train_target_ids = split["train"]["target"].to_numpy(dtype=int)
    train_values = CACHED_POWER[torch.tensor(train_target_ids)].numpy()
    mean, std = float(train_values.mean()), float(train_values.std(ddof=0))
    datasets = {k: PVSequenceDataset(v, mean, std) for k, v in split.items()}
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=CFG.batch_size, shuffle=True,
                            num_workers=CFG.num_workers, pin_memory=True, worker_init_fn=seed_worker,
                            generator=generator, persistent_workers=CFG.num_workers > 0),
        "val": DataLoader(datasets["val"], batch_size=CFG.batch_size, shuffle=False,
                          num_workers=CFG.num_workers, pin_memory=True, worker_init_fn=seed_worker,
                          persistent_workers=CFG.num_workers > 0),
        "test": DataLoader(datasets["test"], batch_size=CFG.batch_size, shuffle=False,
                           num_workers=CFG.num_workers, pin_memory=True, worker_init_fn=seed_worker,
                           persistent_workers=CFG.num_workers > 0),
    }
    meta = {"mean": mean, "std": std, "sizes": {k: len(v) for k, v in datasets.items()}, "records": split}
    return loaders, meta

# ============================================================
# 6. CNN-LSTM BASELINES
# ============================================================
class SharedCNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.output_dim = 128 * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class ImageOnlyCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = SharedCNNEncoder()
        self.lstm = nn.LSTM(self.cnn.output_dim, CFG.lstm_hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(CFG.lstm_hidden, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, images: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
        del power
        b, t, c, h, w = images.shape
        z = self.cnn(images.reshape(b*t, c, h, w)).reshape(b, t, -1)
        _, (hidden, _) = self.lstm(z)
        return self.head(hidden[-1])


class MultimodalCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = SharedCNNEncoder()
        self.lstm = nn.LSTM(self.cnn.output_dim, CFG.lstm_hidden, batch_first=True)
        self.power_encoder = nn.Sequential(nn.Linear(CFG.sequence_length, 64), nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(CFG.lstm_hidden + 64, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, images: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = images.shape
        z = self.cnn(images.reshape(b*t, c, h, w)).reshape(b, t, -1)
        _, (hidden, _) = self.lstm(z)
        return self.head(torch.cat([hidden[-1], self.power_encoder(power)], dim=-1))

# ============================================================
# 7. STANDARD DIRECT-PATCH TRANSFORMER BLOCKS
# ============================================================
class DirectPatchTransformerBlock(nn.Module):
    """Pre-normalized transformer encoder block with standard MHSA."""
    def __init__(
        self,
        dim: int,
        heads: int,
        ratio: float,
        dropout: float,
        drop_path: float,
        use_attention: bool = True,
        use_mlp: bool = True,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.use_mlp = use_mlp

        if use_attention:
            self.norm1 = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=dim,
                num_heads=heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        if use_mlp:
            hidden = int(dim * ratio)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
                nn.Dropout(dropout),
            )
            self.mlp_drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_attention:
            z = self.norm1(x)
            attn_out, _ = self.attn(z, z, z, need_weights=False)
            x = x + self.attn_drop_path(attn_out)

        if self.use_mlp:
            x = x + self.mlp_drop_path(self.mlp(self.norm2(x)))

        return x


# ============================================================
# 8. DIRECT-PATCH TEMPORALVIT REGRESSOR
# ============================================================
class DirectPatchTemporalViT(nn.Module):
    """
    Pure direct-patch TemporalViT.

    Each RGB sky image is divided directly into non-overlapping patches.
    No CNN or convolutional stem is used in the proposed model. Spatial and
    temporal positional embeddings are added before standard transformer
    encoding. Historical PV kW values are encoded separately and fused with
    the visual representation before the regression head.
    """
    def __init__(
        self,
        *,
        use_power: bool = True,
        use_spatial_pos: bool = True,
        use_temporal_pos: bool = True,
        use_cls_token: bool = True,
        use_attention: bool = True,
        use_mlp: bool = True,
        use_drop_path: bool = True,
    ):
        super().__init__()
        self.use_power = use_power
        self.use_spatial_pos = use_spatial_pos
        self.use_temporal_pos = use_temporal_pos
        self.use_cls_token = use_cls_token

        p = CFG.patch_size
        if CFG.image_size % p != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.gh = CFG.image_size // p
        self.gw = CFG.image_size // p
        self.num_patches = self.gh * self.gw
        self.total_patch_tokens = CFG.sequence_length * self.num_patches

        # This convolution is only a mathematically equivalent implementation
        # of non-overlapping linear patch projection; it is not a CNN stem.
        self.patch_embed = nn.Conv2d(
            3,
            CFG.embed_dim,
            kernel_size=p,
            stride=p,
            bias=True,
        )

        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, CFG.embed_dim))
            self.cls_pos = nn.Parameter(torch.zeros(1, 1, CFG.embed_dim))
        else:
            self.cls_token = None
            self.cls_pos = None

        self.spatial_pos = nn.Parameter(
            torch.zeros(1, 1, self.num_patches, CFG.embed_dim)
        )
        self.temporal_pos = nn.Parameter(
            torch.zeros(1, CFG.sequence_length, 1, CFG.embed_dim)
        )
        self.token_dropout = nn.Dropout(CFG.dropout)

        drop_rates = torch.linspace(
            0,
            CFG.drop_path_max if use_drop_path else 0.0,
            CFG.depth,
        ).tolist()

        self.blocks = nn.ModuleList([
            DirectPatchTransformerBlock(
                dim=CFG.embed_dim,
                heads=CFG.heads,
                ratio=CFG.mlp_ratio,
                dropout=CFG.dropout,
                drop_path=drop_rates[i],
                use_attention=use_attention,
                use_mlp=use_mlp,
            )
            for i in range(CFG.depth)
        ])
        self.norm = nn.LayerNorm(CFG.embed_dim)

        if use_power:
            self.power_encoder = nn.Sequential(
                nn.Linear(CFG.sequence_length, 128),
                nn.GELU(),
                nn.Dropout(CFG.dropout),
                nn.Linear(128, 128),
                nn.GELU(),
            )
            head_input = CFG.embed_dim + 128
        else:
            self.power_encoder = None
            head_input = CFG.embed_dim

        self.head = nn.Sequential(
            nn.Linear(head_input, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

        self.apply(self._init_weights)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.cls_pos, std=0.02)
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = images.shape
        if t != CFG.sequence_length:
            raise ValueError(
                f"Expected {CFG.sequence_length} frames, received {t}"
            )

        patches = self.patch_embed(images.reshape(b * t, c, h, w))
        patches = patches.flatten(2).transpose(1, 2)
        patches = patches.reshape(
            b, t, self.num_patches, CFG.embed_dim
        )

        if self.use_spatial_pos:
            patches = patches + self.spatial_pos
        if self.use_temporal_pos:
            patches = patches + self.temporal_pos

        tokens = patches.reshape(
            b, self.total_patch_tokens, CFG.embed_dim
        )

        if self.use_cls_token:
            cls = self.cls_token.expand(b, -1, -1) + self.cls_pos
            tokens = torch.cat([cls, tokens], dim=1)

        tokens = self.token_dropout(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)

        if self.use_cls_token:
            visual_feature = tokens[:, 0]
        else:
            visual_feature = tokens.mean(dim=1)

        if self.use_power:
            power_feature = self.power_encoder(power)
            fused = torch.cat([visual_feature, power_feature], dim=-1)
        else:
            fused = visual_feature

        return self.head(fused)


# ============================================================
# 9. MODEL FACTORY + DIRECT-PATCH ABLATIONS
# ============================================================
ABLATIONS: Dict[str, Dict[str, bool]] = {
    "full_model": {},
    "without_historical_power": {"use_power": False},
    "without_spatial_position": {"use_spatial_pos": False},
    "without_temporal_position": {"use_temporal_pos": False},
    "mean_pooling_without_cls": {"use_cls_token": False},
    "without_self_attention": {"use_attention": False},
    "without_mlp_sublayer": {"use_mlp": False},
    "without_drop_path": {"use_drop_path": False},
}


def make_model(name: str, ablation: Optional[str] = None) -> nn.Module:
    if name == "image_only_cnn_lstm":
        return ImageOnlyCNNLSTM()
    if name == "multimodal_cnn_lstm":
        return MultimodalCNNLSTM()
    if name == "direct_patch_temporalvit":
        kwargs = ABLATIONS.get(ablation or "full_model", {})
        return DirectPatchTemporalViT(**kwargs)
    raise KeyError(name)

# ============================================================
# 10. OPTIMIZATION, TRAINING, EVALUATION
# ============================================================
class WarmupCosine:
    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
        self.optimizer = optimizer
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(1, warmup_steps)
        self.step_num = 0
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self) -> None:
        self.step_num += 1
        if self.step_num <= self.warmup_steps:
            factor = self.step_num / self.warmup_steps
        else:
            progress = (self.step_num - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            factor = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        for lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = lr * factor


def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    e = p - y
    mae = float(np.mean(np.abs(e)))
    rmse = float(np.sqrt(np.mean(e**2)))
    denom = float(np.sum((y - y.mean())**2))
    r2 = float(1.0 - np.sum(e**2) / denom) if denom > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, mean: float, std: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, ps, times = [], [], []
    for batch in loader:
        images = batch["images"].to(CFG.device, non_blocking=True)
        power = batch["power"].to(CFG.device, non_blocking=True)
        out = model(images, power).squeeze(-1).cpu().numpy()
        pred_raw = out * std + mean
        ys.append(batch["target_raw"].squeeze(-1).numpy())
        ps.append(pred_raw)
        times.append(batch["target_time_ns"].numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(times)


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        images = batch["images"].to(CFG.device, non_blocking=True)
        power = batch["power"].to(CFG.device, non_blocking=True)
        target = batch["target"].to(CFG.device, non_blocking=True)
        loss = F.mse_loss(model(images, power), target)
        total += float(loss.item()) * images.size(0)
        n += images.size(0)
    return total / max(n, 1)


def train_one(name: str, horizon: int, seed: int, loaders: Dict[str, DataLoader], meta: Dict[str, Any],
              ablation: Optional[str] = None) -> Dict[str, Any]:
    tag = ablation or "standard"
    stem = f"{name}_h{horizon}_seed{seed}_{tag}"
    result_path = TABLE_DIR / f"{stem}.json"
    checkpoint_path = CHECKPOINT_DIR / f"{stem}.pt"
    prediction_path = PREDICTION_DIR / f"{stem}.csv"
    history_path = HISTORY_DIR / f"{stem}.csv"
    if result_path.exists() and checkpoint_path.exists() and not CFG.force_retrain:
        print("Skipping completed:", stem)
        with open(result_path, "r", encoding="utf-8") as f:
            return json.load(f)

    set_seed(seed)
    model = make_model(name, ablation).to(CFG.device)
    lr = CFG.lr_cnn if "cnn_lstm" in name else CFG.lr_transformer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=CFG.weight_decay)
    total_steps = CFG.epochs * len(loaders["train"])
    scheduler = WarmupCosine(optimizer, total_steps, CFG.warmup_epochs * len(loaders["train"]))

    history, best_loss, best_state, stale = [], float("inf"), None, 0
    train_start = time.time()
    for epoch in range(1, CFG.epochs + 1):
        model.train()
        epoch_start = time.time()
        total, n = 0.0, 0
        for batch in loaders["train"]:
            images = batch["images"].to(CFG.device, non_blocking=True)
            power = batch["power"].to(CFG.device, non_blocking=True)
            target = batch["target"].to(CFG.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(images, power)
            loss = F.mse_loss(output, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {stem}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG.gradient_clip_norm)
            optimizer.step()
            scheduler.step()
            total += float(loss.item()) * images.size(0)
            n += images.size(0)
        train_loss = total / max(n, 1)
        val_loss = evaluate_loss(model, loaders["val"])
        elapsed = time.time() - epoch_start
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": elapsed})
        print(f"{stem} | {epoch:03d}/{CFG.epochs} train={train_loss:.6f} val={val_loss:.6f} {elapsed:.1f}s")
        pd.DataFrame(history).to_csv(history_path, index=False)
        if val_loss < best_loss - 1e-10:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
            torch.save({"model": best_state, "epoch": epoch, "val_loss": best_loss, "config": asdict(CFG)}, checkpoint_path)
        else:
            stale += 1
            if stale >= CFG.early_stop_patience:
                print("Early stopping:", stem)
                break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was created")
    model.load_state_dict(best_state)
    y, p, times = predict(model, loaders["test"], meta["mean"], meta["std"])
    result = {
        "model": name, "ablation": ablation, "horizon": horizon, "seed": seed,
        **metrics(y, p), "best_val_loss": best_loss,
        "epochs_completed": len(history), "train_seconds": time.time() - train_start,
        "parameters": int(sum(v.numel() for v in model.parameters() if v.requires_grad)),
        "train_size": meta["sizes"]["train"], "val_size": meta["sizes"]["val"], "test_size": meta["sizes"]["test"],
    }
    pd.DataFrame({"target_time": pd.to_datetime(times), "actual_kw": y, "predicted_kw": p,
                  "residual_kw": p-y}).to_csv(prediction_path, index=False)
    save_json(result, result_path)
    del model
    cleanup()
    return result


def persistence_result(horizon: int, seed: int, loader: DataLoader) -> Dict[str, Any]:
    ys, ps, times = [], [], []
    for batch in loader:
        ys.append(batch["target_raw"].squeeze(-1).numpy())
        ps.append(batch["last_power_raw"].squeeze(-1).numpy())
        times.append(batch["target_time_ns"].numpy())
    y, p, t = np.concatenate(ys), np.concatenate(ps), np.concatenate(times)
    r = {"model": "persistence", "ablation": None, "horizon": horizon, "seed": seed, **metrics(y, p),
         "parameters": 0, "epochs_completed": 0, "train_seconds": 0.0, "test_size": len(y)}
    pd.DataFrame({"target_time": pd.to_datetime(t), "actual_kw": y, "predicted_kw": p,
                  "residual_kw": p-y}).to_csv(PREDICTION_DIR / f"persistence_h{horizon}_seed{seed}.csv", index=False)
    save_json(r, TABLE_DIR / f"persistence_h{horizon}_seed{seed}.json")
    return r

# ============================================================
# 11. EXPERIMENT ORCHESTRATION
# ============================================================
ALL_RESULTS: List[Dict[str, Any]] = []
loader_cache: Dict[Tuple[int, int], Tuple[Dict[str, DataLoader], Dict[str, Any]]] = {}


def get_data(h: int, seed: int):
    key = (h, seed)
    if key not in loader_cache:
        loader_cache[key] = build_loaders(h, seed)
        print(f"Horizon {h}, seed {seed}, sizes:", loader_cache[key][1]["sizes"])
    return loader_cache[key]


def safe_run(fn, description: str):
    try:
        return fn()
    except Exception as exc:
        print("FAILED:", description, "->", exc)
        with open(LOG_DIR / "failures.log", "a", encoding="utf-8") as f:
            f.write(f"\n[{pd.Timestamp.now()}] {description}\n{traceback.format_exc()}\n")
        if not CFG.continue_on_error:
            raise
        return None


if CFG.run_main_benchmark:
    h = CFG.main_horizon_minutes
    for seed in CFG.seeds:
        loaders, meta = get_data(h, seed)
        for model_name in ("persistence", "image_only_cnn_lstm", "multimodal_cnn_lstm", "direct_patch_temporalvit"):
            if model_name == "persistence":
                r = safe_run(lambda l=loaders, s=seed: persistence_result(h, s, l["test"]), f"persistence h{h} seed{seed}")
            else:
                r = safe_run(lambda m=model_name, l=loaders, me=meta, s=seed: train_one(m, h, s, l, me), f"{model_name} h{h} seed{seed}")
            if r: ALL_RESULTS.append(r)

if CFG.run_multi_horizon:
    for h in CFG.horizons_minutes:
        for seed in CFG.seeds:
            loaders, meta = get_data(h, seed)
            for model_name in CFG.multi_horizon_models:
                # The 10-minute standard runs may already exist and are safely resumed/skipped.
                if model_name == "persistence":
                    r = safe_run(lambda l=loaders, s=seed, hh=h: persistence_result(hh, s, l["test"]), f"persistence h{h} seed{seed}")
                else:
                    r = safe_run(lambda m=model_name, l=loaders, me=meta, s=seed, hh=h: train_one(m, hh, s, l, me), f"{model_name} h{h} seed{seed}")
                if r: ALL_RESULTS.append(r)

if CFG.run_ablations:
    h = CFG.main_horizon_minutes
    for ablation_name in ABLATIONS:
        for seed in CFG.seeds:
            loaders, meta = get_data(h, seed)
            r = safe_run(
                lambda a=ablation_name, l=loaders, me=meta, s=seed:
                    train_one("direct_patch_temporalvit", h, s, l, me, ablation=a),
                f"ablation {ablation_name} h{h} seed{seed}",
            )
            if r: ALL_RESULTS.append(r)

# Load all result JSON files to include resumed experiments.
loaded_results = []
for path in TABLE_DIR.glob("*.json"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            x = json.load(f)
        if "model" in x and "mae" in x:
            loaded_results.append(x)
    except Exception:
        pass
results_df = pd.DataFrame(loaded_results).drop_duplicates(subset=["model", "ablation", "horizon", "seed"], keep="last")
results_df.to_csv(TABLE_DIR / "all_seed_results.csv", index=False)
print(results_df.sort_values(["horizon", "model", "seed"]).to_string(index=False))

# ============================================================
# 12. SUMMARY TABLES + PUBLICATION FIGURES SAVED TO DRIVE
# ============================================================
def summarize(frame: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    valid = frame.dropna(subset=["mae", "rmse"])
    out = valid.groupby(list(group_cols), dropna=False).agg(
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_std=("r2", "std"),
        runs=("seed", "nunique"), parameters=("parameters", "max"),
    ).reset_index()
    return out


standard = results_df[results_df["ablation"].isna() | (results_df["ablation"] == "standard")].copy()
main_summary = summarize(standard[standard.horizon == CFG.main_horizon_minutes], ["model", "horizon"])
horizon_summary = summarize(standard[standard.horizon.isin(CFG.horizons_minutes)], ["model", "horizon"])
ablation_summary = summarize(results_df[(results_df.model == "direct_patch_temporalvit") & results_df.ablation.notna()], ["ablation", "horizon"])
main_summary.to_csv(TABLE_DIR / "main_10min_mean_std.csv", index=False)
horizon_summary.to_csv(TABLE_DIR / "multi_horizon_10_15_20_mean_std.csv", index=False)
ablation_summary.to_csv(TABLE_DIR / "ablation_10min_mean_std.csv", index=False)

LABELS = {
    "persistence": "Persistence",
    "image_only_cnn_lstm": "Image-only CNN-LSTM",
    "multimodal_cnn_lstm": "Multimodal CNN-LSTM",
    "direct_patch_temporalvit": "Direct-Patch TemporalViT",
}

# Main benchmark bar chart
if not main_summary.empty:
    plot = main_summary.sort_values("mae_mean")
    x = np.arange(len(plot)); width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.8))
    b1 = ax.bar(x-width/2, plot.mae_mean, width, yerr=plot.mae_std.fillna(0), label="MAE")
    b2 = ax.bar(x+width/2, plot.rmse_mean, width, yerr=plot.rmse_std.fillna(0), label="RMSE")
    ax.set_xticks(x, [LABELS.get(v, v) for v in plot.model], rotation=12, ha="right")
    ax.set_ylabel("Forecasting error (kW)")
    ax.set_title("10-minute PV forecasting performance (mean ± standard deviation)")
    ax.legend()
    ax.bar_label(b1, fmt="%.3f", padding=3); ax.bar_label(b2, fmt="%.3f", padding=3)
    save_figure(fig, "Figure_Main_10min_Model_Comparison")

# Multi-horizon curves
if not horizon_summary.empty:
    fig, ax = plt.subplots(figsize=(10, 6))
    for model, g in horizon_summary.groupby("model"):
        g = g.sort_values("horizon")
        ax.errorbar(g.horizon, g.mae_mean, yerr=g.mae_std.fillna(0), marker="o", capsize=4,
                    label=f"{LABELS.get(model, model)} MAE")
    ax.set_xticks(list(CFG.horizons_minutes))
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel("MAE (kW)")
    ax.set_title("Multi-horizon PV forecasting at 10, 15, and 20 minutes")
    ax.legend(ncol=2)
    save_figure(fig, "Figure_MultiHorizon_MAE_10_15_20")

    fig, ax = plt.subplots(figsize=(10, 6))
    for model, g in horizon_summary.groupby("model"):
        g = g.sort_values("horizon")
        ax.errorbar(g.horizon, g.rmse_mean, yerr=g.rmse_std.fillna(0), marker="s", capsize=4,
                    label=f"{LABELS.get(model, model)} RMSE")
    ax.set_xticks(list(CFG.horizons_minutes))
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel("RMSE (kW)")
    ax.set_title("Multi-horizon RMSE at 10, 15, and 20 minutes")
    ax.legend(ncol=2)
    save_figure(fig, "Figure_MultiHorizon_RMSE_10_15_20")

# Ablation chart
if not ablation_summary.empty:
    plot = ablation_summary.sort_values("mae_mean")
    x = np.arange(len(plot)); width = 0.36
    fig, ax = plt.subplots(figsize=(13, 6.2))
    b1 = ax.bar(x-width/2, plot.mae_mean, width, yerr=plot.mae_std.fillna(0), label="MAE")
    b2 = ax.bar(x+width/2, plot.rmse_mean, width, yerr=plot.rmse_std.fillna(0), label="RMSE")
    labels = [v.replace("_", " ").title() for v in plot.ablation]
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("Forecasting error (kW)")
    ax.set_title("Ablation study of Direct-Patch TemporalViT at 10 minutes")
    ax.legend()
    save_figure(fig, "Figure_Ablation_10min")

# Training curves from the three proposed-model seeds at 10 minutes
fig, ax = plt.subplots(figsize=(10, 6))
found = False
for seed in CFG.seeds:
    path = HISTORY_DIR / f"direct_patch_temporalvit_h{CFG.main_horizon_minutes}_seed{seed}_standard.csv"
    if path.exists():
        hist = pd.read_csv(path)
        ax.plot(hist.epoch, hist.val_loss, label=f"Validation, seed {seed}")
        found = True
if found:
    ax.set_xlabel("Epoch"); ax.set_ylabel("Standardized validation MSE")
    ax.set_title("Validation convergence of Direct-Patch TemporalViT")
    ax.legend(); save_figure(fig, "Figure_DirectPatch_Validation_Curves")
else:
    plt.close(fig)

print("\nCompleted. All outputs are stored in:", RUN_ROOT)
print("Publication figures are stored in:", FIGURE_DIR)
print("Summary tables:", TABLE_DIR)
