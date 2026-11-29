# -*- coding: utf-8 -*-
import os, glob
import numpy as np
from natsort import natsorted
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple, Sequence, Optional

SIDES = ["L", "R"]
P_PRESS = "Forces/pressure"
P_SHEAR = "Forces/shear_stress"


def _read_scalar(path: str) -> float:
    arr = np.load(path)
    if arr.size == 0:
        return 0.0
    return float(arr.mean())  # 将阵列取平均作为该帧的代表值


def _collect_state_paths(base_dir: str, state: int) -> Dict[str, List[str]]:
    d = {}
    for side in SIDES:
        for mod in [P_PRESS, P_SHEAR]:
            k = f"{side}_{mod.replace('/', os.sep)}"
            p = os.path.join(base_dir, k, str(state))
            if not os.path.isdir(p):
                return {}
            files = natsorted(glob.glob(os.path.join(p, "*.npy")))
            if not files:
                return {}
            d[k] = files
    # 对齐长度
    minlen = min(len(v) for v in d.values())
    for k in list(d.keys()):
        d[k] = d[k][:minlen]
    return d


class ForceWindowDataset(Dataset):
    """仅基于持续增压力与减剪力的滑窗数据集。
    返回 x.shape=(C,T) 其中 C=4=[L_p_inc, L_s_dec, R_p_inc, R_s_dec]。
    label 为类别索引(0..num_classes-1)与 onehot(用于多任务)。
    """
    def __init__(
        self,
        index_list: List[Dict],
        num_classes: int,
        feature_mode: str = "legacy4",
        feature_stats: Optional[Dict] = None,
        augmentation: Optional[Dict] = None,
    ):
        self.index_list = index_list
        self.num_classes = num_classes
        self.feature_mode = feature_mode
        self.feature_stats = feature_stats
        self.augmentation = augmentation if augmentation and augmentation.get("enabled", False) else None

    def __len__(self):
        return len(self.index_list)

    def __getitem__(self, idx):
        rec = self.index_list[idx]
        s = rec["state"]
        start, end = rec["range"]
        paths = rec["paths"]
        scalar_series = rec.get("scalar_series")
        # 读取窗口序列（标量序列）
        def seq(key):
            if scalar_series is not None:
                return scalar_series[key][start:end].astype(np.float32, copy=False)
            return np.array([_read_scalar(p) for p in paths[key][start:end]], dtype=np.float32)
        Lp = seq(f"L_{P_PRESS.replace('/', os.sep)}")
        Ls = seq(f"L_{P_SHEAR.replace('/', os.sep)}")
        Rp = seq(f"R_{P_PRESS.replace('/', os.sep)}")
        Rs = seq(f"R_{P_SHEAR.replace('/', os.sep)}")
        raw = np.stack([Lp, Ls, Rp, Rs], axis=0)
        if self.augmentation is not None:
            if self.feature_stats is None:
                raise ValueError("Raw-sensor augmentation requires training-only feature_stats")
            channel_scale = self.feature_stats["raw_std"][:, None]
            gain_std = float(self.augmentation.get("gain_std", 0.0))
            offset_std = float(self.augmentation.get("offset_std", 0.0))
            noise_std = float(self.augmentation.get("noise_std", 0.0))
            if gain_std > 0:
                raw = raw * np.random.normal(1.0, gain_std, size=(raw.shape[0], 1)).astype(np.float32)
            if offset_std > 0:
                raw = raw + np.random.normal(0.0, offset_std, size=(raw.shape[0], 1)).astype(np.float32) * channel_scale
            if noise_std > 0:
                raw = raw + np.random.normal(0.0, noise_std, size=raw.shape).astype(np.float32) * channel_scale
        if self.feature_mode == "rich16":
            if self.feature_stats is None:
                raise ValueError("rich16 requires training-only feature_stats")
            eps = 1e-6
            diff = np.diff(raw, axis=1, prepend=raw[:, :1])
            raw_train_z = (raw - self.feature_stats["raw_mean"][:, None]) / (self.feature_stats["raw_std"][:, None] + eps)
            diff_train_z = (diff - self.feature_stats["diff_mean"][:, None]) / (self.feature_stats["diff_std"][:, None] + eps)
            raw_window_z = (raw - raw.mean(axis=1, keepdims=True)) / (raw.std(axis=1, keepdims=True) + eps)
            diff_window_z = (diff - diff.mean(axis=1, keepdims=True)) / (diff.std(axis=1, keepdims=True) + eps)
            feats = np.concatenate([
                np.clip(raw_train_z, -8, 8),
                np.clip(raw_window_z, -8, 8),
                np.clip(diff_train_z, -8, 8),
                np.clip(diff_window_z, -8, 8),
            ], axis=0).astype(np.float32)
        elif self.feature_mode != "legacy4":
            raise ValueError(f"Unknown feature_mode: {self.feature_mode}")
        else:
            # Legacy one-sided derivatives retained for exact baseline reproduction.
            # 一阶差分：持续增压(>=0) 与 持续减剪(<=0)
            def inc(x):
                d = np.diff(x, prepend=x[0])
                return np.clip(d, 0, None)
            def dec(x):
                d = np.diff(x, prepend=x[0])
                return np.clip(-d, 0, None)
            feats = np.stack([inc(Lp), dec(Ls), inc(Rp), dec(Rs)], axis=0)
            eps = 1e-6
            mean = feats.mean(axis=1, keepdims=True)
            std = feats.std(axis=1, keepdims=True)
            feats = (feats - mean) / (std + eps)
        x = torch.tensor(feats, dtype=torch.float32)
        y = torch.tensor(s - 1, dtype=torch.long)
        y_multi = torch.zeros(self.num_classes, dtype=torch.float32)
        y_multi[s - 1] = 1.0
        return {"x": x, "y": y, "y_multi": y_multi}


def fit_rich_feature_stats(train_records: Sequence[Dict]) -> Dict[str, np.ndarray]:
    """Fit normalization from unique raw training segments only."""
    seen = set(); raw_parts = []; diff_parts = []
    for rec in train_records:
        key = (rec["group_id"], rec.get("segment"))
        if key in seen:
            continue
        seen.add(key)
        if rec.get("scalar_series") is None:
            raise ValueError("Cached scalar_series is required to fit rich features")
        start, end = rec.get("segment", (0, len(next(iter(rec["scalar_series"].values())))))
        keys = [f"L_Forces{os.sep}pressure", f"L_Forces{os.sep}shear_stress", f"R_Forces{os.sep}pressure", f"R_Forces{os.sep}shear_stress"]
        raw = np.stack([rec["scalar_series"][k][start:end] for k in keys], axis=0).astype(np.float64)
        raw_parts.append(raw)
        diff_parts.append(np.diff(raw, axis=1))
    raw_all = np.concatenate(raw_parts, axis=1); diff_all = np.concatenate(diff_parts, axis=1)
    return {
        "raw_mean": raw_all.mean(axis=1).astype(np.float32),
        "raw_std": np.maximum(raw_all.std(axis=1), 1e-6).astype(np.float32),
        "diff_mean": diff_all.mean(axis=1).astype(np.float32),
        "diff_std": np.maximum(diff_all.std(axis=1), 1e-6).astype(np.float32),
    }


def build_window_indices(
    base_dirs: str | Sequence[str],
    window: int,
    stride: int,
    max_frames: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict]:
    """Build windows inside already assigned subject groups.

    This function deliberately does not split records. Callers must assign
    complete subject directories to train/validation/test before invoking it.
    Overlapping windows can therefore occur only within one split.
    """
    records: List[Dict] = []
    dirs = [base_dirs] if isinstance(base_dirs, str) else list(base_dirs)
    for bd in dirs:
        subject = os.path.basename(os.path.normpath(bd))
        for state in range(1, 1 + 7):
            paths = _collect_state_paths(bd, state)
            if not paths:
                continue
            length = len(next(iter(paths.values())))
            if max_frames:
                length = min(length, max_frames)
            scalar_series = None
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                cache_path = os.path.join(cache_dir, f"{subject}_state_{state}.npz")
                keys = sorted(paths)
                if os.path.isfile(cache_path):
                    with np.load(cache_path) as cached:
                        cache_keys = {k: k.replace(os.sep, "/") for k in keys}
                        if all(cache_keys[k] in cached and len(cached[cache_keys[k]]) >= length for k in keys):
                            scalar_series = {
                                k: cached[cache_keys[k]][:length].astype(np.float32, copy=False)
                                for k in keys
                            }
                if scalar_series is None:
                    scalar_series = {
                        k: np.asarray([_read_scalar(p) for p in paths[k][:length]], dtype=np.float32)
                        for k in keys
                    }
                    np.savez_compressed(cache_path, **scalar_series)
            for start in range(0, length - window + 1, stride):
                records.append({
                    "state": state,
                    "range": (start, start + window),
                    "paths": paths,
                    "base_dir": bd,
                    "subject": subject,
                    "group_id": f"{subject}:state_{state}",
                    "scalar_series": scalar_series,
                })
    return records


def build_subject_disjoint_indices(
    train_dirs: Sequence[str],
    val_dirs: Sequence[str],
    test_dirs: Sequence[str],
    window: int,
    stride: int,
    max_frames: Optional[int] = None,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Create subject-disjoint splits, then generate windows within splits."""
    split_dirs = {
        "train": [os.path.abspath(p) for p in train_dirs],
        "val": [os.path.abspath(p) for p in val_dirs],
        "test": [os.path.abspath(p) for p in test_dirs],
    }
    for split, dirs in split_dirs.items():
        if not dirs:
            raise ValueError(f"{split}_dirs must contain at least one subject")
        missing = [p for p in dirs if not os.path.isdir(p)]
        if missing:
            raise FileNotFoundError(f"Missing {split} subject directories: {missing}")

    train_set, val_set, test_set = map(set, split_dirs.values())
    overlaps = {
        "train_val": sorted(train_set & val_set),
        "train_test": sorted(train_set & test_set),
        "val_test": sorted(val_set & test_set),
    }
    if any(overlaps.values()):
        raise ValueError(f"Subject directories overlap across splits: {overlaps}")

    split_records = {
        split: build_window_indices(dirs, window, stride, max_frames, cache_dir)
        for split, dirs in split_dirs.items()
    }
    rng = np.random.default_rng(seed)
    for records in split_records.values():
        rng.shuffle(records)

    return (
        split_records["train"],
        split_records["val"],
        split_records["test"],
    )


def build_personalized_purged_indices(
    base_dir: str,
    window: int,
    stride: int,
    max_frames: Optional[int] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    purge_frames: Optional[int] = None,
    seed: int = 42,
    cache_dir: Optional[str] = None,
    state_end_frames: Optional[Dict[int, int]] = None,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Chronological, purged split for a subject-specific model.

    Every gait state is split on raw-frame indices before any window is made.
    ``purge_frames`` raw frames are discarded at both boundaries to prevent
    adjacent, strongly autocorrelated samples from crossing splits.
    """
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(base_dir)
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")
    purge = window - 1 if purge_frames is None else purge_frames
    if purge < window - 1:
        raise ValueError("purge_frames must be at least window - 1")

    subject = os.path.basename(os.path.normpath(base_dir))
    splits = {"train": [], "val": [], "test": []}
    for state in range(1, 8):
        paths = _collect_state_paths(base_dir, state)
        if not paths:
            continue
        length = len(next(iter(paths.values())))
        if max_frames:
            length = min(length, max_frames)
        if state_end_frames and state in state_end_frames:
            end_frame = int(state_end_frames[state])
            if end_frame <= 0:
                raise ValueError(f"Invalid exclusive end frame for {subject} state {state}: {end_frame}")
            length = min(length, end_frame)
        train_end = int(length * train_ratio)
        val_end = int(length * (train_ratio + val_ratio))
        segments = {
            "train": (0, train_end),
            "val": (train_end + purge, val_end),
            "test": (val_end + purge, length),
        }
        if any(end - start < window for start, end in segments.values()):
            raise ValueError(f"Insufficient frames for {subject} state {state}: {segments}")

        scalar_series = None
        if cache_dir:
            cache_path = os.path.join(cache_dir, f"{subject}_state_{state}.npz")
            if not os.path.isfile(cache_path):
                # Build the subject/state cache through the standard path.
                build_window_indices([base_dir], window, stride, max_frames, cache_dir)
            with np.load(cache_path) as cached:
                scalar_series = {
                    k: cached[k.replace(os.sep, "/")][:length].astype(np.float32, copy=False)
                    for k in sorted(paths)
                }

        for split, (segment_start, segment_end) in segments.items():
            for start in range(segment_start, segment_end - window + 1, stride):
                splits[split].append({
                    "state": state,
                    "range": (start, start + window),
                    "segment": (segment_start, segment_end),
                    "paths": paths,
                    "base_dir": base_dir,
                    "subject": subject,
                    "group_id": f"{subject}:state_{state}:{split}",
                    "scalar_series": scalar_series,
                })

    rng = np.random.default_rng(seed)
    for records in splits.values():
        rng.shuffle(records)
    return splits["train"], splits["val"], splits["test"]


def build_personalized_blocked_indices(
    base_dir: str,
    window: int,
    stride: int,
    max_frames: Optional[int] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    block_span: int = 144,
    block_gap: int = 24,
    seed: int = 42,
    cache_dir: Optional[str] = None,
    state_end_frames: Optional[Dict[int, int]] = None,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Subject-specific split using purged, non-overlapping temporal blocks.

    Each gait-state sequence is divided into ``block_span``-frame groups. Only
    the first ``block_span - block_gap`` frames of a group are eligible for
    windows, leaving a raw-frame gap between adjacent groups. Whole groups are
    assigned to train/validation/test, so no raw frame or overlapping window
    can cross a split. Randomizing at the coarse block level distributes the
    splits over the recording and separates classification from time drift.
    """
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(base_dir)
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")
    if block_gap < window:
        raise ValueError("block_gap must be at least window")
    usable = block_span - block_gap
    if usable < window:
        raise ValueError("block_span - block_gap must be at least window")

    subject = os.path.basename(os.path.normpath(base_dir))
    splits = {"train": [], "val": [], "test": []}
    for state in range(1, 8):
        paths = _collect_state_paths(base_dir, state)
        if not paths:
            continue
        length = len(next(iter(paths.values())))
        if max_frames:
            length = min(length, max_frames)
        if state_end_frames and state in state_end_frames:
            end_frame = int(state_end_frames[state])
            if end_frame <= 0:
                raise ValueError(f"Invalid exclusive end frame for {subject} state {state}: {end_frame}")
            length = min(length, end_frame)
        n_blocks = length // block_span
        if n_blocks < 3:
            raise ValueError(f"Need at least three complete blocks for {subject} state {state}; got {n_blocks}")

        n_val = max(1, int(round(n_blocks * val_ratio)))
        n_test = max(1, int(round(n_blocks * (1 - train_ratio - val_ratio))))
        while n_val + n_test >= n_blocks:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                raise ValueError(f"Cannot allocate blocks for {subject} state {state}")

        block_ids = np.arange(n_blocks)
        state_rng = np.random.default_rng(seed + state * 1009)
        state_rng.shuffle(block_ids)
        assignments = {}
        n_train = n_blocks - n_val - n_test
        for block_id in block_ids[:n_train]:
            assignments[int(block_id)] = "train"
        for block_id in block_ids[n_train:n_train + n_val]:
            assignments[int(block_id)] = "val"
        for block_id in block_ids[n_train + n_val:]:
            assignments[int(block_id)] = "test"

        scalar_series = None
        if cache_dir:
            cache_path = os.path.join(cache_dir, f"{subject}_state_{state}.npz")
            if not os.path.isfile(cache_path):
                build_window_indices([base_dir], window, stride, max_frames, cache_dir)
            with np.load(cache_path) as cached:
                scalar_series = {
                    k: cached[k.replace(os.sep, "/")][:length].astype(np.float32, copy=False)
                    for k in sorted(paths)
                }

        for block_id in range(n_blocks):
            split = assignments[block_id]
            segment_start = block_id * block_span
            segment_end = segment_start + usable
            for start in range(segment_start, segment_end - window + 1, stride):
                splits[split].append({
                    "state": state,
                    "range": (start, start + window),
                    "segment": (segment_start, segment_end),
                    "block_id": block_id,
                    "paths": paths,
                    "base_dir": base_dir,
                    "subject": subject,
                    "group_id": f"{subject}:state_{state}:block_{block_id}",
                    "scalar_series": scalar_series,
                })

    rng = np.random.default_rng(seed)
    for records in splits.values():
        rng.shuffle(records)
    return splits["train"], splits["val"], splits["test"]


def build_indices(base_dir: str | Sequence[str], window: int, stride: int, max_frames: int | None, train_ratio: float, val_ratio: float) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Legacy window-level random split retained for result reproduction only.

    Do not use this function for unbiased evaluation when ``stride < window``.
    Use :func:`build_subject_disjoint_indices` instead.
    """
    records = build_window_indices(base_dir, window, stride, max_frames)
    rng = np.random.default_rng(42)
    idx = np.arange(len(records))
    rng.shuffle(idx)
    recs = [records[i] for i in idx]
    n = len(recs)
    n_train = int(n * train_ratio)
    n_val = int(n * (train_ratio + val_ratio))
    return recs[:n_train], recs[n_train:n_val], recs[n_val:]
