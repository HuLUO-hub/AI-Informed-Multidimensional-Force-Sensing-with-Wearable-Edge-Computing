# -*- coding: utf-8 -*-
"""Strict two-stage confirmatory modality ablation for the locked C1 model.

Training and validation are completed for every registered run before this
program permits any test inference. Whole temporal blocks are assigned before
window generation; a 24-frame raw gap separates neighboring usable blocks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset


HERE = Path(__file__).resolve().parent
CODE_DIR = HERE / "tcnn_forces"
sys.path.insert(0, str(CODE_DIR))

from dataset import (  # noqa: E402
    ForceWindowDataset,
    _collect_state_paths,
    build_window_indices,
    fit_rich_feature_stats,
)
from losses import MultiTaskLossStable, SingleTaskLoss  # noqa: E402
from train_personalized import make_class_weights, make_model, predict, set_seed  # noqa: E402


PHYSICAL_CHANNELS = ("left_pressure", "left_shear", "right_pressure", "right_shear")
METRIC_KEYS = ("accuracy", "precision", "recall", "f1")
SOURCE_FILES = (
    "dataset.py",
    "model.py",
    "losses.py",
    "metrics.py",
    "train_personalized.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(value), handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


class MaskedPhysicalChannels(Dataset):
    """Zero registered physical inputs in every rich16 feature family."""

    def __init__(self, base_dataset: Dataset, kept_physical_indices):
        self.base_dataset = base_dataset
        self.kept_physical_indices = tuple(int(index) for index in kept_physical_indices)
        mask = torch.zeros(16, 1, dtype=torch.float32)
        for physical_index in self.kept_physical_indices:
            for family_offset in (0, 4, 8, 12):
                mask[physical_index + family_offset, 0] = 1.0
        self.mask = mask

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        item = self.base_dataset[index]
        return {**item, "x": item["x"] * self.mask}


def load_protocol(path: Path) -> dict:
    protocol = read_json(path)
    if protocol.get("status") != "locked_before_training":
        raise ValueError("Protocol must be locked before training")
    if protocol["testing_gate"]["expected_checkpoints"] != (
        len(protocol["variants"]) * len(protocol["subjects"]) * len(protocol["repeats"])
    ):
        raise ValueError("Expected-checkpoint count does not match the registered design")
    return protocol


def load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if cfg["model"]["architecture"] != "four_branch_tcn" or cfg["model"]["in_channels"] != 16:
        raise ValueError("Strict protocol requires the locked C1 four-branch rich16 model")
    if cfg["data"].get("feature_mode") != "rich16":
        raise ValueError("Strict protocol requires rich16")
    if cfg["data"].get("train_augmentation", {}).get("enabled", False):
        raise ValueError("Strict protocol retains the locked C1 no-augmentation recipe")
    if cfg["training"].get("scheduler", "none") != "none":
        raise ValueError("Strict protocol retains the locked C1 no-scheduler recipe")
    return cfg


def state_limit(cfg: dict, subject: str, state: int, available: int) -> int:
    length = min(available, int(cfg["data"].get("max_frames_per_state") or available))
    exclusion = cfg["data"].get("exclude_tail_from", {}).get(subject, {})
    exclusive_end = exclusion.get(state, exclusion.get(str(state)))
    if exclusive_end is not None:
        length = min(length, int(exclusive_end))
    return length


def load_scalar_series(cfg: dict, base_dir: str, subject: str, state: int, paths: dict, length: int):
    cache_dir = cfg["data"].get("scalar_cache_dir")
    if not cache_dir:
        raise ValueError("Strict rich16 experiment requires the locked scalar cache")
    cache_path = Path(cache_dir) / f"{subject}_state_{state}.npz"
    if not cache_path.is_file():
        build_window_indices(
            [base_dir],
            int(cfg["data"]["window_size"]),
            int(cfg["data"]["stride"]),
            cfg["data"].get("max_frames_per_state"),
            cache_dir,
        )
    with np.load(cache_path) as cached:
        values = {}
        for key in sorted(paths):
            cache_key = key.replace(os.sep, "/")
            if cache_key not in cached or len(cached[cache_key]) < length:
                raise ValueError(f"Invalid scalar cache {cache_path}: {cache_key}, required={length}")
            values[key] = cached[cache_key][:length].astype(np.float32, copy=False)
    return values


def build_rotating_block_records(
    cfg: dict,
    protocol: dict,
    subject: str,
    subject_index: int,
    repeat: dict,
    load_test_values: bool,
):
    split_cfg = protocol["split"]
    window = int(split_cfg["window_size_frames"])
    stride = int(split_cfg["window_stride_frames"])
    block_span = int(split_cfg["block_span_frames"])
    usable = int(split_cfg["usable_frames_per_block"])
    gap = int(split_cfg["purged_gap_frames"])
    if window != int(cfg["data"]["window_size"]) or stride != int(cfg["data"]["stride"]):
        raise ValueError("Protocol/config window mismatch")
    if block_span - usable != gap or gap < window:
        raise ValueError("Invalid purged-block geometry")

    base_dir = os.path.join(cfg["data"]["root"], subject)
    splits = {"train": [], "val": [], "test": []}
    state_assignments = {}
    for state in range(1, int(cfg["model"]["num_classes"]) + 1):
        paths = _collect_state_paths(base_dir, state)
        if not paths:
            raise FileNotFoundError(f"Missing aligned input channels: {subject}, state={state}")
        length = state_limit(cfg, subject, state, len(next(iter(paths.values()))))
        n_blocks = length // block_span
        if n_blocks < int(split_cfg["minimum_complete_blocks_per_subject_class"]):
            raise ValueError(f"Too few complete blocks: {subject}, state={state}, blocks={n_blocks}")
        permutation_seed = int(split_cfg["permutation_seed"]) + subject_index * 10007 + state * 1009
        permutation = np.random.default_rng(permutation_seed).permutation(n_blocks).tolist()
        test_position = int(repeat["outer_test_position"]) % n_blocks
        val_position = int(repeat["outer_validation_position"]) % n_blocks
        test_block = int(permutation[test_position])
        val_block = int(permutation[val_position])
        if test_block == val_block:
            raise AssertionError("Validation and test blocks must be distinct")
        assignments = {
            block_id: "test" if block_id == test_block else "val" if block_id == val_block else "train"
            for block_id in range(n_blocks)
        }
        scalar_series = load_scalar_series(cfg, base_dir, subject, state, paths, length)
        state_assignments[str(state)] = {
            "effective_frames": length,
            "complete_blocks": n_blocks,
            "permutation_seed": permutation_seed,
            "permutation": permutation,
            "test_position_after_modulo": test_position,
            "validation_position_after_modulo": val_position,
            "validation_block": val_block,
            "test_block": test_block,
            "training_blocks": [block for block, split in assignments.items() if split == "train"],
        }
        for block_id in range(n_blocks):
            split = assignments[block_id]
            segment_start = block_id * block_span
            segment_end = segment_start + usable
            attached_values = scalar_series if split != "test" or load_test_values else None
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
                    "scalar_series": attached_values,
                })

    manifest = make_split_manifest(splits, state_assignments, subject, repeat, protocol)
    return splits, manifest


def record_identity(record: dict):
    return [int(record["state"]), int(record["block_id"]), int(record["range"][0]), int(record["range"][1])]


def raw_frames(records):
    frames = set()
    for record in records:
        state = int(record["state"])
        for frame in range(int(record["range"][0]), int(record["range"][1])):
            frames.add((state, frame))
    return frames


def make_split_manifest(splits: dict, assignments: dict, subject: str, repeat: dict, protocol: dict):
    identities = {
        split: sorted(record_identity(record) for record in records)
        for split, records in splits.items()
    }
    frame_sets = {split: raw_frames(records) for split, records in splits.items()}
    intersections = {
        "train_val": len(frame_sets["train"] & frame_sets["val"]),
        "train_test": len(frame_sets["train"] & frame_sets["test"]),
        "val_test": len(frame_sets["val"] & frame_sets["test"]),
    }
    if any(intersections.values()):
        raise AssertionError(f"Raw-frame leakage detected: {intersections}")
    return {
        "subject": subject,
        "repeat": repeat["name"],
        "state_assignments": assignments,
        "window_counts": {split: len(records) for split, records in splits.items()},
        "class_counts": {
            split: {str(key): int(value) for key, value in sorted(Counter(r["state"] for r in records).items())}
            for split, records in splits.items()
        },
        "record_hashes": {split: canonical_hash(items) for split, items in identities.items()},
        "raw_frame_intersections": intersections,
        "block_geometry": protocol["split"],
        "test_values_loaded_during_training": False,
    }


def metric_dict(y_true, y_pred, num_classes: int):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist(),
    }


def make_loader(records, cfg, feature_stats, kept_indices, shuffle: bool, loader_seed: int):
    base = ForceWindowDataset(
        records,
        int(cfg["model"]["num_classes"]),
        cfg["data"]["feature_mode"],
        feature_stats,
        augmentation=None,
    )
    masked = MaskedPhysicalChannels(base, kept_indices)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(loader_seed)
    return DataLoader(
        masked,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def run_dir(output: Path, variant: str, subject: str, repeat_name: str) -> Path:
    return output / "runs" / variant / subject / repeat_name


def frozen_hashes(cfg_path: Path, protocol_path: Path):
    hashes = {
        "experiment_script": sha256_file(Path(__file__).resolve()),
        "protocol": sha256_file(protocol_path.resolve()),
        "config": sha256_file(cfg_path.resolve()),
    }
    for name in SOURCE_FILES:
        hashes[f"tcnn_forces/{name}"] = sha256_file(CODE_DIR / name)
    return hashes


def initialize_output(output: Path, cfg_path: Path, protocol_path: Path, protocol: dict):
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "EXPERIMENT_LOCK.json"
    hashes = frozen_hashes(cfg_path, protocol_path)
    lock = {
        "protocol_sha256": hashes["protocol"],
        "source_hashes": hashes,
        "expected_checkpoints": protocol["testing_gate"]["expected_checkpoints"],
        "test_gate_opened": False,
        "created_before_training": True,
    }
    if lock_path.exists():
        existing = read_json(lock_path)
        if existing["protocol_sha256"] != lock["protocol_sha256"] or existing["source_hashes"] != hashes:
            raise ValueError("Frozen protocol/source hashes changed after output was initialized")
    else:
        write_json(lock_path, lock)
        snapshot = output / "source_snapshot"
        snapshot.mkdir(parents=True, exist_ok=False)
        shutil.copy2(Path(__file__).resolve(), snapshot / Path(__file__).name)
        shutil.copy2(cfg_path.resolve(), snapshot / cfg_path.name)
        shutil.copy2(protocol_path.resolve(), snapshot / protocol_path.name)
        for name in SOURCE_FILES:
            shutil.copy2(CODE_DIR / name, snapshot / name)
        write_json(snapshot / "SHA256_MANIFEST.json", hashes)
    return lock


def validate_repeat_block_uniqueness(cfg: dict, protocol: dict):
    report = {}
    for subject_index, subject in enumerate(protocol["subjects"]):
        per_subject = {}
        manifests = []
        for repeat in protocol["repeats"]:
            _, manifest = build_rotating_block_records(
                cfg, protocol, subject, subject_index, repeat, load_test_values=False
            )
            manifests.append(manifest)
        for state in range(1, int(cfg["model"]["num_classes"]) + 1):
            tests = [m["state_assignments"][str(state)]["test_block"] for m in manifests]
            vals = [m["state_assignments"][str(state)]["validation_block"] for m in manifests]
            if len(set(tests)) != len(tests) or len(set(vals)) != len(vals):
                raise AssertionError(f"Repeated outer blocks are not unique: {subject}, state={state}")
            per_subject[str(state)] = {"test_blocks": tests, "validation_blocks": vals}
        report[subject] = per_subject
    return report


def phase_plan(cfg: dict, protocol: dict, cfg_path: Path, protocol_path: Path):
    uniqueness = validate_repeat_block_uniqueness(cfg, protocol)
    representative = {}
    for subject_index, subject in enumerate(protocol["subjects"]):
        representative[subject] = {}
        for repeat in protocol["repeats"]:
            _, manifest = build_rotating_block_records(cfg, protocol, subject, subject_index, repeat, False)
            representative[subject][repeat["name"]] = {
                "window_counts": manifest["window_counts"],
                "class_counts": manifest["class_counts"],
                "record_hashes": manifest["record_hashes"],
                "raw_frame_intersections": manifest["raw_frame_intersections"],
            }
    return {
        "protocol_sha256": sha256_file(protocol_path),
        "config_sha256": sha256_file(cfg_path),
        "expected_training_runs": protocol["testing_gate"]["expected_checkpoints"],
        "test_predictions_generated": False,
        "repeat_block_uniqueness": uniqueness,
        "splits": representative,
    }


def train_one(cfg, protocol, protocol_hash, variant, kept_indices, subject, subject_index, repeat, output):
    destination = run_dir(output, variant, subject, repeat["name"])
    result_path = destination / "validation_result.json"
    checkpoint_path = destination / "best.pt"
    if result_path.is_file() and checkpoint_path.is_file():
        saved = read_json(result_path)
        if saved["protocol_sha256"] != protocol_hash:
            raise ValueError(f"Protocol mismatch in completed run: {destination}")
        print(f"SKIP completed variant={variant} subject={subject} repeat={repeat['name']}", flush=True)
        return saved
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite incomplete run: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    split_records, split_manifest = build_rotating_block_records(
        cfg, protocol, subject, subject_index, repeat, load_test_values=False
    )
    if any(record["scalar_series"] is not None for record in split_records["test"]):
        raise AssertionError("Test values entered training phase")
    feature_stats = fit_rich_feature_stats(split_records["train"])
    seed = int(repeat["initialization_seed"]) + subject_index
    set_seed(seed, bool(cfg["training"].get("deterministic", True)))
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(split_records["train"], cfg, feature_stats, kept_indices, True, seed + 777)
    val_loader = make_loader(split_records["val"], cfg, feature_stats, kept_indices, False, seed + 777)
    model = make_model(cfg, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != int(protocol["training"]["parameter_count"]):
        raise ValueError(f"Parameter lock failed: {parameter_count}")
    class_weights = make_class_weights(
        split_records["train"],
        int(cfg["model"]["num_classes"]),
        cfg["training"].get("class_weighting", "none"),
        device,
    )
    criterion = (
        MultiTaskLossStable(int(cfg["model"]["num_classes"]), float(cfg["training"].get("label_smoothing", 0.05)))
        if cfg["model"]["multi_task"]
        else SingleTaskLoss(float(cfg["training"].get("label_smoothing", 0.05)), class_weights)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    history = {"train_loss": [], "validation_accuracy": [], "validation_macro_f1": []}
    best_f1, best_epoch, stale = -math.inf, 0, 0
    started = time.time()
    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["x"].to(device))
            targets = batch["y_multi"].to(device) if cfg["model"]["multi_task"] else batch["y"].to(device)
            loss = criterion(logits, targets)["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip"]))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        y_true, y_pred = predict(model, val_loader, device, cfg["model"]["multi_task"])
        metrics = metric_dict(y_true, y_pred, int(cfg["model"]["num_classes"]))
        history["train_loss"].append(float(np.mean(losses)))
        history["validation_accuracy"].append(metrics["accuracy"])
        history["validation_macro_f1"].append(metrics["f1"])
        improved = metrics["f1"] > best_f1
        if improved:
            best_f1, best_epoch, stale = metrics["f1"], epoch, 0
            torch.save({
                "model": model.state_dict(),
                "cfg": cfg,
                "protocol_sha256": protocol_hash,
                "variant": variant,
                "kept_physical_indices": list(kept_indices),
                "subject": subject,
                "repeat": repeat["name"],
                "seed": seed,
                "split_record_hashes": split_manifest["record_hashes"],
                "feature_stats": {key: value.tolist() for key, value in feature_stats.items()},
                "epoch": epoch,
                "best_validation_macro_f1": best_f1,
                "parameter_count": parameter_count,
                "test_predictions_generated": False,
            }, checkpoint_path)
        else:
            stale += 1
        if improved or epoch == 1 or epoch % 10 == 0:
            print(
                f"TRAIN variant={variant} subject={subject} repeat={repeat['name']} epoch={epoch} "
                f"val_acc={metrics['accuracy']:.4f} val_f1={metrics['f1']:.4f} "
                f"best_f1={best_f1:.4f} stale={stale}",
                flush=True,
            )
        if stale >= int(cfg["training"]["early_stopping_patience"]):
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    y_true, y_pred = predict(model, val_loader, device, cfg["model"]["multi_task"])
    validation_metrics = metric_dict(y_true, y_pred, int(cfg["model"]["num_classes"]))
    result = {
        "protocol_sha256": protocol_hash,
        "variant": variant,
        "kept_physical_indices": list(kept_indices),
        "kept_physical_channels": [PHYSICAL_CHANNELS[index] for index in kept_indices],
        "masked_physical_channels": [name for index, name in enumerate(PHYSICAL_CHANNELS) if index not in kept_indices],
        "subject": subject,
        "repeat": repeat["name"],
        "seed": seed,
        "parameter_count": parameter_count,
        "split_manifest": split_manifest,
        "feature_stats": {key: value.tolist() for key, value in feature_stats.items()},
        "best_epoch": int(checkpoint["epoch"]),
        "validation_metrics": validation_metrics,
        "validation_y_true": y_true,
        "validation_y_pred": y_pred,
        "history": history,
        "elapsed_seconds": time.time() - started,
        "test_predictions_generated": False,
        "train_validation_refit": False,
    }
    write_json(result_path, result)
    print(
        f"COMPLETE variant={variant} subject={subject} repeat={repeat['name']} "
        f"best_epoch={result['best_epoch']} val_acc={validation_metrics['accuracy']:.4f} "
        f"elapsed={result['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return result


def phase_train(cfg, protocol, cfg_path, protocol_path, output, shard_index=0, num_shards=1):
    if num_shards < 1 or shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"Invalid shard selection: index={shard_index}, total={num_shards}")
    lock = initialize_output(output, cfg_path, protocol_path, protocol)
    protocol_hash = lock["protocol_sha256"]
    results = []
    cell_index = -1
    for repeat in protocol["repeats"]:
        for subject_index, subject in enumerate(protocol["subjects"]):
            cell_index += 1
            if cell_index % num_shards != shard_index:
                continue
            for variant, kept_indices in protocol["variants"].items():
                results.append(train_one(
                    cfg, protocol, protocol_hash, variant, kept_indices,
                    subject, subject_index, repeat, output,
                ))
    write_json(output / f"VALIDATION_SHARD_{shard_index}_OF_{num_shards}_COMPLETE.json", {
        "protocol_sha256": protocol_hash,
        "completed_checkpoints_in_shard": len(results),
        "expected_total_checkpoints": protocol["testing_gate"]["expected_checkpoints"],
        "shard_index": shard_index,
        "num_shards": num_shards,
        "test_predictions_generated": False,
        "completion_time_unix": time.time(),
    })
    return {
        "completed_in_shard": len(results),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "test_predictions_generated": False,
    }


def audit_training_stage(cfg, protocol, cfg_path, protocol_path, output):
    lock = initialize_output(output, cfg_path, protocol_path, protocol)
    checks = []
    split_hashes = {}
    expected = int(protocol["testing_gate"]["expected_checkpoints"])
    found = 0
    for repeat in protocol["repeats"]:
        for subject_index, subject in enumerate(protocol["subjects"]):
            reference_hashes = None
            test_blocks_by_state = {}
            val_blocks_by_state = {}
            for variant, kept_indices in protocol["variants"].items():
                destination = run_dir(output, variant, subject, repeat["name"])
                result_path, checkpoint_path = destination / "validation_result.json", destination / "best.pt"
                checks.append({"check": "run_files_exist", "run": str(destination), "pass": result_path.is_file() and checkpoint_path.is_file()})
                if not result_path.is_file() or not checkpoint_path.is_file():
                    continue
                result = read_json(result_path)
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                found += 1
                conditions = {
                    "protocol_hash": result["protocol_sha256"] == lock["protocol_sha256"] == checkpoint["protocol_sha256"],
                    "variant_mask": result["kept_physical_indices"] == list(kept_indices) == checkpoint["kept_physical_indices"],
                    "parameter_count": result["parameter_count"] == checkpoint["parameter_count"] == protocol["training"]["parameter_count"],
                    "no_test_predictions": result["test_predictions_generated"] is False and checkpoint["test_predictions_generated"] is False,
                    "no_refit": result["train_validation_refit"] is False,
                    "zero_frame_intersections": not any(result["split_manifest"]["raw_frame_intersections"].values()),
                    "checkpoint_matches_best_epoch": result["best_epoch"] == checkpoint["epoch"],
                    "record_hash_match": result["split_manifest"]["record_hashes"] == checkpoint["split_record_hashes"],
                }
                checks.extend({"check": key, "run": str(destination), "pass": value} for key, value in conditions.items())
                hashes = result["split_manifest"]["record_hashes"]
                if reference_hashes is None:
                    reference_hashes = hashes
                checks.append({"check": "paired_split_across_variants", "run": str(destination), "pass": hashes == reference_hashes})
                for state, assignment in result["split_manifest"]["state_assignments"].items():
                    test_blocks_by_state[state] = assignment["test_block"]
                    val_blocks_by_state[state] = assignment["validation_block"]
            split_hashes[f"{subject}/{repeat['name']}"] = reference_hashes

    for subject in protocol["subjects"]:
        for state in range(1, int(cfg["model"]["num_classes"]) + 1):
            tests, vals = [], []
            for repeat in protocol["repeats"]:
                sample = read_json(run_dir(output, next(iter(protocol["variants"])), subject, repeat["name"]) / "validation_result.json")
                assignment = sample["split_manifest"]["state_assignments"][str(state)]
                tests.append(assignment["test_block"])
                vals.append(assignment["validation_block"])
            checks.append({"check": "distinct_test_blocks_across_repeats", "run": f"{subject}/state_{state}", "pass": len(set(tests)) == len(tests)})
            checks.append({"check": "distinct_validation_blocks_across_repeats", "run": f"{subject}/state_{state}", "pass": len(set(vals)) == len(vals)})

    checks.append({"check": "all_expected_checkpoints", "run": "global", "pass": found == expected, "found": found, "expected": expected})
    failures = [check for check in checks if not check["pass"]]
    report = {
        "protocol_sha256": lock["protocol_sha256"],
        "expected_checkpoints": expected,
        "found_checkpoints": found,
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "failures": failures,
        "all_checks_passed": not failures,
        "test_gate_may_open": not failures,
        "split_hashes": split_hashes,
    }
    write_json(output / "TRAINING_STAGE_INTEGRITY_AUDIT.json", report)
    if failures:
        raise RuntimeError(f"Training-stage audit failed with {len(failures)} failures")
    return report


def phase_test(cfg, protocol, cfg_path, protocol_path, output):
    audit = audit_training_stage(cfg, protocol, cfg_path, protocol_path, output)
    protocol_hash = audit["protocol_sha256"]
    test_results = []
    for repeat in protocol["repeats"]:
        for subject_index, subject in enumerate(protocol["subjects"]):
            split_records, current_manifest = build_rotating_block_records(
                cfg, protocol, subject, subject_index, repeat, load_test_values=True
            )
            for variant, kept_indices in protocol["variants"].items():
                destination = run_dir(output, variant, subject, repeat["name"])
                validation = read_json(destination / "validation_result.json")
                if validation["split_manifest"]["record_hashes"] != current_manifest["record_hashes"]:
                    raise ValueError(f"Test split changed after checkpoint selection: {destination}")
                feature_stats = {key: np.asarray(value, dtype=np.float32) for key, value in validation["feature_stats"].items()}
                seed = int(repeat["initialization_seed"]) + subject_index
                set_seed(seed, bool(cfg["training"].get("deterministic", True)))
                device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
                loader = make_loader(split_records["test"], cfg, feature_stats, kept_indices, False, seed + 777)
                model = make_model(cfg, device)
                checkpoint = torch.load(destination / "best.pt", map_location=device, weights_only=False)
                model.load_state_dict(checkpoint["model"])
                y_true, y_pred = predict(model, loader, device, cfg["model"]["multi_task"])
                metrics = metric_dict(y_true, y_pred, int(cfg["model"]["num_classes"]))
                result = {
                    "protocol_sha256": protocol_hash,
                    "variant": variant,
                    "subject": subject,
                    "repeat": repeat["name"],
                    "checkpoint_best_epoch": int(checkpoint["epoch"]),
                    "split_record_hashes": current_manifest["record_hashes"],
                    "test_metrics": metrics,
                    "test_y_true": y_true,
                    "test_y_pred": y_pred,
                    "test_predictions_generated": True,
                    "post_test_tuning_allowed": False,
                }
                write_json(destination / "test_result.json", result)
                test_results.append(result)
                print(
                    f"TEST variant={variant} subject={subject} repeat={repeat['name']} "
                    f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['f1']:.4f}",
                    flush=True,
                )
    lock_path = output / "EXPERIMENT_LOCK.json"
    lock = read_json(lock_path)
    lock["test_gate_opened"] = True
    lock["test_gate_opened_after_passed_audit"] = True
    lock["test_results_generated"] = len(test_results)
    write_json(lock_path, lock)
    write_json(output / "TEST_STAGE_COMPLETE.json", {
        "protocol_sha256": protocol_hash,
        "test_results": len(test_results),
        "post_test_tuning_allowed": False,
    })
    return {"test_results": len(test_results)}


def exact_sign_flip_p(differences):
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.abs(differences) > 1e-12]
    if differences.size == 0:
        return 1.0
    observed = abs(float(differences.mean()))
    extreme = 0
    total = 2 ** differences.size
    for signs in itertools.product((-1.0, 1.0), repeat=differences.size):
        value = abs(float(np.mean(differences * np.asarray(signs))))
        if value >= observed - 1e-15:
            extreme += 1
    return extreme / total


def paired_contrast(name, values):
    differences = np.asarray(values, dtype=float)
    nonzero = differences[np.abs(differences) > 1e-12]
    if nonzero.size:
        try:
            wilcoxon_result = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided", method="exact")
            wilcoxon_p = float(wilcoxon_result.pvalue)
            statistic = float(wilcoxon_result.statistic)
        except ValueError:
            wilcoxon_p, statistic = 1.0, 0.0
    else:
        wilcoxon_p, statistic = 1.0, 0.0
    return {
        "name": name,
        "subject_differences_percentage_points": (differences * 100).tolist(),
        "mean_difference_pp": float(differences.mean() * 100),
        "sample_sd_difference_pp": float(differences.std(ddof=1) * 100),
        "median_difference_pp": float(np.median(differences) * 100),
        "positive_subjects": int(np.sum(differences > 0)),
        "negative_subjects": int(np.sum(differences < 0)),
        "ties": int(np.sum(np.abs(differences) <= 1e-12)),
        "wilcoxon_statistic": statistic,
        "wilcoxon_exact_two_sided_p": wilcoxon_p,
        "exact_sign_flip_two_sided_p": float(exact_sign_flip_p(differences)),
    }


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def phase_summarize(cfg, protocol, output):
    results = []
    for repeat in protocol["repeats"]:
        for subject in protocol["subjects"]:
            for variant in protocol["variants"]:
                path = run_dir(output, variant, subject, repeat["name"]) / "test_result.json"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing locked test result: {path}")
                results.append(read_json(path))
    rows = []
    for result in results:
        row = {"variant": result["variant"], "subject": result["subject"], "repeat": result["repeat"]}
        row.update({f"test_{key}": result["test_metrics"][key] for key in METRIC_KEYS})
        rows.append(row)
    csv_path = output / "per_run_locked_test_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    subject_values = {subject: {} for subject in protocol["subjects"]}
    subject_rows = []
    for subject in protocol["subjects"]:
        for variant in protocol["variants"]:
            current = [r for r in results if r["subject"] == subject and r["variant"] == variant]
            aggregated = {
                key: float(np.mean([r["test_metrics"][key] for r in current]))
                for key in METRIC_KEYS
            }
            subject_values[subject][variant] = aggregated
            subject_rows.append({"subject": subject, "variant": variant, **aggregated})
    subject_csv = output / "subject_level_three_repeat_means.csv"
    with subject_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(subject_rows[0]))
        writer.writeheader()
        writer.writerows(subject_rows)

    summary = {}
    for variant in protocol["variants"]:
        accuracy = np.asarray([subject_values[s][variant]["accuracy"] for s in protocol["subjects"]])
        macro_f1 = np.asarray([subject_values[s][variant]["f1"] for s in protocol["subjects"]])
        summary[variant] = {
            "mean_subject_accuracy": float(accuracy.mean()),
            "sample_sd_subject_accuracy": float(accuracy.std(ddof=1)),
            "mean_subject_macro_f1": float(macro_f1.mean()),
            "sample_sd_subject_macro_f1": float(macro_f1.std(ddof=1)),
            "subject_accuracies": dict(zip(protocol["subjects"], accuracy.tolist())),
        }

    full = np.asarray([subject_values[s]["full"]["accuracy"] for s in protocol["subjects"]])
    pressure = np.asarray([subject_values[s]["pressure_bilateral"]["accuracy"] for s in protocol["subjects"]])
    left = np.asarray([subject_values[s]["left_full"]["accuracy"] for s in protocol["subjects"]])
    right = np.asarray([subject_values[s]["right_full"]["accuracy"] for s in protocol["subjects"]])
    contrasts = [
        paired_contrast("primary_shear: full - pressure_bilateral", full - pressure),
        paired_contrast("primary_bilateral: full - mean(left_full, right_full)", full - (left + right) / 2),
        paired_contrast("secondary: full - left_full", full - left),
        paired_contrast("secondary: full - right_full", full - right),
    ]
    adjusted = holm_adjust([contrasts[0]["wilcoxon_exact_two_sided_p"], contrasts[1]["wilcoxon_exact_two_sided_p"]])
    contrasts[0]["holm_adjusted_primary_p"] = adjusted[0]
    contrasts[1]["holm_adjusted_primary_p"] = adjusted[1]
    report = {
        "analysis_locked_after_test": True,
        "independent_unit": "subject",
        "n_subjects": len(protocol["subjects"]),
        "repeats_averaged_within_subject": len(protocol["repeats"]),
        "seeds_or_repeats_treated_as_independent_n": False,
        "variant_summary": summary,
        "paired_accuracy_contrasts": contrasts,
        "interpretation_constraint": protocol["interpretation_constraint"],
    }
    write_json(output / "STRICT_CONFIRMATORY_RESULTS.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("plan", "train", "audit", "test", "summarize"))
    parser.add_argument("--config", default=str(HERE.parent / "configs" / "c1.yaml"))
    parser.add_argument("--protocol", default=str(HERE.parent / "configs" / "blocks_original_four.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    cfg_path, protocol_path, output = Path(args.config).resolve(), Path(args.protocol).resolve(), Path(args.output).resolve()
    cfg, protocol = load_cfg(cfg_path), load_protocol(protocol_path)
    if args.phase == "plan":
        result = phase_plan(cfg, protocol, cfg_path, protocol_path)
        write_json(output / "PRETRAINING_SPLIT_AUDIT.json", result)
    elif args.phase == "train":
        result = phase_train(
            cfg, protocol, cfg_path, protocol_path, output,
            shard_index=args.shard_index, num_shards=args.num_shards,
        )
    elif args.phase == "audit":
        result = audit_training_stage(cfg, protocol, cfg_path, protocol_path, output)
    elif args.phase == "test":
        result = phase_test(cfg, protocol, cfg_path, protocol_path, output)
    else:
        result = phase_summarize(cfg, protocol, output)
    print(json.dumps(json_safe(result), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
