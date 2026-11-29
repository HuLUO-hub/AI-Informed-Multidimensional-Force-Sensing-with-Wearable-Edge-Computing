# -*- coding: utf-8 -*-
"""Validation-stage channel masking ablations for the locked C1 recipe."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Dataset

from dataset import ForceWindowDataset, fit_rich_feature_stats
from losses import MultiTaskLossStable, SingleTaskLoss
from metrics import (
    compute_metrics,
    compute_per_class_metrics,
    save_confusion_matrix_svg,
    save_per_class_bars_svg,
    save_training_curves_svg,
)
from train_personalized import build_subject_records, make_class_weights, make_model, predict, set_seed


PHYSICAL_CHANNELS = ("left_pressure", "left_shear", "right_pressure", "right_shear")
VARIANTS = {
    "full": (0, 1, 2, 3),
    "pressure_bilateral": (0, 2),
    "shear_bilateral": (1, 3),
    "left_full": (0, 1),
    "left_pressure": (0,),
    "left_shear": (1,),
    "right_full": (2, 3),
    "right_pressure": (2,),
    "right_shear": (3,),
}
METRIC_KEYS = ("accuracy", "precision", "recall", "f1")


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MaskedPhysicalChannels(Dataset):
    """Keep the C1 model unchanged while removing selected physical inputs."""

    def __init__(self, base_dataset, kept_physical_indices):
        self.base_dataset = base_dataset
        mask = torch.zeros(16, 1, dtype=torch.float32)
        for physical_index in kept_physical_indices:
            for feature_family_offset in (0, 4, 8, 12):
                mask[physical_index + feature_family_offset, 0] = 1.0
        self.mask = mask

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        item = self.base_dataset[index]
        return {**item, "x": item["x"] * self.mask}


def evaluate(model, loader, device, cfg):
    y_true, y_pred = predict(model, loader, device, cfg["model"]["multi_task"])
    metrics = compute_metrics(y_true, y_pred)
    names = [f"Class{index + 1}" for index in range(cfg["model"]["num_classes"])]
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(names))),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    return y_true, y_pred, metrics, report, names


def train_subject(cfg, variant, kept_indices, subject, subject_index, output_root):
    subject_dir = output_root / variant / subject
    if subject_dir.exists() and any(subject_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite ablation result: {subject_dir}")
    subject_dir.mkdir(parents=True, exist_ok=True)

    training, data = cfg["training"], cfg["data"]
    seed = int(training["seed"]) + subject_index
    set_seed(seed, training.get("deterministic", True))
    train_records, val_records, _test_records, split_manifest = build_subject_records(cfg, subject)
    feature_mode = data.get("feature_mode", "legacy4")
    if feature_mode != "rich16":
        raise ValueError("Physical-channel ablation is registered for rich16 only")
    feature_stats = fit_rich_feature_stats(train_records)
    device = torch.device(training["device"] if torch.cuda.is_available() else "cpu")

    def make_loader(records, shuffle):
        base = ForceWindowDataset(records, cfg["model"]["num_classes"], feature_mode, feature_stats)
        masked = MaskedPhysicalChannels(base, kept_indices)
        return DataLoader(
            masked,
            batch_size=training["batch_size"],
            shuffle=shuffle,
            num_workers=training.get("num_workers", 0),
            pin_memory=torch.cuda.is_available(),
        )

    train_loader = make_loader(train_records, True)
    val_loader = make_loader(val_records, False)
    model = make_model(cfg, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 34631:
        raise ValueError(f"C1 parameter-count lock failed: {parameter_count}")
    class_weights = make_class_weights(
        train_records,
        cfg["model"]["num_classes"],
        training.get("class_weighting", "none"),
        device,
    )
    criterion = (
        MultiTaskLossStable(cfg["model"]["num_classes"], float(training.get("label_smoothing", 0.05)))
        if cfg["model"]["multi_task"]
        else SingleTaskLoss(float(training.get("label_smoothing", 0.05)), class_weights)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    if training.get("scheduler", "none") != "none":
        raise ValueError("Ablation must retain the C1 no-scheduler policy")

    ablation_manifest = deepcopy(split_manifest)
    ablation_manifest.update({
        "experiment": "C1 physical-input channel ablation",
        "variant": variant,
        "physical_channel_order": list(PHYSICAL_CHANNELS),
        "kept_physical_indices": list(kept_indices),
        "kept_physical_channels": [PHYSICAL_CHANNELS[index] for index in kept_indices],
        "masked_physical_channels": [name for index, name in enumerate(PHYSICAL_CHANNELS) if index not in kept_indices],
        "mask_application": "zero all four rich16 feature-family channels for each masked physical input",
        "architecture_changed": False,
        "parameter_count": parameter_count,
        "test_predictions_generated": False,
        "seed": seed,
    })
    write_json(subject_dir / "split_and_ablation_manifest.json", ablation_manifest)
    write_json(subject_dir / "feature_stats.json", {key: value.tolist() for key, value in feature_stats.items()})

    checkpoint = subject_dir / "best.pt"
    history = {"train_loss": [], "val_f1": [], "val_acc": [], "learning_rate": []}
    best_f1, stale = -1.0, 0
    started = time.time()
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["x"].to(device))
            targets = batch["y_multi"].to(device) if cfg["model"]["multi_task"] else batch["y"].to(device)
            loss = criterion(logits, targets)["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
            optimizer.step()
            total_loss += float(loss.detach())
        _, _, val_metrics, _, _ = evaluate(model, val_loader, device, cfg)
        average_loss = total_loss / max(len(train_loader), 1)
        history["train_loss"].append(average_loss)
        history["val_f1"].append(float(val_metrics["f1"]))
        history["val_acc"].append(float(val_metrics["accuracy"]))
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        print(
            f"variant={variant} subject={subject} epoch={epoch} loss={average_loss:.6f} "
            f"val_accuracy={val_metrics['accuracy']:.6f} val_macro_f1={val_metrics['f1']:.6f}",
            flush=True,
        )
        if float(val_metrics["f1"]) > best_f1:
            best_f1, stale = float(val_metrics["f1"]), 0
            torch.save({
                "model": model.state_dict(),
                "cfg": cfg,
                "manifest": ablation_manifest,
                "feature_stats": {key: value.tolist() for key, value in feature_stats.items()},
                "epoch": epoch,
                "best_val_f1": best_f1,
                "parameter_count": parameter_count,
            }, checkpoint)
        else:
            stale += 1
            if stale >= int(training["early_stopping_patience"]):
                break

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    y_true, y_pred, metrics, report, names = evaluate(model, val_loader, device, cfg)
    save_confusion_matrix_svg(metrics["confusion_matrix"], names, str(subject_dir / "validation_confusion_matrix.svg"))
    save_per_class_bars_svg(compute_per_class_metrics(y_true, y_pred), names, str(subject_dir / "validation_per_class_metrics.svg"))
    save_training_curves_svg(history, str(subject_dir / "training_curves.svg"))
    result = {
        "manifest": ablation_manifest,
        "best_epoch": int(state["epoch"]),
        "best_val_f1": float(state["best_val_f1"]),
        "validation_metrics": {key: float(metrics[key]) for key in METRIC_KEYS},
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
        "history": history,
        "elapsed_seconds": time.time() - started,
        "test_predictions_generated": False,
    }
    write_json(subject_dir / "validation_result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--variants", required=True, help="Comma-separated registered variant names")
    parser.add_argument("--output", required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    selected = [name.strip() for name in args.variants.split(",") if name.strip()]
    unknown = [name for name in selected if name not in VARIANTS]
    if not selected or unknown:
        raise ValueError(f"Unknown/empty variants: {unknown}; registered={sorted(VARIANTS)}")
    if "full" in selected:
        raise ValueError("The full cell is the frozen C1 reference and must not be retrained here")
    if cfg["data"].get("train_augmentation", {}).get("enabled", False):
        raise ValueError("Modality ablation must use C1 without training augmentation")
    plan = {
        "stage": "validation only; test remains unused",
        "config": str(Path(args.config).resolve()),
        "config_sha256": sha256(args.config),
        "variants": [{
            "name": name,
            "kept_physical_channels": [PHYSICAL_CHANNELS[index] for index in VARIANTS[name]],
            "masked_physical_channels": [channel for index, channel in enumerate(PHYSICAL_CHANNELS) if index not in VARIANTS[name]],
        } for name in selected],
        "subjects": cfg["data"]["subjects"],
        "model_parameter_count_locked": 34631,
        "test_predictions_generated": False,
    }
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    protocol_path = output_root / "STAGE_PROTOCOL.json"
    if protocol_path.exists():
        raise FileExistsError(f"Refusing to overwrite stage protocol: {protocol_path}")
    write_json(protocol_path, plan)
    results = []
    for variant in selected:
        for subject_index, subject in enumerate(cfg["data"]["subjects"]):
            results.append(train_subject(cfg, variant, VARIANTS[variant], subject, subject_index, output_root))

    rows = [{
        "variant": result["manifest"]["variant"],
        "subject": result["manifest"]["subject"],
        "best_epoch": result["best_epoch"],
        "validation_accuracy": result["validation_metrics"]["accuracy"],
        "validation_macro_f1": result["validation_metrics"]["f1"],
        "validation_windows": result["manifest"]["windows"]["val"],
    } for result in results]
    with open(output_root / "per_subject_validation_metrics.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"stage": plan, "variants": {}}
    for variant in selected:
        current = [result for result in results if result["manifest"]["variant"] == variant]
        summary["variants"][variant] = {
            "subjects": len(current),
            "mean_validation_accuracy": float(np.mean([result["validation_metrics"]["accuracy"] for result in current])),
            "mean_validation_macro_f1": float(np.mean([result["validation_metrics"]["f1"] for result in current])),
            "sample_std_accuracy": float(np.std([result["validation_metrics"]["accuracy"] for result in current], ddof=1)),
            "sample_std_macro_f1": float(np.std([result["validation_metrics"]["f1"] for result in current], ddof=1)),
        }
    write_json(output_root / "validation_summary.json", summary)
    print(json.dumps(summary["variants"], indent=2), flush=True)


if __name__ == "__main__":
    main()
