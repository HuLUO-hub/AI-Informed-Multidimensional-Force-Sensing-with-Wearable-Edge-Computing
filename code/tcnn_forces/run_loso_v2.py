# -*- coding: utf-8 -*-
"""Strict outer LOSO evaluation for the locked V2 training recipes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
import yaml
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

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


def portable_stats(stats):
    return None if stats is None else {key: np.asarray(value).tolist() for key, value in stats.items()}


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


def load_all_records(cfg):
    records = {}
    for subject in cfg["data"]["subjects"]:
        train, val, test, manifest = build_subject_records(cfg, subject)
        records[subject] = {"train": train, "val": val, "test": test, "manifest": manifest}
    return records


def build_fold_records(records, held_out, subjects):
    train_subjects = [subject for subject in subjects if subject != held_out]
    train = [record for subject in train_subjects for record in records[subject]["train"]]
    val = [record for subject in train_subjects for record in records[subject]["val"]]
    # The held-out participant is never used for fitting or early stopping.
    test = records[held_out]["train"] + records[held_out]["val"] + records[held_out]["test"]
    return train_subjects, train, val, test


def train_fold(cfg, records, held_out, fold_index, root):
    subjects = cfg["data"]["subjects"]
    train_subjects, train_records, val_records, test_records = build_fold_records(records, held_out, subjects)
    if any(record["subject"] == held_out for record in train_records + val_records):
        raise RuntimeError(f"Outer-test subject leakage detected in fold {held_out}")
    if set(record["subject"] for record in train_records) != set(train_subjects):
        raise RuntimeError(f"Not all five training subjects are represented in fold {held_out}")

    fold_dir = root / f"test_{held_out}"
    fold_dir.mkdir(parents=True, exist_ok=False)
    training, data = cfg["training"], cfg["data"]
    seed = int(training["seed"]) + fold_index
    set_seed(seed, training.get("deterministic", True))
    feature_mode = data.get("feature_mode", "legacy4")
    feature_stats = fit_rich_feature_stats(train_records) if feature_mode == "rich16" else None
    device = torch.device(training["device"] if torch.cuda.is_available() else "cpu")

    def loader(recs, shuffle, augmentation=None):
        return DataLoader(
            ForceWindowDataset(recs, cfg["model"]["num_classes"], feature_mode, feature_stats, augmentation),
            batch_size=training["batch_size"],
            shuffle=shuffle,
            num_workers=training.get("num_workers", 0),
            pin_memory=torch.cuda.is_available(),
        )

    train_loader = loader(train_records, True, data.get("train_augmentation"))
    val_loader = loader(val_records, False)
    test_loader = loader(test_records, False)
    model = make_model(cfg, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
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
    manifest = {
        "protocol": "outer LOSO; within-training-subject chronological-purged validation",
        "held_out_test_subject": held_out,
        "train_subjects": train_subjects,
        "subject_overlap_train_test": [],
        "normalization_fit_scope": "training windows of the five non-held-out subjects only",
        "class_weight_fit_scope": "training windows of the five non-held-out subjects only",
        "test_scope": "all eligible chronological-purged windows of held-out subject",
        "excluded_tail_policy": data.get("exclude_tail_from", {}),
        "window_size": data["window_size"],
        "stride": data["stride"],
        "purge_frames": data.get("purge_frames"),
        "feature_mode": feature_mode,
        "seed": seed,
        "parameter_count": parameter_count,
        "windows": {"train": len(train_records), "validation": len(val_records), "test": len(test_records)},
        "class_counts": {
            name: dict(sorted(Counter(record["state"] for record in recs).items()))
            for name, recs in (("train", train_records), ("validation", val_records), ("test", test_records))
        },
    }
    write_json(fold_dir / "split_manifest.json", manifest)
    write_json(fold_dir / "feature_stats.json", portable_stats(feature_stats))

    checkpoint = fold_dir / "best.pt"
    best_f1, best_accuracy, stale = -1.0, -1.0, 0
    history = {"train_loss": [], "val_f1": [], "val_acc": [], "learning_rate": []}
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
        avg_loss = total_loss / max(len(train_loader), 1)
        history["train_loss"].append(avg_loss)
        history["val_f1"].append(float(val_metrics["f1"]))
        history["val_acc"].append(float(val_metrics["accuracy"]))
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        print(
            f"phase=inner_validation held_out={held_out} epoch={epoch} loss={avg_loss:.6f} "
            f"val_accuracy={val_metrics['accuracy']:.6f} val_macro_f1={val_metrics['f1']:.6f}",
            flush=True,
        )
        score = (float(val_metrics["f1"]), float(val_metrics["accuracy"]))
        if score > (best_f1, best_accuracy):
            best_f1, best_accuracy, stale = score[0], score[1], 0
            torch.save({
                "model": model.state_dict(),
                "cfg": cfg,
                "manifest": manifest,
                "feature_stats": portable_stats(feature_stats),
                "epoch": epoch,
                "best_val_macro_f1": best_f1,
                "best_val_accuracy": best_accuracy,
                "parameter_count": parameter_count,
            }, checkpoint)
        else:
            stale += 1
            if stale >= int(training["early_stopping_patience"]):
                break

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    # This is the only point at which the held-out participant is inferred.
    test_opened_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    y_true, y_pred, test_metrics, report, names = evaluate(model, test_loader, device, cfg)
    per_class = compute_per_class_metrics(y_true, y_pred)
    save_confusion_matrix_svg(test_metrics["confusion_matrix"], names, str(fold_dir / "confusion_matrix.svg"))
    save_per_class_bars_svg(per_class, names, str(fold_dir / "per_class_metrics.svg"))
    save_training_curves_svg(history, str(fold_dir / "training_curves.svg"))
    result = {
        "manifest": manifest,
        "best_epoch": int(state["epoch"]),
        "best_validation_accuracy": float(state["best_val_accuracy"]),
        "best_validation_macro_f1": float(state["best_val_macro_f1"]),
        "test_opened_at": test_opened_at,
        "test_used_for_selection": False,
        "test_metrics": {key: float(test_metrics[key]) for key in METRIC_KEYS},
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
        "elapsed_seconds": time.time() - started,
    }
    write_json(fold_dir / "result.json", result)
    print(
        f"phase=outer_test held_out={held_out} accuracy={test_metrics['accuracy']:.6f} "
        f"macro_f1={test_metrics['f1']:.6f} windows={len(y_true)}",
        flush=True,
    )
    return result


def write_hash_manifest(root):
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.csv":
            rows.append({"relative_path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    with open(root / "sha256_manifest.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=("relative_path", "size_bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    plan = {
        "protocol": "six-fold outer LOSO",
        "recipe": str(Path(args.config).resolve()),
        "recipe_sha256": sha256(args.config),
        "subjects": cfg["data"]["subjects"],
        "per_fold": "five subjects: chronological train for fitting and chronological validation for early stopping; sixth subject: all eligible windows for test only",
        "feature_stats": "fit independently in each fold from the five-subject training records only",
        "test_used_for_selection": False,
    }
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    root = Path(args.output).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty LOSO output: {root}")
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "LOSO_PROTOCOL.json", plan)
    write_json(root / "environment.json", {
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    })
    records = load_all_records(cfg)
    results = [train_fold(cfg, records, subject, index, root) for index, subject in enumerate(cfg["data"]["subjects"])]
    rows = [{
        "held_out_subject": result["manifest"]["held_out_test_subject"],
        "best_epoch": result["best_epoch"],
        "validation_macro_f1": result["best_validation_macro_f1"],
        "accuracy": result["test_metrics"]["accuracy"],
        "macro_precision": result["test_metrics"]["precision"],
        "macro_recall": result["test_metrics"]["recall"],
        "macro_f1": result["test_metrics"]["f1"],
        "test_windows": len(result["y_true"]),
    } for result in results]
    with open(root / "per_subject_metrics.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "complete",
        "protocol": plan,
        "folds": rows,
        "mean": {key: float(np.mean([result["test_metrics"][key] for result in results])) for key in METRIC_KEYS},
        "sample_std": {key: float(np.std([result["test_metrics"][key] for result in results], ddof=1)) for key in METRIC_KEYS},
        "minimum_subject_macro_f1": float(min(result["test_metrics"]["f1"] for result in results)),
    }
    write_json(root / "loso_summary.json", summary)
    count = write_hash_manifest(root)
    print(
        f"phase=complete mean_accuracy={summary['mean']['accuracy']:.6f} "
        f"mean_macro_f1={summary['mean']['f1']:.6f} hashed_files={count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
