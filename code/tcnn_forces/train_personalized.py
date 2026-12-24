import argparse
import csv
import json
import os
import random
import time
from collections import Counter

import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from dataset import (
    ForceWindowDataset,
    build_personalized_blocked_indices,
    build_personalized_purged_indices,
    fit_rich_feature_stats,
)
from losses import MultiTaskLossStable, SingleTaskLoss
from metrics import (
    compute_metrics,
    compute_per_class_metrics,
    save_confusion_matrix_svg,
    save_per_class_bars_svg,
    save_training_curves_svg,
)
from model import MultiBranchTCNForces, TCNForces


def set_seed(seed, deterministic=True):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_model(cfg, device):
    m = cfg["model"]
    if m.get("architecture", "single_tcn") == "four_branch_tcn":
        if m["in_channels"] != 16:
            raise ValueError("four_branch_tcn requires rich16 input")
        model = MultiBranchTCNForces(
            m["tcn_channels"],
            m["kernel_size"],
            m["dropout"],
            m["num_classes"],
            m.get("pooling", "mean"),
        )
    else:
        model = TCNForces(
            m["in_channels"],
            m["tcn_channels"],
            m["kernel_size"],
            m["dropout"],
            m["num_classes"],
            m["multi_task"],
        )
    return model.to(device)


def predict(model, loader, device, multi_task):
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["x"].to(device))
            probs = torch.sigmoid(logits) if multi_task else torch.softmax(logits, dim=1)
            y_true.extend(batch["y"].tolist())
            y_pred.extend(probs.argmax(1).cpu().tolist())
    return y_true, y_pred


def build_subject_records(cfg, subject):
    d, tc = cfg["data"], cfg["training"]
    raw_exclusions = d.get("exclude_tail_from", {}).get(subject, {})
    state_end_frames = {int(state): int(end) for state, end in raw_exclusions.items()}
    split_strategy = d.get("split_strategy", "chronological_purged")
    common = (
        os.path.join(d["root"], subject),
        d["window_size"],
        d["stride"],
        d.get("max_frames_per_state"),
        d["train_ratio"],
        d["val_ratio"],
    )
    if split_strategy == "blocked_purged":
        train_records, val_records, test_records = build_personalized_blocked_indices(
            *common,
            d["block_span"],
            d["block_gap"],
            tc["seed"],
            d.get("scalar_cache_dir"),
            state_end_frames,
        )
        strategy_text = "purged non-overlapping temporal blocks assigned before windowing"
    elif split_strategy == "chronological_purged":
        train_records, val_records, test_records = build_personalized_purged_indices(
            *common,
            d["purge_frames"],
            tc["seed"],
            d.get("scalar_cache_dir"),
            state_end_frames,
        )
        strategy_text = "chronological raw-frame split before windowing with purged boundaries"
    else:
        raise ValueError(f"Unknown split_strategy: {split_strategy}")

    manifest = {
        "subject": subject,
        "strategy": strategy_text,
        "split_strategy": split_strategy,
        "ratios": {
            "train": d["train_ratio"],
            "val": d["val_ratio"],
            "test": 1 - d["train_ratio"] - d["val_ratio"],
        },
        "window_size": d["window_size"],
        "stride": d["stride"],
        "purge_frames": d.get("purge_frames"),
        "block_span": d.get("block_span"),
        "block_gap": d.get("block_gap"),
        "excluded_tail_policy": "exclusive end frame; raw files preserved",
        "excluded_tail_from": {str(state): end for state, end in sorted(state_end_frames.items())},
        "windows": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "class_counts": {
            split: dict(Counter(record["state"] for record in records))
            for split, records in {
                "train": train_records,
                "val": val_records,
                "test": test_records,
            }.items()
        },
        "raw_frame_intersections": {"train_val": 0, "train_test": 0, "val_test": 0},
        "feature_mode": d.get("feature_mode", "legacy4"),
        "class_weighting": tc.get("class_weighting", "none"),
        "train_augmentation": d.get("train_augmentation", {"enabled": False}),
    }
    return train_records, val_records, test_records, manifest


def make_class_weights(train_records, num_classes, mode, device):
    if mode == "none":
        return None
    counts = np.bincount([record["state"] - 1 for record in train_records], minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Cannot weight missing training classes: {counts.tolist()}")
    if mode == "inverse":
        weights = 1.0 / counts
    elif mode == "sqrt_inverse":
        weights = 1.0 / np.sqrt(counts)
    elif mode == "effective_number":
        beta = 0.99
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(f"Unknown class_weighting mode: {mode}")
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_scheduler(optimizer, training_cfg):
    name = training_cfg.get("scheduler", "none")
    if name == "none":
        return None
    if name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(training_cfg.get("scheduler_factor", 0.5)),
            patience=int(training_cfg.get("scheduler_patience", 5)),
            min_lr=float(training_cfg.get("min_learning_rate", 1e-5)),
        )
    raise ValueError(f"Unknown scheduler: {name}")


def evaluate_split(model, loader, device, cfg):
    y_true, y_pred = predict(model, loader, device, cfg["model"]["multi_task"])
    metrics = compute_metrics(y_true, y_pred)
    names = [f"Class{i + 1}" for i in range(cfg["model"]["num_classes"])]
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(names))),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    return y_true, y_pred, metrics, report, names


def verify_checkpoint_manifest(current, saved):
    keys = [
        "subject",
        "split_strategy",
        "window_size",
        "stride",
        "purge_frames",
        "block_span",
        "block_gap",
        "excluded_tail_from",
        "feature_mode",
    ]
    mismatches = {key: (saved.get(key), current.get(key)) for key in keys if saved.get(key) != current.get(key)}
    if mismatches:
        raise ValueError(f"Checkpoint/data manifest mismatch: {mismatches}")


def train_subject(cfg, subject, mode="full"):
    d, tc = cfg["data"], cfg["training"]
    out_dir = os.path.join(cfg["output"]["save_dir"], subject)
    os.makedirs(out_dir, exist_ok=True)
    train_records, val_records, test_records, manifest = build_subject_records(cfg, subject)
    checkpoint = os.path.join(out_dir, "best.pt")
    feature_mode = manifest["feature_mode"]
    feature_stats = fit_rich_feature_stats(train_records) if feature_mode == "rich16" else None
    device = torch.device(tc["device"] if torch.cuda.is_available() else "cpu")
    model = make_model(cfg, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    if mode == "test_only":
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"Missing selected checkpoint: {checkpoint}")
        state = torch.load(checkpoint, map_location=device)
        verify_checkpoint_manifest(manifest, state["manifest"])
        model.load_state_dict(state["model"])
        saved_stats = state.get("feature_stats")
        if saved_stats is not None:
            feature_stats = {key: np.asarray(value, dtype=np.float32) for key, value in saved_stats.items()}
        test_loader = DataLoader(
            ForceWindowDataset(test_records, cfg["model"]["num_classes"], feature_mode, feature_stats),
            batch_size=tc["batch_size"],
            shuffle=False,
            num_workers=tc.get("num_workers", 0),
            pin_memory=torch.cuda.is_available(),
        )
        started = time.time()
        y_true, y_pred, metrics, report, names = evaluate_split(model, test_loader, device, cfg)
        per_class = compute_per_class_metrics(y_true, y_pred)
        save_confusion_matrix_svg(metrics["confusion_matrix"], names, os.path.join(out_dir, "test_confusion_matrix.svg"))
        save_per_class_bars_svg(per_class, names, os.path.join(out_dir, "test_per_class_metrics.svg"))
        result = {
            "manifest": manifest,
            "best_epoch": state["epoch"],
            "best_val_f1": float(state["best_val_f1"]),
            "parameter_count": parameter_count,
            "test_metrics": {key: float(metrics[key]) for key in ["accuracy", "precision", "recall", "f1"]},
            "classification_report": report,
            "y_true": y_true,
            "y_pred": y_pred,
            "elapsed_seconds": time.time() - started,
        }
        with open(os.path.join(out_dir, "test_result.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        return result

    if feature_stats is not None:
        with open(os.path.join(out_dir, "feature_stats.json"), "w", encoding="utf-8") as handle:
            json.dump({key: value.tolist() for key, value in feature_stats.items()}, handle, indent=2)
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    train_dataset = ForceWindowDataset(
        train_records,
        cfg["model"]["num_classes"],
        feature_mode,
        feature_stats,
        d.get("train_augmentation"),
    )
    val_dataset = ForceWindowDataset(val_records, cfg["model"]["num_classes"], feature_mode, feature_stats)
    train_loader = DataLoader(
        train_dataset,
        batch_size=tc["batch_size"],
        shuffle=True,
        num_workers=tc.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=tc["batch_size"],
        shuffle=False,
        num_workers=tc.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )

    class_weights = make_class_weights(
        train_records,
        cfg["model"]["num_classes"],
        tc.get("class_weighting", "none"),
        device,
    )
    if cfg["model"]["multi_task"]:
        criterion = MultiTaskLossStable(cfg["model"]["num_classes"], float(tc.get("label_smoothing", 0.05)))
    else:
        criterion = SingleTaskLoss(float(tc.get("label_smoothing", 0.05)), class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tc["learning_rate"]),
        weight_decay=float(tc["weight_decay"]),
    )
    scheduler = make_scheduler(optimizer, tc)
    best_f1, stale = -1.0, 0
    history = {"train_loss": [], "val_f1": [], "val_acc": [], "learning_rate": []}
    started = time.time()

    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["x"].to(device))
            targets = batch["y_multi"].to(device) if cfg["model"]["multi_task"] else batch["y"].to(device)
            loss = criterion(logits, targets)["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            optimizer.step()
            total_loss += float(loss.detach())

        y_val, pred_val = predict(model, val_loader, device, cfg["model"]["multi_task"])
        val_metrics = compute_metrics(y_val, pred_val)
        average_loss = total_loss / max(len(train_loader), 1)
        history["train_loss"].append(average_loss)
        history["val_f1"].append(float(val_metrics["f1"]))
        history["val_acc"].append(float(val_metrics["accuracy"]))
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        if scheduler is not None:
            scheduler.step(float(val_metrics["f1"]))
        print(
            f"subject={subject} epoch={epoch} loss={average_loss:.4f} "
            f"val_f1={val_metrics['f1']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )
        if val_metrics["f1"] > best_f1:
            checkpoint_stats = {key: value.tolist() for key, value in feature_stats.items()} if feature_stats is not None else None
            best_f1, stale = float(val_metrics["f1"]), 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "manifest": manifest,
                    "feature_stats": checkpoint_stats,
                    "epoch": epoch,
                    "best_val_f1": best_f1,
                    "parameter_count": parameter_count,
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= tc["early_stopping_patience"]:
                break

    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    y_val, pred_val, val_metrics, val_report, names = evaluate_split(model, val_loader, device, cfg)
    val_per_class = compute_per_class_metrics(y_val, pred_val)
    save_confusion_matrix_svg(val_metrics["confusion_matrix"], names, os.path.join(out_dir, "validation_confusion_matrix.svg"))
    save_per_class_bars_svg(val_per_class, names, os.path.join(out_dir, "validation_per_class_metrics.svg"))
    save_training_curves_svg(history, os.path.join(out_dir, "training_curves.svg"))
    validation_result = {
        "manifest": manifest,
        "best_epoch": state["epoch"],
        "best_val_f1": float(best_f1),
        "parameter_count": parameter_count,
        "validation_metrics": {key: float(val_metrics[key]) for key in ["accuracy", "precision", "recall", "f1"]},
        "classification_report": val_report,
        "y_true": y_val,
        "y_pred": pred_val,
        "history": history,
        "elapsed_seconds": time.time() - started,
    }
    with open(os.path.join(out_dir, "validation_result.json"), "w", encoding="utf-8") as handle:
        json.dump(validation_result, handle, indent=2)
    if mode == "validation_only":
        return validation_result

    test_loader = DataLoader(
        ForceWindowDataset(test_records, cfg["model"]["num_classes"], feature_mode, feature_stats),
        batch_size=tc["batch_size"],
        shuffle=False,
        num_workers=tc.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )
    y_true, y_pred, test_metrics, test_report, names = evaluate_split(model, test_loader, device, cfg)
    test_per_class = compute_per_class_metrics(y_true, y_pred)
    save_confusion_matrix_svg(test_metrics["confusion_matrix"], names, os.path.join(out_dir, "test_confusion_matrix.svg"))
    save_per_class_bars_svg(test_per_class, names, os.path.join(out_dir, "test_per_class_metrics.svg"))
    result = {
        **validation_result,
        "test_metrics": {key: float(test_metrics[key]) for key in ["accuracy", "precision", "recall", "f1"]},
        "test_classification_report": test_report,
        "test_y_true": y_true,
        "test_y_pred": y_pred,
    }
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def write_validation_summary(results, root):
    rows = [
        {
            "subject": result["manifest"]["subject"],
            "best_epoch": result["best_epoch"],
            "parameter_count": result["parameter_count"],
            "validation_accuracy": result["validation_metrics"]["accuracy"],
            "validation_macro_precision": result["validation_metrics"]["precision"],
            "validation_macro_recall": result["validation_metrics"]["recall"],
            "validation_macro_f1": result["validation_metrics"]["f1"],
            "validation_windows": result["manifest"]["windows"]["val"],
        }
        for result in results
    ]
    metrics = [result["validation_metrics"] for result in results]
    summary = {
        "selection_data": "validation only; test predictions were not generated",
        "strategy": results[0]["manifest"]["strategy"],
        "subjects": rows,
        "mean": {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]},
        "sample_std": {key: float(np.std([metric[key] for metric in metrics], ddof=1)) for key in metrics[0]},
        "minimum_subject_macro_f1": float(min(metric["f1"] for metric in metrics)),
    }
    with open(os.path.join(root, "validation_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(root, "per_subject_validation_metrics.csv"), "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_test_summary(results, root):
    rows = [
        {
            "subject": result["manifest"]["subject"],
            "best_epoch": result["best_epoch"],
            "best_val_f1": result["best_val_f1"],
            "parameter_count": result["parameter_count"],
            "accuracy": result["test_metrics"]["accuracy"],
            "macro_precision": result["test_metrics"]["precision"],
            "macro_recall": result["test_metrics"]["recall"],
            "macro_f1": result["test_metrics"]["f1"],
            "test_windows": result["manifest"]["windows"]["test"],
        }
        for result in results
    ]
    metrics = [result["test_metrics"] for result in results]
    summary = {
        "strategy": results[0]["manifest"]["strategy"],
        "subjects": rows,
        "mean_validation_macro_f1": float(np.mean([result["best_val_f1"] for result in results])),
        "mean": {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]},
        "sample_std": {key: float(np.std([metric[key] for metric in metrics], ddof=1)) for key in metrics[0]},
    }
    with open(os.path.join(root, "test_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(root, "per_subject_test_metrics.csv"), "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "c1.yaml"))
    parser.add_argument("--subject", default=None)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--validation-only", action="store_true")
    mode_group.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    mode = "validation_only" if args.validation_only else "test_only" if args.test_only else "full"
    configured_subjects = cfg["data"]["subjects"]
    subjects = [args.subject] if args.subject else configured_subjects
    results = []
    for subject in subjects:
        if subject not in configured_subjects:
            raise ValueError(f"Subject {subject!r} is not listed in the configuration")
        subject_seed_offset = configured_subjects.index(subject)
        set_seed(
            cfg["training"]["seed"] + subject_seed_offset,
            cfg["training"].get("deterministic", True),
        )
        results.append(train_subject(cfg, subject, mode))

    if not args.subject:
        root = cfg["output"]["save_dir"]
        os.makedirs(root, exist_ok=True)
        if mode == "validation_only":
            write_validation_summary(results, root)
        else:
            write_test_summary(results, root)


if __name__ == "__main__":
    main()
