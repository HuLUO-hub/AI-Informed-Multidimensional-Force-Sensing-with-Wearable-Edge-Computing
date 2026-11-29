"""Refit locked C1 modality-ablation models without opening the test set."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import ForceWindowDataset, fit_rich_feature_stats
from losses import MultiTaskLossStable, SingleTaskLoss
from train_modality_ablation import MaskedPhysicalChannels, VARIANTS
from train_personalized import build_subject_records, make_class_weights, make_model, set_seed


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_stats(stats):
    return None if stats is None else {key: np.asarray(value).tolist() for key, value in stats.items()}


def record_frames(records):
    frames = set()
    for record in records:
        frames.update((int(record["state"]), index) for index in range(*record["range"]))
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--locked-plan", required=True)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    plan = read_json(args.locked_plan)
    plan_hash = sha256(args.locked_plan)
    if plan["status"] != "locked_before_formal_test" or plan["test_predictions_generated"] is not False:
        raise ValueError("Locked plan is not an unopened formal-test plan")
    if sha256(args.config) != plan["config_sha256"]:
        raise ValueError("Configuration hash differs from the locked plan")
    if cfg["data"].get("train_augmentation", {}).get("enabled", False):
        raise ValueError("Locked C1 refit must not enable training augmentation")
    variants = [name.strip() for name in args.variants.split(",") if name.strip()]
    if not variants or any(name not in plan["variants"] for name in variants):
        raise ValueError(f"Unknown variant selection: {variants}")

    execution = {
        "phase": "refit only; formal test remains unopened",
        "variants": variants,
        "subjects": plan["subjects"],
        "checkpoint_count_expected": len(variants) * len(plan["subjects"]),
        "locked_plan": str(Path(args.locked_plan).resolve()),
        "locked_plan_sha256": plan_hash,
        "config_sha256": plan["config_sha256"],
        "test_predictions_generated": False,
    }
    if args.plan_only:
        print(json.dumps(execution, indent=2))
        return

    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty refit output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "REFIT_EXECUTION_PLAN.json", execution)
    write_json(output / "environment.json", {
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "numpy": np.__version__, "sklearn": sklearn.__version__, "command": " ".join(sys.argv),
    })

    training, data = cfg["training"], cfg["data"]
    feature_mode = data.get("feature_mode", "legacy4")
    if feature_mode != "rich16":
        raise ValueError("Registered modality mask requires rich16 features")
    device = torch.device(training["device"] if torch.cuda.is_available() else "cpu")
    completed = []
    for variant in variants:
        locked_by_subject = {row["subject"]: row for row in plan["variants"][variant]["subjects"]}
        for subject_index, subject in enumerate(plan["subjects"]):
            locked = locked_by_subject[subject]
            subject_dir = output / variant / subject
            subject_dir.mkdir(parents=True, exist_ok=False)
            seed = int(training["seed"]) + subject_index
            set_seed(seed, training.get("deterministic", True))
            train_records, val_records, test_records, manifest = build_subject_records(cfg, subject)
            union_records = train_records + val_records
            overlap = len(record_frames(union_records) & record_frames(test_records))
            if overlap:
                raise RuntimeError(f"Raw-frame leakage for {subject}: {overlap}")
            feature_stats = fit_rich_feature_stats(union_records)
            base = ForceWindowDataset(
                union_records, cfg["model"]["num_classes"], feature_mode, feature_stats,
                data.get("train_augmentation"),
            )
            dataset = MaskedPhysicalChannels(base, VARIANTS[variant])
            loader = DataLoader(
                dataset, batch_size=training["batch_size"], shuffle=True,
                num_workers=training.get("num_workers", 0), pin_memory=torch.cuda.is_available(),
            )
            model = make_model(cfg, device)
            class_weights = make_class_weights(
                union_records, cfg["model"]["num_classes"], training.get("class_weighting", "none"), device,
            )
            criterion = (
                MultiTaskLossStable(cfg["model"]["num_classes"], float(training.get("label_smoothing", 0.05)))
                if cfg["model"]["multi_task"]
                else SingleTaskLoss(float(training.get("label_smoothing", 0.05)), class_weights)
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"])
            )
            history, started = [], time.time()
            epochs = int(locked["best_epoch"])
            for epoch in range(1, epochs + 1):
                model.train(); total_loss = 0.0
                for batch in loader:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(batch["x"].to(device))
                    targets = batch["y_multi"].to(device) if cfg["model"]["multi_task"] else batch["y"].to(device)
                    loss = criterion(logits, targets)["total"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
                    optimizer.step(); total_loss += float(loss.detach())
                average_loss = total_loss / max(len(loader), 1)
                history.append({"epoch": epoch, "train_loss": average_loss})
                print(f"phase=refit variant={variant} subject={subject} epoch={epoch}/{epochs} loss={average_loss:.6f}", flush=True)

            refit_manifest = deepcopy(manifest)
            refit_manifest.update({
                "experiment": "locked C1 modality formal refit", "variant": variant,
                "kept_physical_indices": list(VARIANTS[variant]),
                "fit_scope": "original train plus validation", "test_predictions_generated": False,
                "raw_frame_intersection_train_plus_validation_vs_test": overlap,
                "windows": {**manifest["windows"], "train_plus_validation": len(union_records)},
            })
            checkpoint = subject_dir / "refit.pt"
            state = {
                "model": model.state_dict(), "cfg": cfg, "manifest": refit_manifest,
                "feature_stats": portable_stats(feature_stats), "variant": variant,
                "subject": subject, "refit_epochs": epochs, "seed": seed,
                "locked_plan_sha256": plan_hash,
                "validation_result_sha256": locked["validation_result_sha256"],
                "scheduler_used": False, "early_stopping_used": False,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            }
            torch.save(state, checkpoint)
            write_json(subject_dir / "refit_manifest.json", {
                **refit_manifest, "seed": seed, "refit_epochs": epochs,
                "parameter_count": state["parameter_count"], "locked_plan_sha256": plan_hash,
                "validation_result": locked["validation_result"],
                "validation_result_sha256": locked["validation_result_sha256"],
                "train_plus_validation_class_counts": dict(sorted(Counter(r["state"] for r in union_records).items())),
                "elapsed_seconds": time.time() - started,
            })
            write_json(subject_dir / "feature_stats.json", portable_stats(feature_stats))
            write_json(subject_dir / "training_history.json", history)
            completed.append({"variant": variant, "subject": subject, "checkpoint": str(checkpoint), "sha256": sha256(checkpoint)})

    if len(completed) != execution["checkpoint_count_expected"]:
        raise RuntimeError("Refit checkpoint count mismatch")
    write_json(output / "REFITS_COMPLETE.json", {
        "completed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "test_predictions_generated": False, "checkpoints": completed,
    })
    print(json.dumps({"status": "complete", "checkpoints": len(completed), "test_predictions_generated": False}, indent=2))


if __name__ == "__main__":
    main()
