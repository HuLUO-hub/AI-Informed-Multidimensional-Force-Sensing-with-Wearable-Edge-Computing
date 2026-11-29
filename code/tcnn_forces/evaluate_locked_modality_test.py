"""Audit all locked refits, then perform the one-shot formal modality test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from dataset import ForceWindowDataset
from metrics import compute_metrics, compute_per_class_metrics, save_confusion_matrix_svg, save_per_class_bars_svg
from train_modality_ablation import MaskedPhysicalChannels, VARIANTS
from train_personalized import build_subject_records, make_model, predict


METRICS = ("accuracy", "precision", "recall", "f1")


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


def exact_p(x, y):
    difference = x - y
    method = "exact" if np.all(difference != 0) else "auto"
    return float(wilcoxon(x, y, alternative="two-sided", method=method).pvalue)


def effect(x, y):
    delta = (x - y) * 100
    return {
        "mean_difference_percentage_points": float(delta.mean()),
        "sample_std_difference_percentage_points": float(delta.std(ddof=1)),
        "median_difference_percentage_points": float(np.median(delta)),
        "positive_equal_negative_subjects": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
        "wilcoxon_two_sided_exact_p": exact_p(x, y),
    }


def holm_two(first, second):
    values = [first, second]; order = np.argsort(values); adjusted = [0.0, 0.0]; running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (2 - rank) * values[index])); adjusted[index] = running
    return adjusted


def locate_checkpoint(roots, variant, subject):
    matches = [root / variant / subject / "refit.pt" for root in roots if (root / variant / subject / "refit.pt").is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one checkpoint for {variant}/{subject}, found {matches}")
    return matches[0]


def write_hash_manifest(root):
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.csv":
            rows.append({"relative_path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    with (root / "sha256_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--locked-plan", required=True)
    parser.add_argument("--refit-roots", required=True, help="Comma-separated refit output roots")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    plan = read_json(args.locked_plan); plan_hash = sha256(args.locked_plan)
    if plan["status"] != "locked_before_formal_test" or plan["test_predictions_generated"] is not False:
        raise ValueError("Invalid locked plan")
    if sha256(args.config) != plan["config_sha256"]:
        raise ValueError("Config hash mismatch")
    roots = [Path(item.strip()).resolve() for item in args.refit_roots.split(",") if item.strip()]
    checkpoints, audit_rows = {}, []
    for variant, variant_plan in plan["variants"].items():
        locked_by_subject = {row["subject"]: row for row in variant_plan["subjects"]}
        for subject in plan["subjects"]:
            path = locate_checkpoint(roots, variant, subject)
            state = torch.load(path, map_location="cpu", weights_only=False)
            locked = locked_by_subject[subject]
            checks = {
                "variant": state["variant"] == variant,
                "subject": state["subject"] == subject,
                "epochs": int(state["refit_epochs"]) == int(locked["best_epoch"]),
                "plan_hash": state["locked_plan_sha256"] == plan_hash,
                "validation_hash": state["validation_result_sha256"] == locked["validation_result_sha256"],
                "parameter_count": int(state["parameter_count"]) == 34631,
                "test_unopened": state["manifest"]["test_predictions_generated"] is False,
                "no_raw_frame_overlap": state["manifest"]["raw_frame_intersection_train_plus_validation_vs_test"] == 0,
            }
            if not all(checks.values()):
                raise RuntimeError(f"Checkpoint audit failed for {path}: {checks}")
            checkpoints[(variant, subject)] = path
            audit_rows.append({"variant": variant, "subject": subject, "checkpoint": str(path), "sha256": sha256(path), **checks})
    if len(checkpoints) != 54:
        raise RuntimeError(f"Expected 54 audited checkpoints, found {len(checkpoints)}")

    audit = {
        "status": "all_refits_complete_and_audited",
        "checkpoint_count": len(checkpoints), "locked_plan_sha256": plan_hash,
        "formal_test_opened": False, "rows": audit_rows,
    }
    if args.audit_only:
        print(json.dumps({"status": audit["status"], "checkpoint_count": len(checkpoints), "formal_test_opened": False}, indent=2))
        return

    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty formal-test output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "ALL_REFITS_COMPLETE.json", audit)
    opened_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    write_json(output / "FORMAL_TEST_OPENED.json", {
        "opened_at": opened_at, "checkpoint_count": 54, "locked_plan_sha256": plan_hash,
        "test_used_for_model_selection": False, "post_test_tuning_permitted": False,
    })
    print(f"phase=formal_test_opened at={opened_at} checkpoints=54", flush=True)

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    results = []
    records_cache = {subject: build_subject_records(cfg, subject)[2] for subject in plan["subjects"]}
    for variant in plan["variants"]:
        for subject in plan["subjects"]:
            path = checkpoints[(variant, subject)]
            state = torch.load(path, map_location=device, weights_only=False)
            model = make_model(cfg, device); model.load_state_dict(state["model"])
            stats = {key: np.asarray(value, dtype=np.float32) for key, value in state["feature_stats"].items()}
            base = ForceWindowDataset(records_cache[subject], cfg["model"]["num_classes"], cfg["data"]["feature_mode"], stats)
            dataset = MaskedPhysicalChannels(base, VARIANTS[variant])
            loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=False,
                                num_workers=cfg["training"].get("num_workers", 0), pin_memory=torch.cuda.is_available())
            y_true, y_pred = predict(model, loader, device, cfg["model"]["multi_task"])
            metrics = compute_metrics(y_true, y_pred); per_class = compute_per_class_metrics(y_true, y_pred)
            names = [f"Class{index + 1}" for index in range(cfg["model"]["num_classes"])]
            subject_dir = output / variant / subject; subject_dir.mkdir(parents=True, exist_ok=True)
            save_confusion_matrix_svg(metrics["confusion_matrix"], names, str(subject_dir / "test_confusion_matrix.svg"))
            save_per_class_bars_svg(per_class, names, str(subject_dir / "test_per_class_metrics.svg"))
            result = {
                "variant": variant, "subject": subject, "formal_test": True,
                "test_used_for_model_selection": False, "post_test_tuning_permitted": False,
                "refit_checkpoint": str(path), "refit_checkpoint_sha256": sha256(path),
                "refit_epochs": int(state["refit_epochs"]), "test_windows": len(y_true),
                "test_metrics": {key: float(metrics[key]) for key in METRICS},
                "classification_report": classification_report(y_true, y_pred, labels=list(range(len(names))), target_names=names,
                                                               output_dict=True, zero_division=0),
                "y_true": y_true, "y_pred": y_pred,
            }
            write_json(subject_dir / "test_result.json", result); results.append(result)
            print(f"phase=test variant={variant} subject={subject} accuracy={metrics['accuracy']:.6f} macro_f1={metrics['f1']:.6f}", flush=True)

    matrix = {}
    for variant in plan["variants"]:
        selected = [r for r in results if r["variant"] == variant]
        matrix[variant] = {
            "subjects": 6,
            "mean_test_accuracy": float(np.mean([r["test_metrics"]["accuracy"] for r in selected])),
            "sample_std_test_accuracy": float(np.std([r["test_metrics"]["accuracy"] for r in selected], ddof=1)),
            "mean_test_macro_f1": float(np.mean([r["test_metrics"]["f1"] for r in selected])),
            "sample_std_test_macro_f1": float(np.std([r["test_metrics"]["f1"] for r in selected], ddof=1)),
        }
    by_key = {(r["variant"], r["subject"]): r for r in results}
    contrasts = {}
    for metric in ("accuracy", "f1"):
        arr = {variant: np.array([by_key[(variant, s)]["test_metrics"][metric] for s in plan["subjects"]]) for variant in plan["variants"]}
        primary_shear = effect(arr["full"], arr["pressure_bilateral"])
        primary_fusion = effect(arr["full"], (arr["left_full"] + arr["right_full"]) / 2)
        adjusted = holm_two(primary_shear["wilcoxon_two_sided_exact_p"], primary_fusion["wilcoxon_two_sided_exact_p"])
        primary_shear["holm_adjusted_p_across_two_primary_contrasts"] = adjusted[0]
        primary_fusion["holm_adjusted_p_across_two_primary_contrasts"] = adjusted[1]
        contrasts[metric] = {
            "primary_full_minus_pressure_bilateral": primary_shear,
            "primary_full_minus_unilateral_average": primary_fusion,
            "secondary_shear_bilateral_minus_pressure_bilateral": effect(arr["shear_bilateral"], arr["pressure_bilateral"]),
            "secondary_left_full_minus_left_pressure": effect(arr["left_full"], arr["left_pressure"]),
            "secondary_right_full_minus_right_pressure": effect(arr["right_full"], arr["right_pressure"]),
            "secondary_pressure_bilateral_minus_unilateral_average": effect(arr["pressure_bilateral"], (arr["left_pressure"] + arr["right_pressure"]) / 2),
            "secondary_shear_bilateral_minus_unilateral_average": effect(arr["shear_bilateral"], (arr["left_shear"] + arr["right_shear"]) / 2),
        }
    rows = [{"variant": r["variant"], "subject": r["subject"], "accuracy": r["test_metrics"]["accuracy"],
             "macro_precision": r["test_metrics"]["precision"], "macro_recall": r["test_metrics"]["recall"],
             "macro_f1": r["test_metrics"]["f1"], "test_windows": r["test_windows"]} for r in results]
    with (output / "per_subject_formal_test_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {
        "status": "complete", "opened_at": opened_at,
        "completed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "locked_plan": str(Path(args.locked_plan).resolve()), "locked_plan_sha256": plan_hash,
        "test_used_for_model_selection": False, "post_test_tuning_permitted": False,
        "matrix": matrix, "contrasts": contrasts,
        "statistical_note": "Subject is the unit (n=6); report paired effect sizes and direction with exact two-sided p values.",
    }
    write_json(output / "formal_modality_test_summary.json", summary)
    count = write_hash_manifest(output)
    print(f"phase=complete variants=9 subjects=6 hashed_files={count}", flush=True)


if __name__ == "__main__":
    main()
