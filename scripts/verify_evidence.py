import csv
import hashlib
import math
import zipfile
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_examples():
    folder = ROOT / "examples"
    model = ROOT / "models/S1"
    card = json.loads((model / "model_card.json").read_text(encoding="utf-8"))
    assert (
        hashlib.sha256((model / "c1_rich16.onnx").read_bytes()).hexdigest()
        == card["model_sha256"]
    )
    forces = read("examples/S1_force_sequences.csv")
    labels = {
        r["class_id"]: r["class_label"] for r in read("examples/class_labels.csv")
    }
    assert set(labels) == set("1234567")

    def key(row):
        return row["subject"], row["class_id"], row["archived_file_index"]

    index = {key(r): r for r in forces}
    assert len(index) == len(forces) == 840
    for c in labels:
        rows = [r for r in forces if r["class_id"] == c]
        assert [int(r["sequence_index"]) for r in rows] == list(range(120))
        assert all(r["class_label"] == labels[c] and r["subject"] == "S1" for r in rows)
        assert all(
            math.isfinite(float(r[k]))
            for r in rows
            for k in card["physical_channel_order"]
        )
    pairs = read("examples/image_pairs.csv")
    assert len(pairs) == len({key(r) for r in pairs}) == 48
    archives = {r["archive"] for r in pairs}
    assert len(archives) == 2
    for name in archives:
        with zipfile.ZipFile(folder / name) as archive:
            paths = set()
            for row in pairs:
                if row["archive"] != name:
                    continue
                assert index[key(row)]["class_label"] == row["class_label"]
                for side in ("L", "R"):
                    path = row[side + "_path"]
                    paths.add(path)
                    assert (
                        hashlib.sha256(archive.read(path)).hexdigest()
                        == row[side + "_sha256"]
                    ), path
            assert len(paths) == 48 and paths == {
                i.filename for i in archive.infolist() if not i.is_dir()
            }
    print(
        "PASS: model checksum, 840 force rows, 48 bilateral pairs and 96 image checksums."
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification checks.")
    verify_examples()
    report = {}
    for name, expected_n, expected_mean in [
        ("subject_specific", 964, 93.27897584938368),
        ("loso", 7986, 41.932611985700056),
    ]:
        groups = defaultdict(list)
        rows = read("results/" + name + "_predictions.csv")
        for row in rows:
            subject = row.get("subject_alias", row.get("subject"))
            groups[subject].append(
                int(row["true_class_id"] == row["predicted_class_id"])
            )
        values = [100 * st.mean(v) for v in groups.values()]
        assert len(rows) == expected_n and len(groups) == 6
        assert abs(st.mean(values) - expected_mean) < 1e-8
        report[name] = dict(
            n=len(rows),
            correct=sum(map(sum, groups.values())),
            mean=st.mean(values),
            sd=st.stdev(values),
        )
    counts = read("results/frame_window_counts.csv")
    totals = {
        k: sum(int(r[k]) for r in counts)
        for k in [
            "legacy_windows",
            "retained_unsplit_windows",
            "train_windows",
            "val_windows",
            "test_windows",
        ]
    }
    assert list(totals.values()) == [8782, 8731, 6060, 962, 964]
    report["window_accounting"] = totals
    for filename in ["chronological_windows.csv", "temporal_block_windows.csv"]:
        groups = defaultdict(lambda: defaultdict(set))
        rows = read("splits/" + filename)
        for r in rows:
            key = (r["subject"], r.get("repeat", ""), r["class_id"])
            start, end = int(r["start_frame"]), int(r["end_frame_exclusive"])
            assert end - start == 24
            groups[key][r["split"]].update(range(start, end))
        for g in groups.values():
            assert not (
                g["train"] & g["test"] or g["train"] & g["val"] or g["val"] & g["test"]
            )
        report[filename] = dict(windows=len(rows), groups=len(groups), shared_frames=0)
    rows = read("results/ablation_predictions.csv")
    runs = defaultdict(list)
    for r in rows:
        runs[(r["variant"], r["subject"], r["repeat"])].append(
            int(r["true_class_id"] == r["predicted_class_id"])
        )
    assert len(runs) == 162 and all(len(v) == 140 for v in runs.values())
    subjects = defaultdict(list)
    for (variant, subject, repeat), v in runs.items():
        subjects[(variant, subject)].append(st.mean(v))
    variants = defaultdict(list)
    for (variant, subject), values in subjects.items():
        assert len(values) == 3
        variants[variant].append(100 * st.mean(values))
    report["ablation"] = {
        k: dict(mean=st.mean(v), sd=st.stdev(v)) for k, v in variants.items()
    }
    assert abs(report["ablation"]["full"]["mean"] - 86.34920634920636) < 1e-8
    report["scope"] = (
        "Derived-record verification only; no retraining or acquisition authentication."
    )
    summary = read("results/nine_condition_summary.csv")
    assert len(summary) == len(variants) == 9
    for row in summary:
        for field in ("mean", "sd"):
            assert math.isclose(
                report["ablation"][row["variant"]][field],
                100 * float(row["accuracy_" + field]),
                abs_tol=1e-8,
            )
    archived = json.loads(
        (ROOT / "provenance/verification.json").read_text(encoding="utf-8")
    )
    for section, values in report.items():
        if section == "scope":
            continue
        for key, value in values.items():
            old = archived[section][key]
            if isinstance(value, dict):
                assert all(
                    math.isclose(v, old[k], abs_tol=1e-8) for k, v in value.items()
                ), key
            else:
                assert math.isclose(value, old, abs_tol=1e-8), key
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
