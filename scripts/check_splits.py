"""Reconstruct archived split membership from counts without reading force data."""

import csv
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import strict_repeated_block_ablation as blocks
import dataset
from train_personalized import build_subject_records


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(rows, filename, fields):
    reference = Counter(
        tuple(row[key] for key in fields) for row in read("splits/" + filename)
    )
    actual = Counter(tuple(map(str, row)) for row in rows)
    if actual != reference:
        raise ValueError(
            f"{filename}: {sum((reference-actual).values())} missing and {sum((actual-reference).values())} unexpected windows"
        )
    print(f"PASS: {len(rows)} windows match {filename}")


def main():
    cfg = blocks.load_cfg(ROOT / "configs/c1.yaml")
    counts = {
        (row["subject"], int(row["class_id"])): int(row["archived_aligned_frames"])
        for row in read("results/frame_window_counts.csv")
    }

    def lengths(base, state):
        return {"length_only": range(counts[Path(base).name, state])}

    with (
        TemporaryDirectory() as folder,
        patch.object(dataset, "_collect_state_paths", lengths),
        patch.object(blocks, "_collect_state_paths", lengths),
        patch.object(blocks, "load_scalar_series", return_value=None),
    ):
        cfg["data"].update(root=folder, scalar_cache_dir=None)
        rows = []
        for subject in cfg["data"]["subjects"]:
            Path(folder, subject).mkdir()
            parts = build_subject_records(cfg, subject)
            for split, records in zip(("train", "val", "test"), parts[:3]):
                rows.extend((subject, r["state"], split, *r["range"]) for r in records)
        compare(
            rows,
            "chronological_windows.csv",
            ("subject", "class_id", "split", "start_frame", "end_frame_exclusive"),
        )
        for name in ("original_four", "shear_extension", "unilateral_extension"):
            protocol = blocks.load_protocol(ROOT / f"configs/blocks_{name}.json")
            rows = []
            for i, subject in enumerate(protocol["subjects"]):
                for repeat in protocol["repeats"]:
                    parts, _ = blocks.build_rotating_block_records(
                        cfg, protocol, subject, i, repeat, False
                    )
                    for split, records in parts.items():
                        rows.extend(
                            (
                                subject,
                                repeat["name"],
                                r["state"],
                                r["block_id"],
                                split,
                                *r["range"],
                            )
                            for r in records
                        )
            print(name)
            compare(
                rows,
                "temporal_block_windows.csv",
                (
                    "subject",
                    "repeat",
                    "class_id",
                    "block_id",
                    "split",
                    "start_frame",
                    "end_frame_exclusive",
                ),
            )


if __name__ == "__main__":
    main()
