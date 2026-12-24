"""Run the anonymous force examples; not a held-out accuracy evaluation."""

from pathlib import Path
import csv, json
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]


def rich16(raw, stats):
    diff = np.diff(raw, axis=1, prepend=raw[:, :1])
    eps = 1e-6

    def z(x, mean, std):
        return (x - mean) / (std + eps)

    values = [
        z(
            raw,
            np.asarray(stats["raw_mean"], dtype=np.float32)[:, None],
            np.asarray(stats["raw_std"], dtype=np.float32)[:, None],
        ),
        z(raw, raw.mean(axis=1, keepdims=True), raw.std(axis=1, keepdims=True)),
        z(
            diff,
            np.asarray(stats["diff_mean"], dtype=np.float32)[:, None],
            np.asarray(stats["diff_std"], dtype=np.float32)[:, None],
        ),
        z(diff, diff.mean(axis=1, keepdims=True), diff.std(axis=1, keepdims=True)),
    ]
    return np.concatenate([np.clip(v, -8, 8) for v in values], axis=0).astype(
        np.float32
    )


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = read(ROOT / "examples/S1_force_sequences.csv")
    expected = read(ROOT / "examples/example_predictions.csv")
    stats = json.loads((ROOT / "models/S1/feature_stats.json").read_text())
    session = ort.InferenceSession(
        str(ROOT / "models/S1/c1_rich16.onnx"), providers=["CPUExecutionProvider"]
    )
    actual = []
    for c in range(1, 8):
        rr = [r for r in rows if int(r["class_id"]) == c]
        raw = np.array(
            [
                [float(r[k]) for r in rr]
                for k in ["L_normal_N", "L_shear_N", "R_normal_N", "R_shear_N"]
            ],
            dtype=np.float32,
        )
        for start in range(0, len(rr) - 24 + 1, 5):
            output = session.run(
                None,
                {
                    session.get_inputs()[0].name: rich16(
                        raw[:, start : start + 24], stats
                    )[None]
                },
            )[0]
            actual.append(int(output.argmax()) + 1)
    windows = [(c, start, start + 24) for c in range(1, 8) for start in range(0, 97, 5)]
    recorded = [
        (int(r["class_id"]), int(r["window_start"]), int(r["window_end_exclusive"]))
        for r in expected
    ]
    if recorded != windows or actual != [
        int(r["predicted_class_id"]) for r in expected
    ]:
        raise ValueError(
            "Window indices or predicted classes differ from the S1 reference."
        )
    print(
        f"PASS: {len(actual)} demonstration predictions match. Not a held-out accuracy evaluation."
    )


if __name__ == "__main__":
    main()
