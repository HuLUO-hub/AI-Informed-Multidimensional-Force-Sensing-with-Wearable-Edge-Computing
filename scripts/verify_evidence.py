import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    report = {}
    for name, expected_n, expected_mean in [('subject_specific', 964, 93.27897584938368), ('loso', 7986, 41.932611985700056)]:
        groups = defaultdict(list)
        rows = read('results/' + name + '_predictions.csv')
        for row in rows:
            subject = row.get('subject_alias', row.get('subject'))
            groups[subject].append(int(row['true_class_id'] == row['predicted_class_id']))
        values = [100 * st.mean(v) for v in groups.values()]
        assert len(rows) == expected_n and len(groups) == 6
        assert abs(st.mean(values) - expected_mean) < 1e-8
        report[name] = dict(n=len(rows), correct=sum(map(sum, groups.values())), mean=st.mean(values), sd=st.stdev(values))
    counts = read('results/frame_window_counts.csv')
    totals = {k: sum(int(r[k]) for r in counts) for k in ['legacy_windows', 'retained_unsplit_windows', 'train_windows', 'val_windows', 'test_windows']}
    assert list(totals.values()) == [8782, 8731, 6060, 962, 964]
    report['window_accounting'] = totals
    for filename in ['chronological_windows.csv', 'temporal_block_windows.csv']:
        groups = defaultdict(lambda: defaultdict(set))
        rows = read('splits/' + filename)
        for r in rows:
            key = (r['subject'], r.get('repeat', ''), r['class_id'])
            start, end = int(r['start_frame']), int(r['end_frame_exclusive'])
            assert end-start == 24
            groups[key][r['split']].update(range(start, end))
        for g in groups.values():
            assert not (g['train'] & g['test'] or g['train'] & g['val'] or g['val'] & g['test'])
        report[filename] = dict(windows=len(rows), groups=len(groups), shared_frames=0)
    rows = read('results/ablation_predictions.csv')
    runs = defaultdict(list)
    for r in rows:
        runs[(r['variant'], r['subject'], r['repeat'])].append(int(r['true_class_id']==r['predicted_class_id']))
    assert len(runs) == 162 and all(len(v)==140 for v in runs.values())
    subjects = defaultdict(list)
    for (variant, subject, repeat), v in runs.items():
        subjects[(variant, subject)].append(st.mean(v))
    variants = defaultdict(list)
    for (variant, subject), values in subjects.items():
        assert len(values)==3
        variants[variant].append(100*st.mean(values))
    report['ablation'] = {k:dict(mean=st.mean(v), sd=st.stdev(v)) for k,v in variants.items()}
    assert abs(report['ablation']['full']['mean']-86.34920634920636)<1e-8
    report['scope'] = 'Derived-record verification only; no retraining or acquisition authentication.'
    (ROOT/'provenance/verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
