"""Adds summary entries computed from the per-image records to the metrics of a result JSON.

Input: result JSON.
Output: the same JSON with the added entries.
"""
import glob
import json
import os
import sys

DERIVED_NOTE = {
    'ideal_side_info': 'per_image[*][m].ideal_side_info (decoded with exact side info). Latency = mean of ntscc_actual_channel_use',
    'no_repair': 'per_image[*][m].no_repair (no repair of CRC-failed patches). Same transmitted amount as the main result',
}


def _summary(entries, sub, use_actual_cu):
    """entries: per-image method entries."""
    n = len(entries)
    top1 = sum(bool(e.get(sub, e)['top1_correct']) for e in entries)
    top5 = sum(bool(e.get(sub, e)['top5_correct']) for e in entries)
    d = {'top1_correct': top1, 'top5_correct': top5,
         'top1_accuracy': top1 / n * 100, 'top5_accuracy': top5 / n * 100,
         'avg_confidence': None}

    def mean_of(key):
        v = [e[key] for e in entries if e.get(key) is not None]
        return (sum(v) / len(v)) if v else None

    bit_fields = () if use_actual_cu else (('total_bits', 'total_bits', 'avg_bits_kb'),
                                           ('channel_bits', 'total_channel_bits', 'avg_channel_bits_kb'),
                                           ('qmap_bits', 'total_qmap_bits', 'avg_qmap_kb'))
    if use_actual_cu:
        d.update(total_bits=None, total_channel_bits=None, total_qmap_bits=None)
    for src, dst, kb in bit_fields:
        m = mean_of(src)
        d[dst] = m if m is not None else 0.0
        if m is not None:
            d[kb] = m / (8 * 1024)
    cu = mean_of('ntscc_actual_channel_use' if use_actual_cu else 'channel_use')
    d['total_channel_use'] = cu if cu is not None else 0.0
    if cu is not None:
        d['avg_channel_use'] = cu
    if use_actual_cu:
        d['avg_actual_channel_use'] = cu
    d['n_images_with_field'] = sum(sub in e for e in entries)
    d['derived_from'] = DERIVED_NOTE[sub]
    return d


def add_derived_metrics(metrics, per_image):
    """Adds the derived entries to metrics (dict) and returns it."""
    if not per_image:
        return metrics
    methods = [k for k, v in per_image[0].items()
               if isinstance(v, dict) and 'top1_correct' in v and k != 'original']
    for m in methods:
        entries = [p[m] for p in per_image if m in p]
        is_ntscc = any('ntscc_actual_channel_use' in e for e in entries)
        if is_ntscc and m in metrics:
            v = [e['ntscc_actual_channel_use'] for e in entries if e.get('ntscc_actual_channel_use') is not None]
            metrics[m]['avg_actual_channel_use'] = sum(v) / len(v)
        if any('ideal_side_info' in e for e in entries):
            metrics[f'{m}_ideal_side_info'] = _summary(entries, 'ideal_side_info', use_actual_cu=True)
        if any('no_repair' in e for e in entries):
            metrics[f'{m}_no_repair'] = _summary(entries, 'no_repair', use_actual_cu=False)
    return metrics


def backfill(path):
    """Adds derived entries to an existing result file."""
    with open(path) as f:
        d = json.load(f)
    before = {k: v for k, v in d.items() if k != 'metrics'}
    old_metrics = json.loads(json.dumps(d['metrics']))
    add_derived_metrics(d['metrics'], d['per_image'])
    for k, v in old_metrics.items():
        if isinstance(v, dict):
            assert all(d['metrics'][k][kk] == vv for kk, vv in v.items()), (path, k)
        else:
            assert d['metrics'][k] == v, (path, k)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(d, f, indent=2)
    with open(tmp) as f:
        chk = json.load(f)
    assert {k: v for k, v in chk.items() if k != 'metrics'} == before, path
    assert chk['metrics'] == d['metrics'], path
    os.replace(tmp, path)
    return [k for k in d['metrics'] if k not in old_metrics]


if __name__ == '__main__':
    files = []
    for a in sys.argv[1:]:
        files += sorted(glob.glob(os.path.join(a, '*.json'))) if os.path.isdir(a) else [a]
    files = [f for f in files if os.path.exists(f + '.done')]
    for i, f in enumerate(files, 1):
        added = backfill(f)
        print(f'[{i}/{len(files)}] {os.path.basename(f)}  added: {", ".join(added) or "(none, avg_actual only)"}', flush=True)
