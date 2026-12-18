"""Computes the COCO mAP of the Fig. 3(c) detection results.

Input: folder of run_detection.py result JSONs, COCO annotations.
Output: <folder>/summary_map.json with the mAP and latency of each scheme.
"""
import contextlib
import glob
import io
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

ANN = os.environ.get('COCO_ANN', 'data/coco/annotations/instances_val2017.json')
CU_PER_MS = 15000
NPROC = int(os.environ.get('COCO_MAP_PROCS', 8))
DET = 'top1_class'
NAMES = {'original': 'Original', 'attentionv2_compressed': 'TG-SSCC', 'attentionv2_std': 'AttnJPEG+Polar',
         'uniform_compressed': 'JPEG+Polar', 'ntscc_index': 'NTSCC'}
_GT = {}


def _gt():
    if 'coco' not in _GT:
        from pycocotools.coco import COCO
        with contextlib.redirect_stdout(io.StringIO()):
            _GT['coco'] = COCO(ANN)
    return _GT['coco']


def coco_ap(dets_by_img):
    """dets_by_img: {image_id: [[x, y, w, h, score, category_id], ...]} -> {'AP', 'AP50', 'AP75'} in %."""
    from pycocotools.cocoeval import COCOeval
    rows = [{'image_id': i, 'category_id': int(d[5]), 'bbox': d[:4], 'score': d[4]}
            for i, ds in dets_by_img.items() for d in (ds or [])]
    ids = list(dets_by_img)
    if not rows:
        return {'AP': 0.0, 'AP50': 0.0, 'AP75': 0.0}
    gt = _gt()
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt, gt.loadRes(rows), 'bbox')
        E.params.imgIds = ids
        E.evaluate()
        E.accumulate()
        E.summarize()
    return {'AP': 100 * E.stats[0], 'AP50': 100 * E.stats[1], 'AP75': 100 * E.stats[2]}


def summarize_file(f):
    per = json.load(open(f))['per_image']
    row = {'file': os.path.basename(f), 'n': len(per)}
    m = re.search(r'_r(\d+(?:\.\d+)?)', f)
    row['r'] = float(m.group(1)) if m else None
    m = re.search(r'_snr(-?\d+(?:\.\d+)?)dB', f)
    row['snr'] = float(m.group(1)) if m else None
    m = re.search(r'_cs(\d+)', f)
    row['seed'] = int(m.group(1)) if m else None
    for key, name in NAMES.items():
        if key not in per[0]:
            continue
        es = {r['image_id']: r[key] for r in per}
        res = coco_ap({i: e.get(DET) for i, e in es.items()})
        if key != 'original':
            cu = [e.get('ntscc_actual_channel_use') or e.get('channel_use') for e in es.values()]
            cu = [c for c in cu if c is not None]
            res['lat_ms'] = float(np.mean(cu)) / CU_PER_MS if cu else None
            res['map_fail_pct'] = 100 * float(np.mean([e.get('failure') == 'qmap_crc_fail' for e in es.values()]))
            if any('no_repair' in e for e in es.values()):
                res['AP_no_repair'] = coco_ap({i: (e.get('no_repair') or {}).get(DET, e.get(DET))
                                               for i, e in es.items()})['AP']
            if any('ideal_side_info' in e for e in es.values()):
                res['AP_ideal_si'] = coco_ap({i: (e.get('ideal_side_info') or {}).get(DET, e.get(DET))
                                              for i, e in es.items()})['AP']
        row[name] = res
    return row


def main():
    for folder in sys.argv[1:]:
        files = sorted(f for f in glob.glob(f'{folder}/results_*.json') if os.path.exists(f + '.done'))
        if not files:
            print(f'{folder}: no finished results')
            continue
        _gt()
        with Pool(min(NPROC, len(files))) as pool:
            rows = pool.map(summarize_file, files)
        json.dump(rows, open(f'{folder}/summary_map.json', 'w'), indent=1)
        print(f'== {folder} ({len(rows)} files)')
        for r in rows:
            cells = [f"{name} {r[name]['AP']:.1f}" for name in NAMES.values() if name in r]
            print(f"snr={r['snr']} seed={r['seed']}: " + ' | '.join(cells))


if __name__ == '__main__':
    main()
