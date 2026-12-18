"""Loads the Fig. 3(c) detection curves for plot_figures.py.

Input: summary_map.json written by scripts/coco_map.py.
Output: mAP curves over SNR.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_P0 as P  # noqa: E402

DET_EXP = 'fig3c_det_snr_sweep'
P.EXPS = {'fig3c': DET_EXP}
P.OVERRIDE = {}
P.SHOW_LIMIT = False

SRC = {
    ('attentionv2_compressed', False): ('TG-SSCC', 'AP'),
    ('attentionv2_std', False):        ('AttnJPEG+Polar', 'AP'),
    ('uniform_compressed', False):     ('JPEG+Polar', 'AP_no_repair'),
    ('ntscc_index', False):            ('NTSCC', 'AP'),
    ('ntscc_index', True):             ('NTSCC', 'AP_ideal_si'),
}
P.STYLE = {k: v for k, v in P.STYLE.items() if k in SRC}
P.ORDER = list(P.STYLE)
P.SHORT = {k: v for k, v in P.SHORT.items() if k in SRC}
P.SHORT[('ntscc_index', False)] = 'NTSCC (JSCC)'
P.SHORT[('ntscc_index', True)] = 'NTSCC (JSCC), ideal SI'


def _rows():
    f = f'{P.OUT_ROOT}/{DET_EXP}/summary_map.json'
    return json.load(open(f)) if os.path.exists(f) else []


def _load(exp, only=None):
    raw = defaultdict(dict)
    for r in _rows():
        raw[(r['r'], r['snr'])][r['seed']] = r
    pts, orig = defaultdict(list), []
    for (r, snr), seeds in sorted(raw.items()):
        sd = sorted(seeds)
        orig += [seeds[s]['Original']['AP'] for s in sd]
        for key, (name, field) in SRC.items():
            if name not in seeds[sd[0]] or field not in seeds[sd[0]][name]:
                continue
            ap = [seeds[s][name][field] for s in sd]
            lat = [seeds[s][name]['lat_ms'] for s in sd]
            pts[key].append(dict(r=r, snr=snr, lat_ms=float(np.mean(lat)), acc=float(np.mean(ap)), sd=P.sd_(ap),
                                 n_seeds=len(sd)))
    return pts, float(np.mean(orig))


P._load = _load
_save0 = P._save


def _save(fig, name):
    for ax in fig.axes:
        if ax.get_ylabel():
            ax.set_ylabel('mAP (%)')
    _save0(fig, name)


P._save = _save
