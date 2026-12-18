"""Loads and draws the Fig. 5 ablation curves for plot_figures.py.

Input: result JSONs of scripts/run_fig5.py.
Output: accuracy-SNR curves of the ablations.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import plot_P0 as P0  # noqa: E402

FIG5_DIR = 'fig5_ablations_snr_sweep'
NEW = {
    'rel_gradcam': ('Grad-CAM (ImageNet)',            '#009E9E', 'P', '-'),
    'rel_sr':      ('Spectral residual',             '#A6761D', 'X', '-'),
    'rel_places':  ('Grad-CAM (Places365)',          '#C2399A', 'h', '--'),
    'rel_random':  ('Random',                        '#6E6E6E', 'd', '--'),
    'ch_places':   ('Grad-CAM (Places365)',          '#C2399A', 'h', '--'),
    'ch_random':   ('Random',                        '#6E6E6E', 'd', '--'),
    'ch_reverse':  ('Reversed rollout',              '#222222', '<', '--'),
}
TG = ('attentionv2_compressed', False)
AJP = ('attentionv2_std', False)
JP = ('uniform_compressed', False)
BASE_LABEL = {
    'A': {TG: 'Attention rollout', JP: 'Uniform (JPEG + Polar)'},
    'B': {TG: 'Attention rollout (consistent)', AJP: 'Attention JPEG + Polar', JP: 'JPEG + Polar'},
}
SERIES = {'A': ['rel_gradcam', 'rel_sr', 'rel_places', 'rel_random'],
          'B': ['ch_places', 'ch_random', 'ch_reverse']}


def load_p3():
    raw = defaultdict(dict)
    for f in glob.glob(f'{P0.OUT_ROOT}/{FIG5_DIR}/*.json'):
        if not os.path.exists(f + '.done'):
            continue
        r = float(re.search(r'_r([\d.]+)_', f).group(1))
        snr = float(re.search(r'snr([-\d.]+)dB', f).group(1))
        seed = int(re.search(r'_cs(\d+)\.json$', f).group(1))
        raw[(r, snr)][seed] = json.load(open(f))['metrics']
    pts = defaultdict(list)
    for (r, snr), seeds in sorted(raw.items()):
        sd = sorted(seeds)
        for m in NEW:
            acc = [seeds[s][m]['top1_accuracy'] for s in sd]
            lat = [seeds[s][m]['avg_channel_use'] / P0.CU_PER_MS for s in sd]
            pts[m].append(dict(r=r, snr=snr, lat_ms=float(np.mean(lat)), acc=float(np.mean(acc)),
                               sd=P0.sd_(acc), n_seeds=len(sd)))
    return pts


def line(ax, xs, ys, es, col, mk, ls, lab, z=3, lw=1.8):
    xs, ys, es = map(np.asarray, (xs, ys, es))
    ax.fill_between(xs, ys - es, ys + es, color=col, alpha=P0.BAND_ALPHA, lw=0, zorder=z - 1)
    ax.plot(xs, ys, marker=mk, linestyle=ls, color=col, lw=lw, ms=8, mec='black', mew=0.6, mfc=col,
            label=lab, zorder=z)
