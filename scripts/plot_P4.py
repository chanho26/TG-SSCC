"""Adds the trained baselines (ViT + AE, NTSCC fine-tuned for classification) to the Fig. 3 curves.

Input: evaluation results in outputs/vit_ae/ and outputs/task_ntscc/.
Output: curves added to the Fig. 3 plots.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_P0 as P  # noqa: E402

VIT_DIR = f'{P.OUT_ROOT}/vit_ae/eval'
TN_DIR = f'{P.OUT_ROOT}/task_ntscc'
VIT = ('vitae', False)
TN = ('ntscc_task', False)
N_SEEDS = 10
VIT_SWEEP_R = 2.0
VIT_MS = 8
VIT_CI_LW = 5
MARKER_ONLY = {'on': False}
_draw0 = P.draw


def draw(ax, xs, ys, es, key, label=True):
    if key != VIT:
        return _draw0(ax, xs, ys, es, key, label)
    lab, col, mk = P.STYLE[key]
    xs, ys, es = map(np.asarray, (xs, ys, es))
    if MARKER_ONLY['on']:
        ax.vlines(xs, ys - es, ys + es, colors=col, alpha=P.BAND_ALPHA, lw=VIT_CI_LW, capstyle='butt', zorder=4)
        ax.plot(xs, ys, linestyle='none', marker=mk, color=col, ms=VIT_MS, mec='black', mew=0.6,
                label=lab if label else None, zorder=5)
    else:
        ax.fill_between(xs, ys - es, ys + es, color=col, alpha=P.BAND_ALPHA, lw=0, zorder=4)
        ax.plot(xs, ys, marker=mk, color=col, lw=1.8, ms=VIT_MS, mec='black', mew=0.6,
                label=lab if label else None, zorder=5)


def _agg(rows, key_fn):
    """rows: [(group, seed, acc, lat_ms)] -> points (only groups that have all N_SEEDS seeds)."""
    g = defaultdict(dict)
    for grp, sd, acc, lat in rows:
        g[grp][sd] = (acc, lat)
    out = []
    for grp, seeds in sorted(g.items()):
        if len(seeds) < N_SEEDS:
            print(f'[warning] {grp}: seed {len(seeds)}/{N_SEEDS} -> left out of the figure')
            continue
        acc = [a for a, _ in seeds.values()]
        lat = [l for _, l in seeds.values()]
        out.append(dict(**key_fn(grp), lat_ms=float(np.mean(lat)), acc=float(np.mean(acc)),
                        sd=P.sd_(acc), n_seeds=len(seeds)))
    return out


def load_vitae(exp, pts):
    rows = []
    for f in glob.glob(f'{VIT_DIR}/{exp}_r*_snr*dB_cs*.json'):
        m = re.search(rf'/{exp}_r([\d.]+)_snr([-\d.]+)dB_cs(\d+)\.json$', f)
        if not m:
            continue
        d = json.load(open(f))
        rows.append(((float(m.group(1)), float(m.group(2))), int(m.group(3)), d['top1_accuracy'], d['latency_ms']))
    v = _agg(rows, lambda g: dict(r=g[0], snr=g[1]))
    if exp == 'fig3b':
        v = [p for p in v if p['r'] == VIT_SWEEP_R]
        snrs = [p['snr'] for k, vv in pts.items() if k not in P.EXTRA_KEYS for p in vv]
        lo, hi = min(snrs), max(snrs)
        v = [p for p in v if lo - 1e-9 <= p['snr'] <= hi + 1e-9]
    if v:
        pts[VIT] = v
    else:
        print(f'[warning] ViT + AE {exp}: no results')


def load_task_ntscc(exp, pts):
    fs = glob.glob(f'{TN_DIR}/eval_{exp}/*.json')
    rows = []
    for f in fs:
        if not os.path.exists(f + '.done'):
            continue
        r = float(re.search(r'_r([\d.]+)_', f).group(1))
        snr = float(re.search(r'snr([-\d.]+)dB', f).group(1))
        sd = int(re.search(r'_cs(\d+)\.json$', f).group(1))
        m = json.load(open(f))['metrics']['ntscc_index']
        rows.append(((r, snr), sd, m['top1_accuracy'], m['avg_actual_channel_use'] / P.CU_PER_MS))
    v = _agg(rows, lambda g: dict(r=g[0], snr=g[1]))
    if v:
        pts[TN] = v
    else:
        print(f'[warning] Task-NTSCC {exp}: no results (not evaluated yet or running)')


def register():
    P.STYLE[TN] = ('NTSCC (fine-tuned for classification)', '#007A5E', 'P')
    P.STYLE[VIT] = ('ViT + AE (Devoto et al., classification only)', '#4A4A4A', 'h')
    P.SHORT[TN] = 'NTSCC (fine-tuned for classification)'
    P.SHORT[VIT] = 'ViT + AE (no image recon.)'
    P.ORDER[:] = list(P.STYLE)
    P.EXTRA_KEYS |= {TN, VIT}
    P.EXTRA_LOADERS[:] = [load_task_ntscc, load_vitae]
    P.draw = draw
    P.SHOW_LIMIT = False
