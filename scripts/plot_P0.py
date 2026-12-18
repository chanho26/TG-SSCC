"""Loads and draws the Fig. 3 curves for plot_figures.py.

Input: result JSONs of scripts/run_fig3.py.
Output: accuracy-latency and accuracy-SNR curves.
"""
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'axes.labelsize': 17, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
    'legend.fontsize': 12, 'legend.frameon': True, 'legend.edgecolor': 'black',
    'legend.fancybox': False,
})

OUT_ROOT = os.environ.get('TGSSCC_OUT', 'outputs')
FIG_DIR = f'{OUT_ROOT}/figures'
CU_PER_MS = 15000
EXPS = {'fig3a': 'fig3a_matched_3dB',
        'fig3b': 'fig3b_snr_sweep'}
OVERRIDE = {}
SOURCE = {
    ('attentionv2_compressed', False): ('attentionv2_compressed', 'avg_channel_use'),
    ('attentionv2_std', False):        ('attentionv2_std', 'avg_channel_use'),
    ('uniform_compressed', False):     ('uniform_compressed_no_repair', 'avg_channel_use'),
    ('ntscc_index_attn', False):       ('ntscc_index_attn', 'avg_actual_channel_use'),
    ('ntscc_index', False):            ('ntscc_index', 'avg_actual_channel_use'),
    ('ntscc_index_attn', True):        ('ntscc_index_attn_ideal_side_info', 'avg_channel_use'),
    ('ntscc_index', True):             ('ntscc_index_ideal_side_info', 'avg_channel_use'),
}

STYLE = {
    ('attentionv2_compressed', False): ('Attention JPEG + UEP Polar (TG-SSCC)', '#0057D9', 'o'),
    ('attentionv2_std', False):        ('Attention JPEG + Polar', '#E67300', 'D'),
    ('uniform_compressed', False):     ('JPEG + Polar', '#E4002B', 's'),
    ('ntscc_index_attn', False):       ('Attention-aware NTSCC (TG-JSCC)', '#B026FF', 'v'),
    ('ntscc_index', False):            ('NTSCC', '#00E64D', '^'),
    ('ntscc_index_attn', True):        ('Attention-aware NTSCC (TG-JSCC), ideal side info', '#B026FF', 'v'),
    ('ntscc_index', True):             ('NTSCC, ideal side info', '#00E64D', '^'),
}
ORDER = list(STYLE)
EXTRA_LOADERS = []
EXTRA_KEYS = set()
SHORT = {
    ('attentionv2_compressed', False): 'Attention JPEG + UEP Polar',
    ('attentionv2_std', False):        'Attention JPEG + Polar',
    ('uniform_compressed', False):     'JPEG + Polar',
    ('ntscc_index_attn', False):       'NTSCC (w/ Attention)',
    ('ntscc_index', False):            'NTSCC (w/o Attention)',
    ('ntscc_index_attn', True):        'NTSCC (w/ Attention, ideal SI)',
    ('ntscc_index', True):             'NTSCC (w/o Attention, ideal SI)',
}


def sd_(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _files(exp):
    return glob.glob(f'{OUT_ROOT}/{EXPS[exp]}/*.json')


def load(exp):
    pts, orig = _load(exp)
    if exp in OVERRIDE:
        src, methods = OVERRIDE[exp]
        n_done = len(glob.glob(f'{OUT_ROOT}/{EXPS[src]}/*.json.done'))
        n_need = len(glob.glob(f'{OUT_ROOT}/{EXPS[exp]}/*.json.done'))
        if n_done < n_need:
            print(f'[warning] {src} incomplete ({n_done}/{n_need}) -> NTSCC schemes of {exp} use the earlier results')
            return pts, orig
        alt, _ = _load(src, methods)
        for k in list(pts):
            if k[0] in methods:
                pts[k] = alt[k]
    for fn in EXTRA_LOADERS:
        fn(exp, pts)
    return pts, orig


def _load(exp, only=None):
    """Reads only `metrics` of the result JSONs."""
    raw = defaultdict(dict)
    for f in _files(exp):
        if not os.path.exists(f + '.done'):
            continue
        r = float(re.search(r'_r([\d.]+)_', f).group(1))
        snr = float(re.search(r'snr([-\d.]+)dB', f).group(1))
        seed = int(re.search(r'_cs(\d+)\.json$', f).group(1))
        raw[(r, snr)][seed] = json.load(open(f))['metrics']
    pts, orig = defaultdict(list), []
    for (r, snr), seeds in sorted(raw.items()):
        sd = sorted(seeds)
        orig += [seeds[s]['original']['top1_accuracy'] for s in sd]
        for key in SOURCE:
            name, lat_field = SOURCE[key]
            if only is not None and key[0] not in only:
                continue
            if name not in seeds[sd[0]]:
                continue
            missing = [s for s in sd if lat_field not in seeds[s][name]]
            assert not missing, f'{exp} r={r} snr={snr} {name}.{lat_field} missing (seed {missing}) -> run derived_metrics.py'
            acc = [seeds[s][name]['top1_accuracy'] for s in sd]
            lat = [seeds[s][name][lat_field] / CU_PER_MS for s in sd]
            pts[key].append(dict(r=r, snr=snr, lat_ms=float(np.mean(lat)),
                                 acc=float(np.mean(acc)), sd=sd_(acc), n_seeds=len(sd)))
    return pts, float(np.mean(orig))


IDEAL_ALPHA = 0.45
IDEAL_LS = (0, (2.5, 1.5))
BAND_ALPHA = 0.38


def draw(ax, xs, ys, es, key, label=True):
    """Line + marker (ms=8) + shaded +-1 sigma band across seeds."""
    lab, col, mk = STYLE[key]
    ideal = key[1]
    xs, ys, es = map(np.asarray, (xs, ys, es))
    z = 4 if key[0] == 'attentionv2_compressed' else 3
    a = IDEAL_ALPHA if ideal else 1.0
    ax.fill_between(xs, ys - es, ys + es, color=col, alpha=BAND_ALPHA * a, lw=0, zorder=z - 1)
    ax.plot(xs, ys, marker=mk, linestyle=IDEAL_LS if ideal else '-', color=col, alpha=a,
            lw=1.5 if ideal else 1.8, ms=8,
            mec=col if ideal else 'black', mew=1.2 if ideal else 0.6,
            mfc='white' if ideal else col,
            label=lab if label else None, zorder=z)


SHOW_LIMIT = True


def plot_latency(exp, out_name, ylim_top=82, show_ideal=True, drop_r=(), x_pad=1.03, ext_to_data=False, legend_in=None, limit_label_y=12, x_cut=None, common_end=False):
    pts, orig = load(exp)
    if not show_ideal:
        pts = {k: v for k, v in pts.items() if not k[1]}
    if drop_r:
        pts_all, pts = pts, {k: [p for p in v if k in EXTRA_KEYS or p['r'] not in drop_r] for k, v in pts.items()}
    pts_meas = dict(pts)
    if common_end:
        x_c = min(max(p['lat_ms'] for p in v) for k, v in pts.items() if not k[0].startswith('ntscc') and k not in EXTRA_KEYS)
        for k, v in pts.items():
            if k[0].startswith('ntscc') or k in EXTRA_KEYS:
                continue
            v = sorted(v, key=lambda p: p['lat_ms'])
            if v[-1]['lat_ms'] <= x_c * 1.0001:
                continue
            j = next(i for i, p in enumerate(v) if p['lat_ms'] > x_c)
            a, b = v[j - 1], v[j]
            t = (x_c - a['lat_ms']) / (b['lat_ms'] - a['lat_ms'])
            q = dict(b, lat_ms=x_c, acc=a['acc'] + t * (b['acc'] - a['acc']), sd=a['sd'] + t * (b['sd'] - a['sd']), interp=True)
            print(f'[common_end] {k[0]}: {b["lat_ms"]:.3f} ms {b["acc"]:.2f}% -> interpolated {x_c:.3f} ms {q["acc"]:.2f}%')
            pts[k] = v[:j] + [q]
    x_data = max(p['lat_ms'] for k, v in pts.items() for p in v)
    x_end = x_cut if x_cut else x_data * x_pad
    x_ext = x_data if ext_to_data else x_end
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ntscc_limit = None
    for key in ORDER:
        if key not in pts:
            continue
        v = sorted(pts[key], key=lambda p: p['r'])
        xs = [p['lat_ms'] for p in v]
        ys = [p['acc'] for p in v]
        es = [p['sd'] for p in v]
        if key[0].startswith('ntscc'):
            xmax = max(xs)
            sat = [i for i, x in enumerate(xs) if x >= 0.98 * xmax]
            if len(sat) >= 2:
                keep = [i for i in range(len(xs)) if i not in sat]
                sx = float(np.mean([xs[i] for i in sat]))
                sy = float(np.mean([ys[i] for i in sat]))
                se = float(max(es[i] for i in sat))
                xs = [xs[i] for i in keep] + [sx]
                ys = [ys[i] for i in keep] + [sy]
                es = [es[i] for i in keep] + [se]
                _, col, _ = STYLE[key]
                ax.plot([sx, x_ext], [sy, sy], linestyle='--' if not key[1] else IDEAL_LS, color=col,
                        lw=1.8 if not key[1] else 1.5, alpha=1.0 if not key[1] else IDEAL_ALPHA, zorder=2)
            if key == ('ntscc_index', False):
                ntscc_limit = xs[-1]
        draw(ax, xs, ys, es, key)

    ax.axhline(orig, color='0.6', linestyle='--', lw=1.5, zorder=1,
               label=f'Original (perfect) = {orig:.1f}%')
    if ntscc_limit is not None and SHOW_LIMIT:
        ax.axvline(ntscc_limit, color='0.5', linestyle=':', lw=1.6, zorder=1)
        ax.annotate('NTSCC latency limit', xy=(ntscc_limit, limit_label_y), xycoords='data',
                    xytext=(25, 0), textcoords='offset points', va='center', fontsize=12,
                    color='0.35', arrowprops=dict(arrowstyle='-|>', color='0.5', lw=1.3))
    ax.set_xlabel('Avg. Communication Latency [ms]')
    ax.set_ylabel('Top-1 Accuracy (%)')
    ax.grid(True, linestyle='--', color='0.85', linewidth=0.7, alpha=0.8)
    ax.set_xlim(left=0, right=x_end)
    ax.set_ylim(bottom=-2, top=ylim_top)
    if legend_in:
        _legend(ax, orig, inside=True, **legend_in)
    else:
        _legend(ax, orig, loc='upper left' if exp == 'fig3a' else 'center right')
    _save(fig, out_name)
    return (pts_all if drop_r else pts_meas), orig


def plot_snr(exp, out_name, legend_in=None, ylim_top=82):
    pts, orig = load(exp)
    fig, ax = plt.subplots(figsize=(8, 6.2))
    for key in ORDER:
        if key not in pts:
            continue
        v = sorted(pts[key], key=lambda p: p['snr'])
        draw(ax, [p['snr'] for p in v], [p['acc'] for p in v], [p['sd'] for p in v], key)
    ax.axhline(orig, color='0.6', linestyle='--', lw=1.5, zorder=1,
               label=f'Original (perfect) = {orig:.1f}%')
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Top-1 Accuracy (%)')
    ax.grid(True, linestyle='--', color='0.85', linewidth=0.7, alpha=0.8)
    ax.set_ylim(bottom=-2, top=ylim_top)
    if legend_in:
        _legend(ax, orig, inside=True, **legend_in)
    else:
        _legend(ax, orig, loc='center right')
    _save(fig, out_name)
    return pts, orig


def _legend(ax, orig, loc='upper left', anchor=None, inside=False, fontsize=11.5, labelspacing=0.35, ncol=1):
    h, l = ax.get_legend_handles_labels()
    lut = dict(zip(l, h))
    olab = f'Original (perfect) = {orig:.1f}%'
    keys = [olab] + [STYLE[k][0] for k in ORDER]
    names = {olab: f'Original ({orig:.1f}%)', **{STYLE[k][0]: SHORT[k] for k in ORDER}} if inside else {}
    hs = [lut[x] for x in keys if x in lut]
    ls = [names.get(x, x) for x in keys if x in lut]
    if inside:
        ax.legend(hs, ls, loc=loc, bbox_to_anchor=anchor, ncol=ncol, fontsize=fontsize, columnspacing=1.0,
                  handlelength=2.4, framealpha=0.92, borderpad=0.5, labelspacing=labelspacing)
    else:
        ax.legend(hs, ls, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=10.5,
                  columnspacing=1.0, handlelength=2.6, borderaxespad=0.0)


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    for ext in ('png', 'pdf', 'eps'):
        fig.savefig(f'{FIG_DIR}/{name}.{ext}', dpi=150 if ext == 'png' else None)
    plt.close(fig)
    print('saved', f'{FIG_DIR}/{name}.(png|pdf|eps)')
