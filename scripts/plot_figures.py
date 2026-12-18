"""Draws Figs. 3 and 5 of the paper.

Input: results in outputs/.
Output: outputs/figures/ms_fig3{a,b,c}.pdf, ms_fig5{a,b}.pdf, and their legends.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_P0 as P   # noqa: E402
import plot_P3 as P3  # noqa: E402
import plot_P4 as P4  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIGSIZE = {'fig3': (4.2, 3.3), 'fig5': (4.0, 3.2)}
plt.rcParams.update({'axes.labelsize': 14, 'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5})

_subplots0 = plt.subplots
_size = {'v': None}


def _subplots(*a, **k):
    if _size['v']:
        k['figsize'] = _size['v']
    return _subplots0(*a, **k)


plt.subplots = _subplots
CAP = {}
MARKER_SCALE = {'v': 0.6}
_save0 = P._save


def _save_small_markers(fig, name):
    from matplotlib.collections import LineCollection
    for ax in fig.axes:
        for ln in ax.lines:
            ln.set_markersize(ln.get_markersize() * MARKER_SCALE['v'])
            ln.set_markeredgewidth(ln.get_markeredgewidth() * MARKER_SCALE['v'])
        for c in ax.collections:
            if isinstance(c, LineCollection):
                c.set_linewidths([w * MARKER_SCALE['v'] for w in c.get_linewidths()])
    _save0(fig, name)


def _save_ms(fig, name):
    for ax in fig.axes:
        for ln in ax.lines:
            if str(ln.get_label()).startswith('Original (perfect) = '):
                v = ln.get_ydata()[0]
                ax.annotate(f'Original ({v:.1f}%)', xy=(0.99, v), xycoords=('axes fraction', 'data'), xytext=(0, 3),
                            textcoords='offset points', ha='right', va='bottom', fontsize=11, color='0.4')
    _save_small_markers(fig, name)


P._save = _save_ms


def _capture(ax, orig, **kw):
    h, l = ax.get_legend_handles_labels()
    for hh, ll in zip(h, l):
        CAP.setdefault(ll, hh)


def _legend_pdf(handles, labels, name, ncol, width, fontsize=9, height=0.5):
    fig = plt.figure(figsize=(width, height))
    fig.legend(handles, labels, loc='center', ncol=ncol, fontsize=fontsize, frameon=True, edgecolor='black',
               fancybox=False, handlelength=2.4, columnspacing=1.2, labelspacing=0.3, borderpad=0.4)
    fig.savefig(f'{P.FIG_DIR}/{name}.pdf', bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    print('saved', f'{P.FIG_DIR}/{name}.pdf')


def fig3():
    P4.register()
    P4.MARKER_ONLY['on'] = True
    P._legend = _capture
    _size['v'] = FIGSIZE['fig3']
    P.plot_latency('fig3a', 'ms_fig3a', common_end=True, x_pad=1.05, ext_to_data=True)
    P.plot_snr('fig3b', 'ms_fig3b')
    olab = next(l for l in CAP if l.startswith('Original'))
    keys = [k for k in P.ORDER if P.STYLE[k][0] in CAP]
    hs = [CAP[olab]] + [CAP[P.STYLE[k][0]] for k in keys]
    ls = ['Original image'] + [P.SHORT[k] for k in keys]
    _legend_pdf(hs, ls, 'ms_fig3_legend', ncol=5, width=7.2)


def fig5():
    _size['v'] = FIGSIZE['fig5']
    MARKER_SCALE['v'] = 0.75
    handles = {}
    for series, name in (('A', 'ms_fig5a'), ('B', 'ms_fig5b')):
        base, orig = P.load('fig3b')
        new = P3.load_p3()
        fig, ax = plt.subplots()
        for key, lab in P3.BASE_LABEL[series].items():
            v = sorted(base[key], key=lambda p: p['snr'])
            _, col, mk = P.STYLE[key]
            P3.line(ax, [p['snr'] for p in v], [p['acc'] for p in v], [p['sd'] for p in v], col, mk, '-', lab,
                    z=5 if key == P3.TG else 3, lw=2.2 if key == P3.TG else 1.8)
        for m in P3.SERIES[series]:
            lab, col, mk, ls = P3.NEW[m]
            v = sorted(new[m], key=lambda p: p['snr'])
            P3.line(ax, [p['snr'] for p in v], [p['acc'] for p in v], [p['sd'] for p in v], col, mk, ls, lab)
        ax.axhline(orig, color='0.6', linestyle='--', lw=1.5, zorder=1)
        ax.annotate(f'Original ({orig:.1f}%)', xy=(0.99, orig), xycoords=('axes fraction', 'data'),
                    xytext=(0, 3), textcoords='offset points', ha='right', va='bottom', fontsize=11, color='0.4')
        ax.set_xlabel('SNR (dB)')
        ax.set_ylabel('Top-1 Accuracy (%)')
        ax.grid(True, linestyle='--', color='0.85', linewidth=0.7, alpha=0.8)
        ax.set_ylim(bottom=-2, top=82)
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
        P._save(fig, name)
    order = [('Attention rollout', 'Attention rollout'), ('Grad-CAM (ImageNet)', 'Grad-CAM (ImageNet)'),
             ('Spectral residual', 'Spectral residual'), ('Grad-CAM (Places365)', 'Grad-CAM (Places365)'),
             ('Random', 'Random'), ('Reversed rollout', 'Reversed rollout'),
             ('Attention JPEG + Polar', 'Attention JPEG + Polar (no UEP)'), ('JPEG + Polar', 'JPEG + Polar (no UEP)')]
    _legend_pdf([handles[k] for k, _ in order], [v for _, v in order], 'ms_fig5_legend', ncol=3, width=3.5,
                fontsize=8)


def fig3c():
    """Importing plot_det switches plot_P0 to the detection results, so this runs last."""
    import glob
    import json
    import re
    import plot_det  # noqa: F401
    vit_dir = f'{P.OUT_ROOT}/vit_ae/eval_det'

    def load_vitae_det(exp, pts):
        rows = []
        for f in glob.glob(f'{vit_dir}/fig3c_r*_snr*dB_cs*.json'):
            m = re.search(r'_snr([-\d.]+)dB_cs(\d+)\.json$', f)
            d = json.load(open(f))
            rows.append((float(m.group(1)), int(m.group(2)), d['AP'], d['latency_ms']))
        P4.N_SEEDS = 3
        v = P4._agg(rows, lambda g: dict(r=float(P4.VIT_SWEEP_R), snr=g))
        if v:
            pts[P4.VIT] = v
        else:
            print('[warning] ViT + AE detection: no results (scripts/eval_vit_ae_det.py)')

    P.STYLE[P4.VIT] = ('ViT + AE (Devoto et al., classification only)', '#4A4A4A', 'h')
    P.SHORT[P4.VIT] = 'ViT + AE (no image recon.)'
    P.ORDER[:] = list(P.STYLE)
    P.EXTRA_KEYS.clear()
    P.EXTRA_KEYS.add(P4.VIT)
    P.EXTRA_LOADERS[:] = [load_vitae_det]
    P4.MARKER_ONLY['on'] = True
    MARKER_SCALE['v'] = 0.6
    _size['v'] = FIGSIZE['fig3']
    P._legend = lambda *a, **k: None
    P.plot_snr('fig3c', 'ms_fig3c', ylim_top=35)


if __name__ == '__main__':
    fig3()
    fig5()
    fig3c()
