"""Experiment settings of all figures and a parallel job runner used by the run_fig*.py scripts.

Input: figure name, seeds, image limit.
Output: one run_classification.py or run_detection.py call per setting and seed.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PY = sys.executable
SCRIPT = 'run_classification.py'
IMAGE_LIST = 'data/lists/seed42_986.json'
DET_SCRIPT = 'run_detection.py'
DET_IMAGE_LIST = 'data/lists/coco_test_seed42_1000.json'
OUT_ROOT = os.environ.get('TGSSCC_OUT', 'outputs')

R_TOTALS = [0.001, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]
SNRS = [x / 2 for x in range(-3, 8)]

COMMON = ['--image-list', IMAGE_LIST, '--channel', '--uep', '--uniform-match-rate',
          '--patch-repair', 'bilinear', '--repair-unit', 'component']

MATCHED = ['--polar-k', '115', '--uep-code-rates', '0.45', '0.5', '0.55']
MISMATCH = ['--polar-k', '128', '--uep-code-rates', '0.25', '0.5', '0.75']
DET_MISMATCH = ['--polar-k', '128', '--uep-code-rates', '0.25', '0.35', '0.5']

FIG3_METHODS = ['v2', 'v2_std', 'uniform', 'ntscc_index', 'ntscc_index_attn']
FIG3 = {
    'fig3a_matched_3dB': dict(methods=FIG3_METHODS, cfgs=[
        dict(r=r, snr=3.0, extra=[*MATCHED, '--ntscc-idx-code-rate', '0.45', '--ntscc-snr-matched'])
        for r in R_TOTALS]),
    'fig3b_snr_sweep': dict(methods=FIG3_METHODS, cfgs=[
        dict(r=0.03, snr=s, extra=[*MISMATCH, '--ntscc-ideal-side-info']) for s in SNRS]),
}

DET_METHODS = ['v2', 'v2_std', 'uniform', 'ntscc_index']
FIG3C = {
    'fig3c_det_snr_sweep': dict(methods=DET_METHODS, script=DET_SCRIPT, image_list=DET_IMAGE_LIST, cfgs=[
        dict(r=0.03, snr=s, extra=[*DET_MISMATCH, '--ntscc-ideal-side-info']) for s in SNRS]),
}

FIG5_METHODS = ['rel_random', 'rel_gradcam', 'rel_places', 'rel_sr', 'ch_random', 'ch_reverse', 'ch_places']
FIG5 = {
    'fig5_ablations_snr_sweep': dict(methods=FIG5_METHODS, extra_common=['--relevance-norm', 'entropy'], cfgs=[
        dict(r=0.03, snr=s, extra=MISMATCH) for s in SNRS]),
}


def result_name(cfg, seed, image_list=IMAGE_LIST, image_limit=None):
    """File name written by run_classification.py for this setting."""
    k = cfg['extra'][cfg['extra'].index('--polar-k') + 1]
    rates = cfg['extra'][cfg['extra'].index('--uep-code-rates') + 1:][:3]
    lst = os.path.splitext(os.path.basename(image_list))[0]
    n = image_limit if image_limit else int(lst.split('_')[-1])
    return (f"results_list{lst}_n{n}_seed42_r{cfg['r']}_ch_N256K{k}L8_snr{cfg['snr']:.1f}dB"
            f"_uep{'-'.join(f'{float(x):g}' for x in rates)}_cs{seed}.json")


def build_jobs(table, seeds, only=None, image_limit=None):
    jobs = []
    for seed in seeds:
        for exp, spec in table.items():
            if only and not exp.startswith(tuple(only)):
                continue
            lst = spec.get('image_list', IMAGE_LIST)
            common = [COMMON[0], lst, *COMMON[2:]]
            for cfg in spec['cfgs']:
                out = os.path.join(OUT_ROOT, exp, result_name(cfg, seed, lst, image_limit))
                cmd = [PY, spec.get('script', SCRIPT), *common, '--methods', *spec['methods'], *spec.get('extra_common', []),
                       '--r-total', str(cfg['r']), '--snr-db', str(cfg['snr']), *cfg['extra'],
                       '--channel-seed', str(seed), '--exp-name', exp]
                if image_limit:
                    cmd += ['--image-limit', str(image_limit)]
                jobs.append((exp, out, cmd))
    return jobs


def run_job(exp, out, cmd, threads=None):
    log_dir = os.path.join(OUT_ROOT, '_logs', exp)
    os.makedirs(log_dir, exist_ok=True)
    log = os.path.join(log_dir, os.path.basename(out).replace('.json', '.log'))
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    if threads:
        env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    t0 = time.time()
    with open(log, 'w') as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    if rc == 0 and os.path.exists(out):
        with open(out + '.done', 'w') as f:
            f.write(f'{dt:.0f}s\n')
    else:
        rc = rc or 1
    return exp, out, rc, dt, log


def run_all(jobs, n_parallel, dry_run=False, threads=None, tag='run'):
    todo = [j for j in jobs if not os.path.exists(j[1] + '.done')]
    print(f'[{tag}] {len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run, {n_parallel} in parallel',
          flush=True)
    if dry_run:
        for _, _, cmd in todo:
            print(' '.join(cmd))
        return 0
    t_start, n_done, n_fail = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=n_parallel) as ex:
        futs = [ex.submit(run_job, *j, threads) for j in todo]
        for fut in as_completed(futs):
            exp, out, rc, dt, log = fut.result()
            n_done += 1
            n_fail += rc != 0
            el = time.time() - t_start
            print(f'[{time.strftime("%m-%d %H:%M")}] {n_done}/{len(todo)} '
                  f'{"OK  " if rc == 0 else "FAIL"} {dt / 60:5.1f} min  {exp}/{os.path.basename(out)}'
                  f'{"" if rc == 0 else "  (log: " + log + ")"}  | elapsed {el / 3600:.1f} h, '
                  f'left ~{el / n_done * (len(todo) - n_done) / 3600:.1f} h', flush=True)
    print(f'[{tag}] finished: {n_done - n_fail} ok, {n_fail} failed', flush=True)
    return n_fail
