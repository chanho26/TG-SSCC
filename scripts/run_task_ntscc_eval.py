"""Evaluates the NTSCC fine-tuned for classification in the settings of Fig. 3(a) and (b).

Input: models from scripts/train_task_ntscc.sh, Fig. 3 results of TG-SSCC (per-image channel budget).
Output: result JSONs in outputs/task_ntscc/eval_fig3a/ and eval_fig3b/.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E  # noqa: E402

CKPT = {'fig3a': f'{E.OUT_ROOT}/task_ntscc/task-ntscc_3dB/ckpt_last.pth',
        'fig3b': f'{E.OUT_ROOT}/task_ntscc/task-ntscc_10dB/ckpt_last.pth'}


def build_jobs(seeds, only=None, image_limit=None):
    jobs = []
    for seed in seeds:
        for exp, spec in E.FIG3.items():
            tag = exp.split('_')[0]
            if only and tag not in only:
                continue
            for cfg in spec['cfgs']:
                name = E.result_name(cfg, seed, image_limit=image_limit)
                ref = os.path.join(E.OUT_ROOT, exp, name)
                assert os.path.exists(ref + '.done'), f'run scripts/run_fig3.py first (missing {ref})'
                extra = [a for a in cfg['extra'] if a != '--ntscc-ideal-side-info']
                exp_name = f'task_ntscc/eval_{tag}'
                cmd = [E.PY, E.SCRIPT, *E.COMMON, '--methods', 'ntscc_index',
                       '--r-total', str(cfg['r']), '--snr-db', str(cfg['snr']), *extra,
                       '--channel-seed', str(seed), '--ntscc-ckpt', CKPT[tag], '--ref-cu-json', ref,
                       '--exp-name', exp_name]
                if image_limit:
                    cmd += ['--image-limit', str(image_limit)]
                jobs.append((exp_name, os.path.join(E.OUT_ROOT, exp_name, name), cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--threads', type=int, default=6, help='OMP/MKL threads per job')
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--only', nargs='*', default=None, help='fig3a / fig3b')
    ap.add_argument('--image-limit', type=int, default=None)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    jobs = build_jobs(range(1, a.seeds + 1), a.only, a.image_limit)
    sys.exit(1 if E.run_all(jobs, a.jobs, a.dry_run, a.threads, tag='task-ntscc eval') else 0)


if __name__ == '__main__':
    main()
