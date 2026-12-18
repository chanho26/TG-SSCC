"""Runs all jobs of Fig. 5 (relevance and channel-order ablations).

Input: --jobs, --seeds, --image-limit.
Output: result JSONs in outputs/fig5_ablations_snr_sweep/.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--image-limit', type=int, default=None)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    jobs = E.build_jobs(E.FIG5, range(1, a.seeds + 1), None, a.image_limit)
    sys.exit(1 if E.run_all(jobs, a.jobs, a.dry_run, tag='fig5') else 0)


if __name__ == '__main__':
    main()
