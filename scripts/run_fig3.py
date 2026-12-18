"""Runs all jobs of Fig. 3(a) and (b) (classification, SNR-matched and SNR sweep).

Input: --jobs, --seeds, --image-limit, --only.
Output: result JSONs in outputs/fig3a_matched_3dB/ and outputs/fig3b_snr_sweep/.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8, help='number of processes run in parallel')
    ap.add_argument('--seeds', type=int, default=10, help='channel seeds 1..N')
    ap.add_argument('--only', nargs='*', default=None, help='experiment prefix, fig3a or fig3b')
    ap.add_argument('--image-limit', type=int, default=None, help='use N evenly spaced test images (quick test)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    jobs = E.build_jobs(E.FIG3, range(1, a.seeds + 1), a.only, a.image_limit)
    sys.exit(1 if E.run_all(jobs, a.jobs, a.dry_run, tag='fig3') else 0)


if __name__ == '__main__':
    main()
