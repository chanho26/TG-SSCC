"""Links the ImageNet validation images used here into data/sampled-imagenet/.

Input: path to the ILSVRC2012 validation set.
Output: symbolic links in data/sampled-imagenet/<wnid>/.
"""
import argparse
import glob
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--imagenet-val', required=True)
    ap.add_argument('--copy', action='store_true', help='copy instead of symlink')
    a = ap.parse_args()
    paths = set()
    for f in glob.glob('data/lists/*.json'):
        paths |= {it['path'] for it in json.load(open(f))['images'] if it['path'].startswith('data/sampled-imagenet/')}
    missing = 0
    for p in sorted(paths):
        wnid, name = p.split('/')[-2:]
        src = next((s for s in (os.path.join(a.imagenet_val, wnid, name), os.path.join(a.imagenet_val, name))
                    if os.path.exists(s)), None)
        if src is None:
            missing += 1
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            shutil.copy(src, p) if a.copy else os.symlink(os.path.abspath(src), p)
    print(f'{len(paths) - missing} of {len(paths)} images ready under data/sampled-imagenet/'
          + (f' ({missing} not found)' if missing else ''))


if __name__ == '__main__':
    main()
