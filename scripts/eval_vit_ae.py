"""Evaluates the ViT + AE baseline in the settings of Fig. 3(a) and (b).

Input: models from scripts/train_vit_ae.sh, ImageNet test list.
Output: outputs/vit_ae/eval/fig3a_*.json and fig3b_*.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from utils.images_utils import load_and_preprocess  # noqa: E402
from utils.deit_attention_extractor import LetterboxPad  # noqa: E402
import train_vit_ae as M  # noqa: E402

P = f"{os.environ.get('TGSSCC_OUT', 'outputs')}/vit_ae"
OUT = f'{P}/eval'
TEST = 'data/lists/seed42_986.json'
CU_PER_MS = 15000
R_LIST = ['0.05', '0.1', '0.15', '0.25', '0.5', '1.0', '2.0', '3.0']
SWEEP_R = '2.0'
SWEEP_SNRS = [x / 2 for x in range(-6, 9)]


class TestSet(Dataset):
    def __init__(self):
        self.items = json.load(open(TEST))['images']
        self.tf = T.Compose([LetterboxPad(224), T.ToTensor(), M.NORM])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        return self.tf(load_and_preprocess(it['path'])), int(it['label'])


@torch.no_grad()
def predict(model, xs, dev, snr_db, seed):
    """xs: list of preloaded input tensors."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    return torch.cat([model(x, snr_db, gen).argmax(1).cpu() for x in xs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+', default=['fig3a', 'fig3b'], choices=['fig3a', 'fig3b'])
    ap.add_argument('--seeds', nargs='+', type=int, default=list(range(1, 11)))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device('cuda')
    deit = M.load_deit().to(dev).eval()

    xs, ys = [], []
    for x, y in DataLoader(TestSet(), batch_size=256, num_workers=8):
        xs.append(x.to(dev))
        ys.append(y)
    y = torch.cat(ys)
    orig = torch.cat([deit(x).argmax(1).cpu() for x in xs])
    orig_acc = 100 * float((orig == y).float().mean())
    print(f'original DeiT top-1 {orig_acc:.2f} (n={len(y)})', flush=True)

    jobs = []
    if 'fig3a' in args.only:
        jobs += [('fig3a', '3dB', r, 3.0) for r in R_LIST]
    if 'fig3b' in args.only:
        jobs += [('fig3b', 'U-20to20', SWEEP_R, s) for s in SWEEP_SNRS]

    for exp, train, r, snr in jobs:
        run = f'vitae_{train}_r{r}'
        ck = torch.load(f'{P}/{run}/ckpt_last.pth', map_location='cpu')
        model = M.ViTAE(deit, ck['r'], ck.get('sym_scale', False))
        model.ae.load_state_dict(ck['ae'])
        model.ae.to(dev).eval()
        cu = M.N_TOK * model.ae.o
        accs = []
        for sd in args.seeds:
            pred = predict(model, xs, dev, snr, sd)
            correct = (pred == y).numpy()
            acc = 100 * float(correct.mean())
            accs.append(acc)
            rec = dict(exp=exp, model=run, ckpt_epoch=ck['epoch'], r=float(r), o=model.ae.o, snr_db=snr,
                       channel_seed=sd, n=len(y), top1_accuracy=acc, avg_channel_use=cu,
                       latency_ms=cu / CU_PER_MS, original_top1=orig_acc,
                       correct=correct.astype(int).tolist())
            json.dump(rec, open(f'{OUT}/{exp}_r{r}_snr{snr}dB_cs{sd}.json', 'w'))
        print(f'{exp} {run} (ep {ck["epoch"]}) @ {snr} dB  CU {cu}  {cu / CU_PER_MS:.2f} ms  '
              f'top-1 {np.mean(accs):.2f} ± {np.std(accs, ddof=1):.2f}', flush=True)


if __name__ == '__main__':
    main()
