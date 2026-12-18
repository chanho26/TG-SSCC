"""Evaluates ViT + AE in the detection SNR sweep of Fig. 3(c).

Input: ViT + AE model trained with r = 2.0 over SNR ~ U[-20, 20] dB, COCO image list.
Output: outputs/vit_ae/eval_det/*.json (the receiver outputs class scores only, so the mAP is 0).
"""
import argparse
import json
import os
import sys

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from utils.images_utils import load_and_preprocess  # noqa: E402
from utils.deit_attention_extractor import LetterboxPad  # noqa: E402
import train_vit_ae as M  # noqa: E402
from coco_map import coco_ap  # noqa: E402

P = f"{os.environ.get('TGSSCC_OUT', 'outputs')}/vit_ae"
OUT = f'{P}/eval_det'
TEST = 'data/lists/coco_test_seed42_1000.json'
CU_PER_MS = 15000
R = '2.0'
SNRS = [x / 2 for x in range(-3, 8)]


class TestSet(Dataset):
    def __init__(self, limit=None):
        items = json.load(open(TEST))['images']
        if limit:
            idx = sorted({round(i * (len(items) - 1) / max(1, limit - 1)) for i in range(limit)})
            items = [items[i] for i in idx]
        self.items = items
        self.tf = T.Compose([LetterboxPad(224), T.ToTensor(), M.NORM])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        return self.tf(load_and_preprocess(it['path'])), int(it['image_id'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--image-limit', type=int, default=None, help='use N evenly spaced test images (quick test)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device('cuda')
    deit = M.load_deit().to(dev).eval()
    xs, ids = [], []
    for x, i in DataLoader(TestSet(args.image_limit), batch_size=250, num_workers=8):
        xs.append(x.to(dev))
        ids += i.tolist()

    run = f'vitae_U-20to20_r{R}'
    ck = torch.load(f'{P}/{run}/ckpt_last.pth', map_location='cpu')
    model = M.ViTAE(deit, ck['r'], ck.get('sym_scale', False))
    model.ae.load_state_dict(ck['ae'])
    model.ae.to(dev).eval()
    cu = M.N_TOK * model.ae.o

    for snr in SNRS:
        for sd in args.seeds:
            gen = torch.Generator(device=dev).manual_seed(sd)
            with torch.no_grad():
                top5 = torch.cat([model(x, snr, gen).topk(5, 1).indices.cpu() for x in xs]).tolist()
            dets = {i: [] for i in ids}
            m = coco_ap(dets)
            rec = dict(scheme='vitae', model=run, ckpt_epoch=ck['epoch'], r=float(R), o=model.ae.o,
                       snr_db=snr, channel_seed=sd, n=len(ids), avg_channel_use=cu, latency_ms=cu / CU_PER_MS,
                       receiver_output='ImageNet-1k class scores (no image, no boxes)', **m,
                       per_image=[dict(image_id=i, n_detections=0, received_top5_imagenet=t)
                                  for i, t in zip(ids, top5)])
            json.dump(rec, open(f'{OUT}/fig3c_r{R}_snr{snr}dB_cs{sd}.json', 'w'))
            print(f'ViT + AE {run} @ {snr} dB cs{sd}: CU {cu} ({cu / CU_PER_MS:.2f} ms)  mAP {m["AP"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
