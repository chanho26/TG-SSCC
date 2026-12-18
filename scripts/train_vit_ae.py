"""Trains the ViT + AE baseline (re-implementation of Devoto et al.).

Input: compression ratio r, training SNR (or SNR range), ImageNet training list.
Output: outputs/vit_ae/<run-name>/ with the trained model.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.deit_attention_extractor import LetterboxPad  # noqa: E402

OUT_ROOT = f"{os.environ.get('TGSSCC_OUT', 'outputs')}/vit_ae"
LISTS = 'data/lists'
CACHE = f"{os.environ.get('TGSSCC_OUT', 'outputs')}/_cache"
SPLIT = 3
N_TOK = 197
DIM = 192
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def _lb224(path):
    return np.asarray(LetterboxPad(224)(Image.open(path).convert('RGB')))


def letterbox_cache(list_name):
    """Builds letterboxed 224 uint8 images of the list once (same PIL path as the evaluation pipeline)."""
    os.makedirs(CACHE, exist_ok=True)
    path = f'{CACHE}/{list_name}_lb224.npz'
    if os.path.exists(path):
        d = np.load(path)
        return d['x'], d['y']
    items = json.load(open(f'{LISTS}/{list_name}.json'))['images']
    from multiprocessing import Pool
    with Pool(16) as pool:
        xs = np.stack(pool.map(_lb224, [it['path'] for it in items], chunksize=64))
    ys = np.array([it['label'] for it in items], np.int64)
    np.savez(path, x=xs, y=ys)
    return xs, ys


class Cached(Dataset):
    def __init__(self, xs, ys, train):
        self.xs, self.ys = xs, ys
        aug = [T.RandAugment(2, 9), T.ColorJitter((0.6, 1.4), (0.6, 1.4), (0.6, 1.4), 0),
               T.RandomHorizontalFlip()] if train else []
        self.tf = T.Compose(aug + [T.ToTensor(), NORM])

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.xs[i])), int(self.ys[i])


def mlp(i, o, n_layers=3):
    s = np.linspace(i, o, n_layers + 1, dtype=int)
    layers = []
    for a, b in zip(s[:-1], s[1:]):
        layers += [nn.Linear(int(a), int(b)), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class AE(nn.Module):
    def __init__(self, r, d=DIM, sym_scale=False):
        super().__init__()
        self.o = max(int(d * r), 1)
        self.gain = float(np.sqrt(self.o)) if sym_scale else 1.0
        self.enc_re, self.enc_im = mlp(d, self.o), mlp(d, self.o)
        self.dec = mlp(2 * self.o, d)

    def encode(self, h):
        s = torch.complex(self.enc_re(h), self.enc_im(h))
        return self.gain * s / torch.linalg.vector_norm(s, dim=-1, keepdim=True)

    def decode(self, s):
        return self.dec(torch.cat([s.real, s.imag], -1))


def awgn(s, snr_db, gen=None):
    """snr_db: float or (B,) tensor (per-image SNR)."""
    if torch.is_tensor(snr_db):
        snr_db = snr_db.view(-1, *([1] * (s.dim() - 1)))
    p = s.abs().pow(2).mean(-1, keepdim=True)
    std = torch.sqrt(p / 10 ** (snr_db / 10))
    n = torch.complex(torch.randn(s.shape, device=s.device, generator=gen),
                      torch.randn(s.shape, device=s.device, generator=gen)) / np.sqrt(2)
    return s + n * std


class ViTAE(nn.Module):
    def __init__(self, deit, r, sym_scale=False):
        super().__init__()
        self.vit, self.ae = deit, AE(r, sym_scale=sym_scale)

    @property
    def cu(self):
        return N_TOK * self.ae.o

    def front(self, x):
        """Output tokens of blocks 1-3 (AE input, target of the token MSE)."""
        v = self.vit
        return v.blocks[:SPLIT](v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x)))))

    def back(self, h):
        """block 4–12 + norm + head."""
        v = self.vit
        return v.forward_head(v.norm(v.blocks[SPLIT:](h)))

    def tx(self, x):
        return self.ae.encode(self.front(x))

    def rx(self, s):
        return self.back(self.ae.decode(s))

    def forward(self, x, snr_db, gen=None):
        return self.rx(awgn(self.tx(x), snr_db, gen))


def load_deit():
    return torch.hub.load('facebookresearch/deit:main', 'deit_tiny_patch16_224', pretrained=True)


@torch.no_grad()
def evaluate(model, loader, dev, snr_db, seed=1234):
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    c = n = 0
    for x, y in loader:
        p = model(x.to(dev), snr_db, gen).argmax(1).cpu()
        c += int((p == y).sum())
        n += len(y)
    return 100 * c / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snr', type=float, required=True,
                    help='fixed training SNR (dB). With --snr-range, used only as the validation SNR (best-epoch selection)')
    ap.add_argument('--snr-range', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='draw the training SNR per image from U[LO, HI] dB (robust training of the original paper: -20 20)')
    ap.add_argument('--r', type=float, required=True, help='token compression ratio r = o/192')
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--train-after', action=argparse.BooleanOptionalAction, default=True,
                    help='also train blocks 4-12 (original code, freeze_model=Yes). With --no-train-after, only the AE')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-3, help='AE lr (1e-3 in the original paper)')
    ap.add_argument('--reset-opt', action='store_true',
                    help='reset the Adam state when switching from warm-up (token MSE) to CE')
    ap.add_argument('--ce-lr-scale', type=float, default=1.0, help='lr scale in the CE phase (diagnostic)')
    ap.add_argument('--lr-after', type=float, default=None,
                    help='lr of blocks 4-12. Default: same as --lr (original code)')
    ap.add_argument('--kd', type=float, default=0.0,
                    help='KD weight: KL(original DeiT output || AE path output) * T^2. Not in the original paper')
    ap.add_argument('--kd-t', type=float, default=1.0, help='KD temperature')
    ap.add_argument('--tok-mse', type=float, default=0.0,
                    help='token reconstruction weight: MSE(reconstructed tokens, block 3 output)/Var(block 3 output). Not in the original paper')
    ap.add_argument('--clip', type=float, default=0.0,
                    help='gradient norm clipping (original code: gradient_clipping_value 1). 0 = off')
    ap.add_argument('--sym-scale', action='store_true',
                    help='normalize the encoder output to unit average power per symbol (original code: unit norm per token). Diagnostic')
    ap.add_argument('--mse-warmup', type=int, default=0,
                    help='train with the token MSE only for the first N epochs (same loss as the mse mode of the original code). Diagnostic')
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--train-limit', type=int, default=None)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = f'{OUT_ROOT}/{args.run_name}'
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(f'{out}/args.json', 'w'), indent=1)
    logf = open(f'{out}/log.txt', 'a')

    def log(s):
        s = f'[{time.strftime("%m-%d %H:%M:%S")}] {s}'
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()

    dev = torch.device('cuda')
    xs, ys = letterbox_cache('p4_train_seed44')
    vx, vy = letterbox_cache('p4_val_seed44')
    if args.train_limit:
        idx = np.random.RandomState(args.seed).choice(len(ys), args.train_limit, replace=False)
        xs, ys = xs[idx], ys[idx]
    tl = DataLoader(Cached(xs, ys, True), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=False, persistent_workers=True, pin_memory=True)
    vl = DataLoader(Cached(vx, vy, False), batch_size=256, shuffle=False, num_workers=2)

    model = ViTAE(load_deit(), args.r, args.sym_scale).to(dev)
    for p in model.vit.parameters():
        p.requires_grad_(False)
    params = list(model.ae.parameters())
    groups = [dict(params=list(model.ae.parameters()), lr=args.lr)]
    lr_after = args.lr if args.lr_after is None else args.lr_after
    if args.train_after and lr_after > 0:
        for p in model.vit.blocks[SPLIT:].parameters():
            p.requires_grad_(True)
        params += list(model.vit.blocks[SPLIT:].parameters())
        groups.append(dict(params=list(model.vit.blocks[SPLIT:].parameters()), lr=lr_after))
    else:
        args.train_after = False
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    log(f'args {vars(args)}')
    log(f'train {len(ys)} val {len(vy)}  o {model.ae.o}  CU/img {model.cu}  '
        f'trainable {sum(p.numel() for p in params):,}')

    hist, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        if args.mse_warmup and ep == args.mse_warmup + 1 and (args.reset_opt or args.ce_lr_scale != 1.0):
            cur = sch.get_last_lr()
            if args.reset_opt:
                opt = torch.optim.Adam([dict(params=g['params']) for g in opt.param_groups])
            for g, c, g0 in zip(opt.param_groups, cur, groups):
                g['lr'], g['initial_lr'] = c * args.ce_lr_scale, g0['lr'] * args.ce_lr_scale
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6,
                                                             last_epoch=args.mse_warmup - 1)
            log(f'switch to CE: reset_opt {args.reset_opt}  ce_lr_scale {args.ce_lr_scale}  lr {sch.get_last_lr()}')
        model.train()
        model.vit.blocks[:SPLIT].eval()
        t0, tot, nb, acc = time.time(), 0.0, 0, 0.0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if args.snr_range:
                lo, hi = args.snr_range
                snr = lo + (hi - lo) * torch.rand(len(x), device=dev)
            else:
                snr = args.snr
            if args.kd or args.tok_mse or args.mse_warmup:
                assert not args.train_after, 'KD/token MSE/warm-up are used only when training the AE alone (teacher and target tokens = fixed original path)'
                h = model.front(x)
                hd = model.ae.decode(awgn(model.ae.encode(h), snr))
                logits = model.back(hd)
                loss = F.cross_entropy(logits, y)
                if ep <= args.mse_warmup:
                    loss = F.mse_loss(hd, h) / h.var().detach()
                elif args.kd:
                    with torch.no_grad():
                        t = model.back(h)
                    T = args.kd_t
                    loss = loss + args.kd * T * T * F.kl_div(F.log_softmax(logits / T, 1), F.log_softmax(t / T, 1),
                                                             log_target=True, reduction='batchmean')
                if args.tok_mse and ep > args.mse_warmup:
                    loss = loss + args.tok_mse * F.mse_loss(hd, h) / h.var().detach()
            else:
                logits = model(x, snr)
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step()
            tot += loss.item()
            acc += float((logits.argmax(1) == y).float().mean()) * 100
            nb += 1
        sch.step()
        v = evaluate(model, vl, dev, args.snr)
        rec = dict(epoch=ep, loss=tot / nb, train_acc=acc / nb, val_top1=v, lr=sch.get_last_lr(),
                   sec=time.time() - t0)
        hist.append(rec)
        json.dump(hist, open(f'{out}/history.json', 'w'), indent=1)
        ck = {'ae': model.ae.state_dict(),
              'blocks_after': model.vit.blocks[SPLIT:].state_dict() if args.train_after else None,
              'r': args.r, 'o': model.ae.o, 'sym_scale': args.sym_scale, 'snr': args.snr, 'epoch': ep}
        if ep > args.mse_warmup and v > best:
            best = v
            torch.save(ck, f'{out}/ckpt_best.pth')
        torch.save(ck, f'{out}/ckpt_last.pth')
        log(f'epoch {ep} loss {rec["loss"]:.4f} train_acc {rec["train_acc"]:.2f} val {v:.2f} '
            f'(best {best:.2f}) {rec["sec"]:.0f}s')
    log(f'done. best val top1 {best:.2f}')


if __name__ == '__main__':
    main()
