"""Fine-tunes NTSCC for classification with a frozen DeiT-Tiny.

Input: NTSCC w/o z model (10 dB, quality 1), ImageNet training list, channel SNR.
Output: outputs/task_ntscc/<run-name>/ with the trained model.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.attention_utils import letterbox_content_box  # noqa: E402
from utils.deit_attention_extractor import LetterboxPad  # noqa: E402
from implementation.jscc.ntscc_method import NTSCCMethod  # noqa: E402

OUT_ROOT = f"{os.environ.get('TGSSCC_OUT', 'outputs')}/task_ntscc"
LISTS = 'data/lists'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
FILL = torch.tensor([124, 117, 104], dtype=torch.float32).view(3, 1, 1) / 255.


class ImgList(Dataset):
    def __init__(self, path, limit=None, flip=False, seed=0):
        items = json.load(open(path))['images']
        if limit:
            items = random.Random(seed).sample(items, min(limit, len(items)))
        self.items, self.flip = items, flip

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it['path']).convert('RGB')
        W, H = img.size
        if self.flip and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        x = torch.from_numpy(np.asarray(img.resize((256, 256), Image.Resampling.LANCZOS))).permute(2, 0, 1)
        return x.float() / 255., it['label'], W, H


def to_deit_diff(xhat, Ws, Hs):
    """x_hat (B,3,256,256) -> DeiT input (B,3,224,224), differentiable approximation."""
    outs = []
    for i in range(xhat.shape[0]):
        x0, y0, x1, y1 = letterbox_content_box(int(Ws[i]), int(Hs[i]), size=224)
        r = F.interpolate(xhat[i:i + 1], size=(y1 - y0, x1 - x0), mode='bilinear', antialias=True,
                          align_corners=False)
        pads = (x0, 224 - x1, y0, 224 - y1)
        m = F.pad(torch.ones_like(r[:, :1]), pads)
        outs.append(F.pad(r, pads) + (1 - m) * FILL.to(r.device))
    x = torch.cat(outs)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


_LB = LetterboxPad(224)


def to_deit_exact(xhat, W, H):
    """Same path as the evaluation pipeline (one image): uint8 -> original size (LANCZOS) -> letterbox ->
    normalize."""
    r = (xhat[0].detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    img = _LB(Image.fromarray(r).resize((int(W), int(H)), Image.Resampling.LANCZOS))
    x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.
    return ((x - MEAN) / STD).unsqueeze(0)


def load_ntscc(snr):
    m = NTSCCMethod(quality=1, snr_db=snr, channel_enabled=True, snr_matched=False)
    m._ensure_model()
    net = m._model
    net.channel.chan_param = float(snr)
    return net


@torch.no_grad()
def y_cu_fn(net, x):
    """Computes only the Tx-side y feature selection and returns eta -> number of complex y symbols (same as
    ntscc_method._y_cu_fn)."""
    net.update_resolution(x.shape[2], x.shape[3])
    _, _, _, _, y, _, _, _ = net.forward_NTC(x, require_probs=True)
    scales, means = net.hs(net.ha(y)).chunk(2, 1)
    lik = net.feature_probs_based_Gaussian(y, means, scales)

    def f(eta):
        _, mask, _ = net.fe(y, lik, eta=eta)
        return int(mask.bool().sum().item()) // 2
    return f


def search_eta(f, target, lo=0.02, hi=1000.0, n_iter=25):
    """Largest eta with y CU <= target (log bisection, same as ntscc_method._search_eta)."""
    if f(hi) <= target:
        return hi
    if f(lo) > target:
        return lo
    llo, lhi = math.log(lo), math.log(hi)
    for _ in range(n_iter):
        mid = 0.5 * (llo + lhi)
        if f(math.exp(mid)) <= target:
            llo = mid
        else:
            lhi = mid
    return math.exp(llo)


@torch.no_grad()
def ref_y_cu(net, loader, dev):
    """Per-image y CU of the original model (default eta)."""
    net.eval()
    return [y_cu_fn(net, x.to(dev))(net.eta) for x, _, _, _ in loader]


@torch.no_grad()
def validate(net, deit, loader, dev, seed=1234, ref=None):
    net.eval()
    torch.manual_seed(seed)
    n = c_ex = c_df = c_m = 0
    psnr = cu = bpp = psnr_m = cu_m = 0.0
    eta0 = net.eta
    for i, (x, y, W, H) in enumerate(loader):
        x = x.to(dev)
        if ref is not None:
            net.eta = search_eta(y_cu_fn(net, x), ref[i])
            _, _, _, mse_m, cbr_m, _, xh_m = net(x)
            net.eta = eta0
            c_m += int(deit(to_deit_exact(xh_m, W[0], H[0]).to(dev)).argmax(1).item() == int(y[0]))
            psnr_m += 10 * math.log10(255. ** 2 / max(mse_m.item(), 1e-10))
            cu_m += float(cbr_m) * 256 * 256 * 3
        _, bpp_y, bpp_z, mse, cbr, _, xh = net(x)
        p_ex = deit(to_deit_exact(xh, W[0], H[0]).to(dev)).argmax(1).item()
        p_df = deit(to_deit_diff(xh, W, H)).argmax(1).item()
        c_ex += int(p_ex == int(y[0]))
        c_df += int(p_df == int(y[0]))
        psnr += 10 * math.log10(255. ** 2 / max(mse.item(), 1e-10))
        cu += float(cbr) * 256 * 256 * 3
        bpp += float(bpp_y + bpp_z)
        n += 1
    out = dict(top1=100 * c_ex / n, top1_diff=100 * c_df / n, psnr=psnr / n, cu=cu / n, bpp=bpp / n, n=n)
    if ref is not None:
        out.update(top1_cu=100 * c_m / n, psnr_cu=psnr_m / n, cu_cu=cu_m / n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snr', type=float, required=True)
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--alpha', type=float, default=100.0, help='CE weight')
    ap.add_argument('--beta', type=float, default=0.1, help='weight of MSE_ntscc (1 in the original)')
    ap.add_argument('--lam', type=float, default=256.0,
                    help='rate weight lambda (NTC term). quality 1 = lambda 256 (NTSCC paper, lambda in {256,64,16,4}, eta=0.2)')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--aux-lr', type=float, default=1e-3)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--train-limit', type=int, default=None)
    ap.add_argument('--val-limit', type=int, default=None)
    ap.add_argument('--val-every', type=int, default=1)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eta-range', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='draw eta per training batch from log-uniform[LO, HI] (multi-rate training). '
                         'Default: fixed eta (0.2) as in the original. Validation always uses the default eta (+ CU matching)')
    ap.add_argument('--val-etas', type=float, nargs='*', default=[],
                    help='extra validation (top-1, CU) at these fixed etas at epoch 0 and the last epoch, without matching')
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
    net = load_ntscc(args.snr)
    deit = torch.hub.load('facebookresearch/deit:main', 'deit_tiny_patch16_224', pretrained=True).to(dev).eval()
    for p in deit.parameters():
        p.requires_grad_(False)

    tr = ImgList(f'{LISTS}/p4_train_seed44.json', args.train_limit, flip=True, seed=args.seed)
    va = ImgList(f'{LISTS}/p4_val_seed44.json', args.val_limit, seed=1)
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=True)
    vl = DataLoader(va, batch_size=1, shuffle=False, num_workers=args.workers)
    log(f'args {vars(args)}')
    log(f'train {len(tr)}  val {len(va)}  ckpt PSNR_10dB_without_z q1  channel AWGN {net.channel.chan_param} dB  eta {net.eta}')

    G = [p for n, p in net.named_parameters() if not n.endswith('.quantiles')]
    A = [p for n, p in net.named_parameters() if n.endswith('.quantiles')]
    opt, aux_opt = torch.optim.Adam(G, lr=args.lr), torch.optim.Adam(A, lr=args.aux_lr)

    hist = []
    ref = ref_y_cu(net, vl, dev)
    v = validate(net, deit, vl, dev, ref=ref)
    log(f'epoch 0 (original) val {v}')
    hist.append(dict(epoch=0, val=v))
    best = v['top1_cu']
    torch.save(net.state_dict(), f'{out}/ckpt_best.pth')
    eta0 = net.eta

    def val_etas(tag):
        r = {}
        for e in args.val_etas:
            net.eta = e
            vv = validate(net, deit, vl, dev)
            r[str(e)] = dict(top1=vv['top1'], psnr=vv['psnr'], cu=vv['cu'])
        net.eta = eta0
        if r:
            log(f'{tag} val per eta {r}')
        return r
    hist[0]['val_etas'] = val_etas('epoch 0 (original)')
    lo_hi = [math.log(x) for x in args.eta_range] if args.eta_range else None

    for ep in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        agg = dict(loss=0., ce=0., mse_ntscc=0., mse_ntc=0., bpp=0., cu=0., acc=0.)
        nb = 0
        for bi, (x, y, W, H) in enumerate(tl):
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            if lo_hi:
                net.eta = math.exp(random.uniform(*lo_hi))
            mse_ntc, bpp_y, bpp_z, mse_ntscc, cbr, _, xh = net(x)
            logits = deit(to_deit_diff(xh, W, H))
            ce = F.cross_entropy(logits, y)
            loss = mse_ntc + args.lam * (bpp_y + bpp_z) + args.beta * mse_ntscc + args.alpha * ce
            opt.zero_grad()
            aux_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            aux = net.aux_loss()
            aux.backward()
            aux_opt.step()
            nb += 1
            for k, val in (('loss', loss), ('ce', ce), ('mse_ntscc', mse_ntscc), ('mse_ntc', mse_ntc),
                           ('bpp', bpp_y + bpp_z)):
                agg[k] += float(val)
            agg['cu'] += float(cbr) * 256 * 256 * 3 / x.shape[0]
            agg['acc'] += float((logits.argmax(1) == y).float().mean()) * 100
            if bi % 100 == 0:
                log(f'  ep {ep} [{bi}/{len(tl)}] loss {float(loss):.2f} ce {float(ce):.3f} '
                    f'mse_ntscc {float(mse_ntscc):.1f} bpp {float(bpp_y + bpp_z):.4f} ({time.time() - t0:.0f}s)')
        net.eta = eta0
        tr_m = {k: v / nb for k, v in agg.items()}
        rec = dict(epoch=ep, train=tr_m, sec=time.time() - t0)
        if ep % args.val_every == 0 or ep == args.epochs:
            v = validate(net, deit, vl, dev, ref=ref)
            rec['val'] = v
            if v['top1'] > best:
                best = v['top1_cu']
                torch.save(net.state_dict(), f'{out}/ckpt_best.pth')
        torch.save(net.state_dict(), f'{out}/ckpt_last.pth')
        if ep == args.epochs:
            rec['val_etas'] = val_etas(f'epoch {ep}')
        hist.append(rec)
        json.dump(hist, open(f'{out}/history.json', 'w'), indent=1)
        log(f'epoch {ep} train {tr_m} val {rec.get("val")} ({rec["sec"]:.0f}s)')
    log(f'done. best val top1_cu {best:.2f} (for reference; the final model is ckpt_last)')


if __name__ == '__main__':
    main()
