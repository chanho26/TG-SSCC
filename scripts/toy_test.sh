#!/bin/bash
# Quick test of every step on 4 images, one channel seed, and a few training steps.
# Output: outputs_toy/
set -e
cd "$(dirname "$0")/.."
export TGSSCC_OUT=${TGSSCC_OUT:-outputs_toy}
PY=${PY:-python}
J=${JOBS:-4}
N=4
echo "== NTSCC: fine-tuning for 3 dB (tiny)"
export NTSCC_CKPT_DIR=$(pwd)/$TGSSCC_OUT/ntscc_checkpoints
mkdir -p $NTSCC_CKPT_DIR $TGSSCC_OUT/_logs $TGSSCC_OUT/ntscc_train
ln -sfn $(pwd)/implementation/jscc/checkpoints/PSNR_10dB_without_z $NTSCC_CKPT_DIR/PSNR_10dB_without_z
$PY - "$TGSSCC_OUT/ntscc_train" <<'PYEOF'
import json, os, sys
from PIL import Image
out, n = sys.argv[1], 0
for it in json.load(open('data/lists/p4_train_seed44.json'))['images']:
    p = os.path.abspath(it['path'])
    if min(Image.open(p).size) >= 256:
        dst = os.path.join(out, os.path.splitext(os.path.basename(p))[0] + '.jpg')
        if not os.path.lexists(dst): os.symlink(p, dst)
        n += 1
    if n == 16: break
PYEOF
(cd implementation/jscc/NTSCC && NTSCC_TRAIN_DIR=../../../$TGSSCC_OUT/ntscc_train $PY finetune_snr.py --quality 1 --snr 3 --epochs 1 \
    > ../../../$TGSSCC_OUT/_logs/toy_ntscc_finetune_3dB.out 2>&1)
echo "== Fig. 3(a), (b): digital schemes, NTSCC, TG-JSCC";  $PY scripts/run_fig3.py --jobs $J --seeds 1 --image-limit $N
echo "== Fig. 5: ablations";                        $PY scripts/run_fig5.py --jobs $J --seeds 1 --image-limit $N
echo "== Fig. 3(a), (b): NTSCC fine-tuned for classification (tiny training)"
mkdir -p $TGSSCC_OUT/_logs
for snr in 3 10; do
  $PY scripts/train_task_ntscc.py --snr $snr --run-name task-ntscc_${snr}dB --alpha 30 --beta 0.1 --lam 256 \
      --lr 1e-5 --epochs 1 --eta-range 0.5 0.5 --train-limit 32 --val-limit 8 --workers 2 --threads 4 \
      > $TGSSCC_OUT/_logs/toy_task-ntscc_${snr}dB.out 2>&1
done
$PY scripts/run_task_ntscc_eval.py --jobs $J --seeds 1 --image-limit $N
echo "== Fig. 3(b), (c): ViT + AE (one model, tiny training)"
$PY scripts/train_vit_ae.py --snr 3 --snr-range -20 20 --r 2.0 --run-name vitae_U-20to20_r2.0 --epochs 2 \
    --mse-warmup 1 --lr-after 0 --clip 1 --train-limit 256 --workers 2 --threads 4 \
    > $TGSSCC_OUT/_logs/toy_vitae.out 2>&1
$PY scripts/eval_vit_ae.py --only fig3b --seeds 1
echo "== Fig. 3(c): COCO detection"
$PY scripts/run_fig3c.py --jobs $J --seeds 1 --image-limit $N
$PY scripts/coco_map.py $TGSSCC_OUT/fig3c_det_snr_sweep
$PY scripts/eval_vit_ae_det.py --seeds 1 --image-limit $N
echo "== Plots"; $PY scripts/plot_figures.py
echo "Toy test finished. Figures: $TGSSCC_OUT/figures/"
