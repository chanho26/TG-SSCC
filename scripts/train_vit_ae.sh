#!/bin/bash
# Trains the 9 ViT + AE models: 8 compression ratios at 3 dB (Fig. 3(a)), r = 2.0 over U[-20, 20] dB (Fig. 3(b), (c)).
# Output: outputs/vit_ae/<run-name>/
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p outputs/_logs/vit_ae
JOBS=()
JOBS+=("--snr 3 --snr-range -20 20 --r 2.0 --run-name vitae_U-20to20_r2.0")
for r in ${R_LIST:-3.0 2.0 1.0 0.5 0.25 0.15 0.1 0.05}; do
  JOBS+=("--snr 3 --r $r --run-name vitae_3dB_r$r")
done
run() {
  rn=${@: -1}
  $PY scripts/train_vit_ae.py "$@" --lr-after 0 --mse-warmup 5 --clip 1 --epochs ${EPOCHS:-100} --seed 0 \
      --workers 5 --threads 3 ${EXTRA:-} > outputs/_logs/vit_ae/$rn.out 2>&1
  echo "finished $rn (exit $?)"
}
export -f run; export PY EPOCHS EXTRA
printf '%s\n' "${JOBS[@]}" | xargs -P ${PARALLEL:-3} -I{} bash -c 'run {}'
