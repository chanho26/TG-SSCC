#!/bin/bash
# Trains the NTSCC fine-tuned for classification at 3 dB (Fig. 3(a)) and 10 dB (Fig. 3(b)).
# Output: outputs/task_ntscc/task-ntscc_{3,10}dB/
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p outputs/_logs/task_ntscc
for snr in 3 10; do
  $PY scripts/train_task_ntscc.py --snr $snr --run-name task-ntscc_${snr}dB --alpha 30 --beta 0.1 --lam 256 \
      --lr 1e-5 --epochs ${EPOCHS:-10} --eta-range 0.5 0.5 --workers 8 --threads 6 ${EXTRA:-} \
      > outputs/_logs/task_ntscc/task-ntscc_${snr}dB.out 2>&1 &
done
wait
