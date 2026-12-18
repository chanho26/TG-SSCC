# Thinking in Tokens, Talking in Bits: evaluation code

Code for the link-level evaluation (Section IV) of

> C. Park, B. Park, S. Kwon, S. Lee, and N. Lee, "Thinking in Tokens, Talking in Bits: A Practical
> Interface for Token Communication," *IEEE Communications Magazine* (under review).

This README lists the steps that reproduce Figs. 3 and 5 of the paper.

| Figure | Content |
|---|---|
| Fig. 3(a) | ImageNet classification, SNR-matched (3 dB) |
| Fig. 3(b) | ImageNet classification, SNR sweep |
| Fig. 3(c) | COCO object detection, SNR sweep |
| Fig. 5 | Relevance and channel-order ablations |

Program files for link-level simulation are provided.

## 1. Setup

```bash
conda create -n tgsscc python=3.11 && conda activate tgsscc
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
(cd implementation/source_coding && python setup.py build_ext --inplace)
```

The last line builds the Cython Huffman codec. It is required: without it, a Python fallback is used,
which decodes bitstreams corrupted by channel errors differently and gives different numbers.

Fig. 5 also uses the Places365 ResNet-18:

```bash
mkdir -p ~/.cache/torch/hub/checkpoints
wget -P ~/.cache/torch/hub/checkpoints http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar
```

DeiT-Tiny and YOLOS-Tiny are downloaded automatically on first use.

## 2. Data

**ImageNet** (Figs. 3(a), (b), 5, and the training of the baselines). With your copy of the ILSVRC2012
validation set:

```bash
python scripts/prepare_imagenet.py --imagenet-val /path/to/ILSVRC2012/val
```

**COCO 2017 validation set** (Fig. 3(c)):

```bash
mkdir -p data/coco
wget -P data/coco http://images.cocodataset.org/zips/val2017.zip
wget -P data/coco http://images.cocodataset.org/annotations/annotations_trainval2017.zip
(cd data/coco && unzip -q val2017.zip && unzip -q annotations_trainval2017.zip)
```

**DIV2K training set** (only for fine-tuning NTSCC to 3 dB, Section 3.1):

```bash
wget -P data http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
(cd data && unzip -q DIV2K_train_HR.zip)
```

## 3. Baselines from other works

### 3.1 NTSCC (Dai et al.)

The NTSCC code is not included. Clone it and apply our changes:

```bash
bash setup_ntscc.sh
```

This clones https://github.com/wsxtyrdd/NTSCC_JSAC22 into `implementation/jscc/NTSCC` (commit `dd3c745`)
and applies `third_party/ntscc_tgsscc.patch`.

Download the pretrained "NTSCC w/o z" model (quality 1, 10 dB) from the Google Drive folder linked in the
NTSCC README (https://drive.google.com/drive/folders/1qNRu_08-O5-lkqo3Sht48FCLITqqK6t-), and place it as

```
implementation/jscc/checkpoints/PSNR_10dB_without_z/ntscc_hyperprior_quality_1_psnr.pth
```

Fine-tune it for 3 dB (used in Fig. 3(a)):

```bash
(cd implementation/jscc/NTSCC && python finetune_snr.py --quality 1 --snr 3 --epochs 100)
```

### 3.2 NTSCC fine-tuned for classification

Needs the 10 dB model of Section 3.1.

```bash
bash scripts/train_task_ntscc.sh
```

### 3.3 ViT + AE (Devoto et al.)

ViT + AE is our re-implementation of Devoto et al. It trains 9 models.

```bash
bash scripts/train_vit_ae.sh
```

Training is stochastic, so re-trained baselines give slightly different points from the paper.

## 4. Reproducing the figures

Run from the repository root. Every runner skips finished jobs and accepts `--dry-run`, `--seeds N`,
and `--image-limit N`.

```bash
# Fig. 3(a), (b)
python scripts/run_fig3.py --jobs 8
python scripts/run_task_ntscc_eval.py --jobs 6
python scripts/eval_vit_ae.py

# Fig. 3(c)
python scripts/run_fig3c.py --jobs 6
python scripts/coco_map.py outputs/fig3c_det_snr_sweep
python scripts/eval_vit_ae_det.py

# Fig. 5 (after Fig. 3(b))
python scripts/run_fig5.py --jobs 8

# Plots
python scripts/plot_figures.py
```

The figures are written to `outputs/figures/` (`ms_fig3a.pdf`, `ms_fig3b.pdf`, `ms_fig3c.pdf`,
`ms_fig5a.pdf`, `ms_fig5b.pdf`, and the legends).

To check the whole chain quickly (4 images, one seed, a few training steps, results in `outputs_toy/`):

```bash
bash scripts/toy_test.sh
```

## Acknowledgments

- NTSCC: Dai et al., https://github.com/wsxtyrdd/NTSCC_JSAC22
- DeiT: Touvron et al., https://github.com/facebookresearch/deit
- YOLOS: Fang et al., https://github.com/hustvl/YOLOS
- Places365 ResNet-18: Zhou et al., MIT CSAIL
- ViT + AE: re-implementation of A. Devoto, J. Pomponi, M. Merluzzi, P. Di Lorenzo, and S. Scardapane,
  "Adaptive semantic token communication for transformer-based edge inference," *IEEE Trans. Mach.
  Learn. Commun. Netw.*, vol. 4, pp. 422-437, 2026. No code or model of the original authors is used.

## License

Apache License 2.0 (see `LICENSE`). The NTSCC code, the pretrained models, ImageNet, COCO, and DIV2K are
not part of this repository and remain under the terms of their owners.

## Repository structure

```
TG-SSCC/
├── README.md
├── requirements.txt
├── LICENSE
├── setup_ntscc.sh               Clones NTSCC and applies our patch
├── third_party/
│   └── ntscc_tgsscc.patch       Our changes to the NTSCC code (no model parameters)
├── run_classification.py        One classification run (one setting, one channel seed)
├── run_detection.py             One COCO detection run (YOLOS-Tiny instead of DeiT-Tiny)
├── implementation/
│   ├── source_coding/           Attention JPEG, quality map, rate allocation, Huffman codec
│   ├── channel_coding/          5G NR polar code (CRC-aided SCL decoding)
│   ├── awgn_channel/            4-QAM and AWGN channel, transmitter-receiver link
│   ├── jscc/                    NTSCC and TG-JSCC in the common interface
│   └── retransmission/          Concealment of failed patches
├── utils/                       DeiT attention, YOLOS detector, relevance estimators, image I/O
├── scripts/
│   ├── experiments.py           Settings of all figures and the job runner
│   ├── run_fig3.py              Fig. 3(a), (b)
│   ├── run_fig3c.py             Fig. 3(c)
│   ├── run_fig5.py              Fig. 5
│   ├── coco_map.py              COCO mAP of the detection results
│   ├── train_task_ntscc.sh/.py  Training of NTSCC fine-tuned for classification
│   ├── run_task_ntscc_eval.py   Its evaluation
│   ├── train_vit_ae.sh/.py      Training of ViT + AE
│   ├── eval_vit_ae.py           Its classification evaluation
│   ├── eval_vit_ae_det.py       Its detection evaluation
│   ├── plot_figures.py          Figs. 3 and 5 (plot_P0/P3/P4/det.py are its helpers)
│   ├── derived_metrics.py       Summary entries of a result JSON
│   ├── patch_fail.py            Failed-patch mask at the receiver
│   ├── prepare_imagenet.py      Links the ImageNet images used here
│   └── toy_test.sh              Quick test of all steps
└── data/lists/                  Fixed test and training image lists (images not included)
```
