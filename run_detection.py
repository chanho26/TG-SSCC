"""Runs the COCO detection experiment of Fig. 3(c) for one setting and one channel seed.

Input: COCO image list and the same options as run_classification.py.
Output: result JSON with the detections, channel use, and CRC results per image.
"""
import json
import os

import numpy as np
from PIL import Image

import run_classification as C
import implementation.source_coding.AttentionJPEGV3 as AJ3
from implementation.jscc.ntscc_method import NTSCCMethod
from utils.yolos_det import YolosDetector, GridRelevance, block_attn_from_grid

DET_KEY = 'top1_class'
_UNIFORM_196 = np.full(196, 1.0 / 196)


def _interp_block(attn, Bh, Bw, H, W, use_interp=True):
    if isinstance(attn, GridRelevance):
        return block_attn_from_grid(attn, Bh, Bw, H, W, use_interp=use_interp)
    raise TypeError('detection expects GridRelevance')


AJ3._interpolate_block_attention = _interp_block


def _det_list(dets):
    return np.round(np.asarray(dets, dtype=np.float64), 3).tolist()


class DetectionExperiment(C.CompressionExperiment):

    def __init__(self, *a, **kw):
        orig = C.AttentionExtractor
        C.AttentionExtractor = lambda **_: None
        try:
            super().__init__(*a, **kw)
        finally:
            C.AttentionExtractor = orig
        self.detector = YolosDetector()
        self._orig_hw = None

    def run_single_image(self, image_path, true_label=None):
        w, h = Image.open(image_path).size
        self._orig_hw = (h, w)
        return super().run_single_image(image_path, true_label=true_label)

    def _get_attention_rollout(self, pil_img):
        dets, rel = self.detector(np.asarray(pil_img, dtype=np.uint8), self._orig_hw, relevance=True)
        return rel, dets

    def _classify(self, img_array):
        dets, _ = self.detector(np.asarray(img_array, dtype=np.uint8), self._orig_hw, relevance=False)
        return dets

    def _pred_entry(self, preds, true_label):
        return {DET_KEY: _det_list(preds), 'top1_name': None, 'top1_prob': 0.0, 'top5': [],
                'top1_correct': None, 'top5_correct': None}

    def _run_method(self, method, img_array, attention_rollout, H, W, true_label, context):
        if isinstance(method, NTSCCMethod):
            attention_rollout = _UNIFORM_196
        return super()._run_method(method, img_array, attention_rollout, H, W, true_label, context)

    def _apply_repair(self, entry, recon, fail_mask, true_label):
        if fail_mask is None:
            return
        entry['n_fail_patches'] = int(np.sum(fail_mask.any(axis=0)))
        entry['n_fail_patches_yc'] = [int(x) for x in fail_mask.sum(axis=1)]
        if self.patch_repair == 'none':
            return
        if entry['n_fail_patches'] == 0:
            alt = entry[DET_KEY]
        else:
            rep = _det_list(self._classify(C.patch_repair(recon, fail_mask, self.repair_unit)))
            if self.patch_repair == 'bilinear':
                alt, entry[DET_KEY] = entry[DET_KEY], rep
            else:
                alt = rep
        entry['repair' if self.patch_repair == 'both' else 'no_repair'] = {DET_KEY: alt}

    @staticmethod
    def _apply_map_fail(entry, true_label):
        entry['ignored_map_failure_dets_n'] = len(entry[DET_KEY])
        entry[DET_KEY] = []
        for k in ('repair', 'no_repair'):
            if k in entry:
                entry[k][DET_KEY] = []
        entry['failure'] = 'qmap_crc_fail'

    def compute_metrics(self, results):
        return {'num_images': len(results)}

    def print_metrics(self, metrics):
        print(f"{metrics['num_images']} images processed (mAP: scripts/coco_map.py)")

    def save_results(self, results, metrics, output_path, args_dict=None):
        names = ['original'] + [m.name for m in self.methods]
        keys = set(self._PER_IMAGE_KEYS) | {'ignored_map_failure_dets_n'}
        per = []
        for res in results:
            rec = {'image': os.path.relpath(res['image_path']), 'image_id': res.get('true_label'),
                   'attention_time_s': res.get('attention_time_s')}
            for n in names:
                e = res.get(n)
                if e is not None:
                    rec[n] = {k: e[k] for k in keys if k in e and k not in ('top1_prob',)}
            per.append(rec)
        conv = lambda o: o.tolist() if isinstance(o, np.ndarray) else (int(o) if isinstance(o, np.integer) else (
            float(o) if isinstance(o, np.floating) else str(o)))
        out = {'experiment_config': {'task': 'coco_detection', 'detector': 'hustvl/yolos-tiny',
                                     'args': args_dict, 'methods': [m.name for m in self.methods]},
               'metrics': metrics, 'per_image': per}
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        tmp = output_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(out, f, default=conv)
        os.replace(tmp, output_path)
        print(f'Results saved to: {output_path}')


def main():
    C.CompressionExperiment = DetectionExperiment
    C.main()


if __name__ == '__main__':
    main()
