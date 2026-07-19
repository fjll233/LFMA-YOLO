"""
LFEM v6.8 — L2@Layer2 + L4@Layer9 (before Neck) — Coal/Gangue Segmentation
"""
import sys, csv, json, os
from pathlib import Path
from copy import copy

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import __main__
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.models.yolo.segment.train import SegmentationTrainer
from ultralytics.models import yolo
from lfem_plugin.lfem_v6_8 import LFEM_v6_8_WeakDynamic
from lfem_plugin.yolo_injector import infer_layer_channels

__main__.LFEM_v6_8_WeakDynamic = LFEM_v6_8_WeakDynamic

# ==================== Hyperparameters ====================
# L2: WeakDynamic at layer 2 (C2f P3/8)
L2_KWARGS = {
    "low_mult_min": 0.85, "low_mult_max": 1.15,
    "mid_mult_min": 0.85, "mid_mult_max": 1.15,
    "high_mult_min": 0.85, "high_mult_max": 1.15,
    "cond_gap_dim": 8, "hidden_dim": 8,
    "beta_init": 0.2, "beta_max": 0.4,
}
# L4: WeakDynamic at layer 9 (SPPF, before neck) with GhostConv
L4_KWARGS = {
    "low_mult_min": 0.90, "low_mult_max": 1.10,
    "mid_mult_min": 0.90, "mid_mult_max": 1.10,
    "high_mult_min": 0.90, "high_mult_max": 1.10,
    "cond_gap_dim": 8, "hidden_dim": 8,
    "beta_init": 0.2, "beta_max": 0.4,
    "use_ghost_conv": True,
}

EXPERIMENT_NAME = "lfem_v6_8_l2_l4neck_3"
PRETRAINED_WEIGHTS = str(ROOT / "yolov8n-seg.pt")
DATA_CONFIG = str(ROOT / "data" / "dataset" / "dataset.yaml")
PROJECT_NAME = str(ROOT / "runs_yolo_dataset")
EPOCHS = 300; BATCH = 16; IMGSZ = 640; DEVICE = 0
WORKERS = 0; SEED = 42; PATIENCE = 0


# ==================== Model: L2@Layer2, L4@Layer9 ====================
class L2L4NeckSegModel(SegmentationModel):
    """YOLOv8n-seg with LFEM injected after layers 2 and 9."""
    INSERT_AFTER = (2, 9)

    def __init__(self, cfg="yolov8n-seg.yaml", ch=3, nc=None, verbose=True):
        object.__setattr__(self, "_lfem_blocks", None)
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self._lfem_blocks = nn.ModuleDict()
        for idx in self.INSERT_AFTER:
            out_c = infer_layer_channels(self.model, idx, ch)
            kw = L2_KWARGS if idx == 2 else L4_KWARGS
            self._lfem_blocks[str(idx)] = LFEM_v6_8_WeakDynamic(in_channels=out_c, **kw)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        y, dt, embeddings = [], [], []
        embed_set = frozenset(embed) if embed is not None else {-1}
        max_idx = max(embed_set) if embed_set else -1
        for module in self.model:
            if module.f != -1:
                x = y[module.f] if isinstance(module.f, int) else [x if j == -1 else y[j] for j in module.f]
            if profile:
                self._profile_one_layer(module, x, dt)
            x = module(x)
            if isinstance(x, torch.Tensor) and self._lfem_blocks is not None and module.i in self.INSERT_AFTER:
                x = self._lfem_blocks[str(module.i)](x)
            y.append(x if module.i in self.save else None)
            if visualize:
                from ultralytics.utils.plotting import feature_visualization
                feature_visualization(x, module.type, module.i, save_dir=visualize)
            if module.i in embed_set:
                pooled = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
                embeddings.append(pooled)
                if module.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

__main__.L2L4NeckSegModel = L2L4NeckSegModel


# ==================== Trainer ====================
class L2L4NeckTrainer(SegmentationTrainer):
    """Custom trainer with per-epoch LFEM gain history logging."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = L2L4NeckSegModel(cfg=cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = ("box_loss", "seg_loss", "cls_loss", "dfl_loss", "sem_loss")
        return yolo.segment.SegmentationValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )

    def _save_gain_history(self):
        """Save LFEM gain stats to JSON and CSV."""
        if not self._gain_history:
            return
        save_dir = Path(self.save_dir)
        (save_dir / "gain_history.json").write_text(json.dumps(self._gain_history, indent=2))
        fnames = list(self._gain_history[0].keys())
        with open(save_dir / "gain_history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fnames)
            w.writeheader()
            w.writerows(self._gain_history)

    def _on_fit_epoch_end(self, _=None):
        """Collect LFEM auxiliary stats and mAP from results.csv."""
        stats = {'epoch': self.epoch}
        model = self.model
        if hasattr(model, '_lfem_blocks'):
            for name, blk in model._lfem_blocks.items():
                aux = blk.get_last_aux()
                if aux:
                    for k, v in aux.items():
                        stats[f"L{'2' if '2' in name else '4'}_{k}"] = \
                            v.detach().cpu().item() if isinstance(v, torch.Tensor) else v
        try:
            results_path = Path(self.save_dir) / "results.csv"
            if results_path.exists():
                with open(results_path) as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    cur = rows[-1]
                    for k in ('metrics/mAP50-95(B)', 'metrics/mAP50-95(M)', 'metrics/mAP50(B)'):
                        stats[k.rsplit('/', 1)[-1]] = float(cur[k])
        except Exception:
            pass
        if not hasattr(self, '_gain_history'):
            self._gain_history = []
        self._gain_history.append(stats)
        if self.epoch % 10 == 0:
            self._save_gain_history()

    def train(self):
        self._gain_history = []
        self.add_callback("on_fit_epoch_end", self._on_fit_epoch_end)
        super().train()
        self._save_gain_history()


# ==================== Training config ====================
def build_overrides():
    """Build ultralytics training overrides dict."""
    return {
        "model": PRETRAINED_WEIGHTS, "data": DATA_CONFIG,
        "epochs": EPOCHS, "batch": BATCH, "imgsz": IMGSZ, "device": DEVICE,
        "workers": WORKERS, "patience": PATIENCE,
        "save": True, "project": PROJECT_NAME, "name": EXPERIMENT_NAME,
        "exist_ok": True, "pretrained": True,
        "optimizer": "auto", "lr0": 0.0005, "lrf": 0.01,
        "weight_decay": 0.001, "warmup_epochs": 3.0,
        "warmup_momentum": 0.8, "warmup_bias_lr": 0.05,
        "hsv_h": 0.02, "hsv_s": 0.7, "hsv_v": 0.4,
        "degrees": 10.0, "translate": 0.1, "scale": 0.7,
        "fliplr": 0.5, "mosaic": 1.0, "mixup": 0.10,
        "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "bgr": 0.0,
        "cutmix": 0.2, "copy_paste": 0.2, "close_mosaic": 10,
        "erasing": 0.2, "verbose": True, "seed": SEED,
        "deterministic": True, "amp": True, "plots": True,
        "save_period": 50, "val": True,
    }


# ==================== Entry point ====================
def main():
    if not os.path.exists(DATA_CONFIG):
        raise FileNotFoundError(f"Dataset config not found: {DATA_CONFIG}")
    if not os.path.exists(PRETRAINED_WEIGHTS):
        raise FileNotFoundError(f"Pretrained weights not found: {PRETRAINED_WEIGHTS}")

    # Print model info
    dummy = L2L4NeckSegModel(cfg="yolov8n-seg.yaml", nc=2, ch=3, verbose=False)
    print("=" * 60)
    print("LFEM v6.8 L2@Layer2 + L4@Layer9 (before Neck)")
    print("=" * 60)
    total_params = 0
    for idx in dummy.INSERT_AFTER:
        mod = dummy._lfem_blocks[str(idx)]
        p = sum(p.numel() for p in mod.parameters())
        total_params += p
        print(f"  L{idx} (layer {idx}, in={mod.in_channels}ch): {p} params")
    for k, v in L2_KWARGS.items():
        print(f"    L2_{k}: {v}")
    print(f"  Optimizer: auto (unified LR)")
    print(f"  Total LFEM params: {total_params}")
    print("=" * 60)
    del dummy

    trainer = L2L4NeckTrainer(overrides=build_overrides())
    trainer.train()

    results_csv = Path(trainer.save_dir) / "results.csv"
    if results_csv.exists():
        with open(results_csv) as f:
            rows = list(csv.DictReader(f))
        best = max(rows, key=lambda r: float(r['metrics/mAP50-95(B)']) + float(r['metrics/mAP50-95(M)']))
        print(f"\nBest: ep{int(float(best['epoch']))}, "
              f"mAP50-95(B)={float(best['metrics/mAP50-95(B)']):.4f}")


if __name__ == "__main__":
    main()
