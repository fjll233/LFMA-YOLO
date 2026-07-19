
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


# ==================== LFEM Hyperparameters (aligned with train.py) ====================
# L2@Layer2: WeakDynamic
L2_KWARGS = {
    "low_mult_min": 0.85, "low_mult_max": 1.15,
    "mid_mult_min": 0.85, "mid_mult_max": 1.15,
    "high_mult_min": 0.85, "high_mult_max": 1.15,
    "cond_gap_dim": 8, "hidden_dim": 8,
    "beta_init": 0.2, "beta_max": 0.4,
}

L4_KWARGS = {
    "low_mult_min": 0.90, "low_mult_max": 1.10,
    "mid_mult_min": 0.90, "mid_mult_max": 1.10,
    "high_mult_min": 0.90, "high_mult_max": 1.10,
    "cond_gap_dim": 8, "hidden_dim": 8,
    "beta_init": 0.2, "beta_max": 0.4,
    "use_ghost_conv": True,
}


# ==================== Distillation Config ====================
DISTILL_MODE = "l9"  # fallback when no CLI arg

LAMBDA_L2 = 0.25
LAMBDA_L9 = 1
LAMBDA_KD = 0.5
KD_TEMPERATURE = 4.0


CLASS_KD_WEIGHTS = (1.0, 1.0)

TEACHER_WEIGHTS = str(ROOT / "models" / "teacher.pt")

EXP_NAMES = {
    "l9": "exp_l9",
    "l2_l9": "exp_l2_l9_3",
    "l2_l9_logit": "exp_l2_l9_logit2",
}

PRETRAINED_WEIGHTS = str(ROOT / "yolov8n-seg.pt")
DATA_CONFIG = str(ROOT / "data" / "dataset" / "dataset.yaml")
PROJECT = str(ROOT / "runs")
EPOCHS = 300
BATCH = 8
IMGSZ = 640
DEVICE = 0
WORKERS = 0
SEED = 42
PATIENCE = 100


# ==================== Student Model Base ====================
class L2L4NeckSegModel(SegmentationModel):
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


class _FeatureStorage:
    __slots__ = ("storage", "key")

    def __init__(self, storage, key):
        self.storage = storage
        self.key = key

    def __call__(self, module, input, output):
        self.storage[self.key] = output


# ==================== Distillation Model ====================
def _extract_first_3d_tensor(output):
    if isinstance(output, torch.Tensor) and output.dim() == 3:
        return output
    if isinstance(output, (tuple, list)):
        for elem in output:
            result = _extract_first_3d_tensor(elem)
            if result is not None:
                return result
    return None


class DistillationSegModel(L2L4NeckSegModel):
    def __init__(
        self,
        cfg="yolov8n-seg.yaml",
        ch=3,
        nc=None,
        verbose=True,
        teacher_weights=None,
        distill_mode="l9",
        lambda_l2=0.5,
        lambda_l9=1.0,
        lambda_kd=0.5,
        kd_temperature=4.0,
        class_kd_weights=None,
    ):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

        self.distill_mode = distill_mode
        self.lambda_l2 = lambda_l2
        self.lambda_l9 = lambda_l9
        self.lambda_kd = lambda_kd
        self.kd_temperature = kd_temperature
        self.class_kd_weights = class_kd_weights

        self.teacher = self._load_teacher(teacher_weights, nc, ch)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        self._teacher_feats = {}
        self._student_feats = {}
        self._teacher_hooks = []
        self._student_hooks = []

        self.proj_l2 = None
        self.proj_l9 = None
        self._setup_projections()

        self._register_hooks()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["teacher"] = None
        state["_teacher_feats"] = {}
        state["_student_feats"] = {}
        state["_teacher_hooks"] = []
        state["_student_hooks"] = []
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._teacher_feats = {}
        self._student_feats = {}
        self._teacher_hooks = []
        self._student_hooks = []

    def _load_teacher(self, weights_path, nc, ch):
        teacher = SegmentationModel(cfg="yolov8l-seg.yaml", nc=nc, ch=ch, verbose=False)
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict):
            if "ema" in ckpt and ckpt["ema"] is not None:
                sd = ckpt["ema"]
            elif "model" in ckpt:
                sd = ckpt["model"]
            else:
                sd = ckpt
            if hasattr(sd, "state_dict"):
                sd = sd.state_dict()
            teacher.load_state_dict(sd, strict=False)
        elif hasattr(ckpt, "state_dict"):
            teacher.load_state_dict(ckpt.state_dict(), strict=False)
        else:
            teacher.load(weights_path)
        return teacher

    def _setup_projections(self):
        t_ch_2 = infer_layer_channels(self.teacher.model, 2, 3)
        t_ch_9 = infer_layer_channels(self.teacher.model, 9, 3)
        s_ch_2 = self._lfem_blocks["2"].in_channels
        s_ch_9 = self._lfem_blocks["9"].in_channels

        if t_ch_2 != s_ch_2:
            self.proj_l2 = nn.Conv2d(s_ch_2, t_ch_2, kernel_size=1, bias=False)
        if t_ch_9 != s_ch_9:
            self.proj_l9 = nn.Conv2d(s_ch_9, t_ch_9, kernel_size=1, bias=False)

    def _register_hooks(self):
        self._teacher_hooks = [
            self.teacher.model[2].register_forward_hook(_FeatureStorage(self._teacher_feats, "2")),
            self.teacher.model[9].register_forward_hook(_FeatureStorage(self._teacher_feats, "9")),
        ]
        self._student_hooks = [
            self._lfem_blocks["2"].register_forward_hook(_FeatureStorage(self._student_feats, "2")),
            self._lfem_blocks["9"].register_forward_hook(_FeatureStorage(self._student_feats, "9")),
        ]
        teacher_last = list(self.teacher.model.children())[-1]
        student_last = list(self.model.children())[-1]
        self._teacher_hooks.append(
            teacher_last.register_forward_hook(_FeatureStorage(self._teacher_feats, "last"))
        )
        self._student_hooks.append(
            student_last.register_forward_hook(_FeatureStorage(self._student_feats, "last"))
        )

    def _compute_feature_loss(self, key):
        t_feat = self._teacher_feats.get(key)
        s_feat = self._student_feats.get(key)
        if t_feat is None or s_feat is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        proj = self.proj_l2 if key == "2" else self.proj_l9
        if proj is not None:
            s_feat = proj(s_feat)

        return F.mse_loss(s_feat, t_feat)

    def _compute_logit_kd(self, student_preds, teacher_output):
        student_head_out = self._student_feats.get("last")
        if student_head_out is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        head = self.model[-1]
        nc = head.nc
        if isinstance(student_head_out, dict):
            s_scores = student_head_out.get("scores")
            if s_scores is None:
                return torch.tensor(0.0, device=next(self.parameters()).device)
        else:
            feats = student_head_out if isinstance(student_head_out, (list, tuple)) else [student_head_out]
            no = head.no
            reg_max_channels = head.reg_max * 4
            B = feats[0].shape[0]
            s_outputs = torch.cat([xi.view(B, no, -1) for xi in feats], 2)
            s_scores = s_outputs[:, reg_max_channels:reg_max_channels + nc, :]
        cat_tensor = _extract_first_3d_tensor(teacher_output)
        if cat_tensor is None or not isinstance(cat_tensor, torch.Tensor):
            return torch.tensor(0.0, device=s_scores.device)
        t_scores_sigmoid = cat_tensor[:, 4:4 + nc, :]
        eps = 1e-7
        t_scores_sigmoid = torch.clamp(t_scores_sigmoid, eps, 1 - eps)
        t_logits = torch.log(t_scores_sigmoid / (1 - t_scores_sigmoid))
        T = self.kd_temperature
        s_log_soft = F.log_softmax(s_scores / T, dim=1)
        t_soft = F.softmax(t_logits / T, dim=1)
        if self.class_kd_weights is not None:
            weights = torch.tensor(self.class_kd_weights, device=s_scores.device, dtype=s_scores.dtype)
            kd_per_class = F.kl_div(s_log_soft, t_soft, reduction="none").sum(dim=2)
            kd_loss = (kd_per_class * weights.view(1, -1)).sum() / (weights.sum() * kd_per_class.shape[0])
        else:
            kd_loss = F.kl_div(s_log_soft, t_soft, reduction="batchmean")
        kd_loss = kd_loss * (T * T)
        return kd_loss

    def loss(self, batch, preds=None):
        self._teacher_feats.clear()
        self._student_feats.clear()

        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])

        yolo_loss, yolo_loss_items = self.criterion(preds, batch)
        total_loss = yolo_loss.sum()

        if not self.training:
            extra_count = {"l9": 1, "l2_l9": 2, "l2_l9_logit": 3}.get(self.distill_mode, 0)
            if extra_count > 0:
                pad = torch.zeros(extra_count, device=yolo_loss_items.device)
                yolo_loss_items = torch.cat([yolo_loss_items, pad])
            return total_loss, yolo_loss_items

        with torch.no_grad():
            teacher_output = self.teacher(batch["img"])

        extra_losses = []

        if self.distill_mode in ("l9", "l2_l9", "l2_l9_logit"):
            l9_loss = self._compute_feature_loss("9")
            total_loss = total_loss + self.lambda_l9 * l9_loss
            extra_losses.append(l9_loss.detach())

        if self.distill_mode in ("l2_l9", "l2_l9_logit"):
            l2_loss = self._compute_feature_loss("2")
            total_loss = total_loss + self.lambda_l2 * l2_loss
            extra_losses.append(l2_loss.detach())

        if self.distill_mode == "l2_l9_logit":
            kd_loss = self._compute_logit_kd(preds, teacher_output)
            total_loss = total_loss + self.lambda_kd * kd_loss
            extra_losses.append(kd_loss.detach())

        if extra_losses:
            extra_tensor = torch.stack(extra_losses)
            loss_items = torch.cat([yolo_loss_items, extra_tensor])
        else:
            loss_items = yolo_loss_items

        return total_loss, loss_items


__main__.DistillationSegModel = DistillationSegModel


# ==================== Distillation Trainer ====================
class DistillationTrainer(SegmentationTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DistillationSegModel(
            cfg=cfg or "yolov8n-seg.yaml",
            nc=self.data["nc"],
            ch=self.data["channels"],
            verbose=verbose,
            teacher_weights=TEACHER_WEIGHTS,
            distill_mode=DISTILL_MODE,
            lambda_l2=LAMBDA_L2,
            lambda_l9=LAMBDA_L9,
            lambda_kd=LAMBDA_KD,
            kd_temperature=KD_TEMPERATURE,
            class_kd_weights=CLASS_KD_WEIGHTS,
        )
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        base_names = ["box_loss", "seg_loss", "cls_loss", "dfl_loss", "sem_loss"]
        if DISTILL_MODE == "l9":
            extra_names = ["l9_fd"]
        elif DISTILL_MODE == "l2_l9":
            extra_names = ["l9_fd", "l2_fd"]
        elif DISTILL_MODE == "l2_l9_logit":
            extra_names = ["l9_fd", "l2_fd", "kd_loss"]
        else:
            extra_names = []
        self.loss_names = base_names + extra_names
        return yolo.segment.SegmentationValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )

    def _setup_train(self):
        super()._setup_train()
        self.model.teacher.eval()
        for p in self.model.teacher.parameters():
            p.requires_grad = False

    def _on_fit_epoch_end(self, _=None):
        epoch = self.epoch
        stats = {"epoch": epoch}
        model = self.model
        if hasattr(model, "_lfem_blocks"):
            for name, blk in model._lfem_blocks.items():
                blk_name = "L2" if "2" in name else "L9"
                aux = blk.get_last_aux()
                if aux:
                    for k, v in aux.items():
                        if isinstance(v, torch.Tensor):
                            stats[f"{blk_name}_{k}"] = v.detach().cpu().item()
                        else:
                            stats[f"{blk_name}_{k}"] = v
        try:
            results_path = Path(self.save_dir) / "results.csv"
            if results_path.exists():
                with open(results_path) as f:
                    all_rows = list(csv.DictReader(f))
                if all_rows:
                    cur = all_rows[-1]
                    stats["mAP50-95(B)"] = float(cur["metrics/mAP50-95(B)"])
                    stats["mAP50-95(M)"] = float(cur["metrics/mAP50-95(M)"])
                    stats["mAP50(B)"] = float(cur["metrics/mAP50(B)"])
                    for loss_name in self.loss_names:
                        csv_key = f"val/{loss_name}"
                        if csv_key in cur:
                            stats[f"val_{loss_name}"] = float(cur[csv_key])
                    for loss_name in ["box_loss", "seg_loss", "cls_loss", "dfl_loss"]:
                        csv_key = f"train/{loss_name}"
                        if csv_key in cur:
                            stats[f"train_{loss_name}"] = float(cur[csv_key])
        except Exception:
            pass
        if not hasattr(self, "_gain_history"):
            self._gain_history = []
        self._gain_history.append(stats)
        if epoch % 10 == 0:
            self._save_gain_history()

    def _save_gain_history(self):
        if not self._gain_history:
            return
        gain_csv = Path(self.save_dir) / "gain_history.csv"
        gain_json = Path(self.save_dir) / "gain_history.json"
        with open(gain_json, "w") as f:
            json.dump(self._gain_history, f, indent=2)
        fnames = list(self._gain_history[0].keys())
        with open(gain_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fnames)
            w.writeheader()
            w.writerows(self._gain_history)

    def train(self):
        self._gain_history = []
        self.add_callback("on_fit_epoch_end", self._on_fit_epoch_end)
        super().train()
        self._save_gain_history()


__main__.DistillationTrainer = DistillationTrainer


# ==================== Training Overrides ====================
def build_overrides(exp_name):
    return {
        "model": PRETRAINED_WEIGHTS,
        "data": DATA_CONFIG,
        "epochs": EPOCHS,
        "batch": BATCH,
        "imgsz": IMGSZ,
        "device": DEVICE,
        "workers": WORKERS,
        "patience": PATIENCE,
        "save": True,
        "project": PROJECT,
        "name": exp_name,
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "auto",
        "lr0": 0.0005,
        "lrf": 0.01,
        "weight_decay": 0.001,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.05,
        "hsv_h": 0.02,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.7,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.10,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "bgr": 0.0,
        "cutmix": 0.2,
        "copy_paste": 0.2,
        "close_mosaic": 10,
        "erasing": 0.2,
        "verbose": True,
        "seed": SEED,
        "deterministic": True,
        "amp": True,
        "plots": True,
        "save_period": 50,
        "val": True,
    }


# ==================== Helpers ====================
def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def print_config(mode):
    print("=" * 80)
    print(f"  Knowledge Distillation Training — mode: {mode}")
    print(f"  Teacher: YOLOv8l-seg ({TEACHER_WEIGHTS})")
    print(f"  Student: YOLOv8n-seg + LFEM v6.8 (L2/L9 WeakDynamic)")
    print(f"  Distill Mode: {mode}")
    if mode in ("l2_l9", "l2_l9_logit"):
        print(f"    lambda_L2 = {LAMBDA_L2}")
    if mode in ("l9", "l2_l9", "l2_l9_logit"):
        print(f"    lambda_L9 = {LAMBDA_L9}")
    if mode == "l2_l9_logit":
        print(f"    lambda_KD = {LAMBDA_KD},  T = {KD_TEMPERATURE}")
    print(f"  Epochs: {EPOCHS},  Batch: {BATCH},  ImgSz: {IMGSZ}")
    print(f"  Optimizer: auto,  lr0: 0.0005,  lrf: 0.01")
    print("=" * 80)


def run_experiment(mode):
    global DISTILL_MODE
    DISTILL_MODE = mode
    exp_name = EXP_NAMES[mode]

    print_config(mode)

    if not os.path.exists(DATA_CONFIG):
        raise FileNotFoundError(f"Dataset config not found: {DATA_CONFIG}")
    if not os.path.exists(PRETRAINED_WEIGHTS):
        raise FileNotFoundError(f"Pretrained weights not found: {PRETRAINED_WEIGHTS}")
    if not os.path.exists(TEACHER_WEIGHTS):
        raise FileNotFoundError(f"Teacher weights not found: {TEACHER_WEIGHTS}")

    dummy = DistillationSegModel(
        cfg="yolov8n-seg.yaml",
        nc=2,
        ch=3,
        verbose=False,
        teacher_weights=TEACHER_WEIGHTS,
        distill_mode=mode,
        lambda_l2=LAMBDA_L2,
        lambda_l9=LAMBDA_L9,
        lambda_kd=LAMBDA_KD,
        kd_temperature=KD_TEMPERATURE,
        class_kd_weights=CLASS_KD_WEIGHTS,
    )

    lfem_params = 0
    for blk in dummy._lfem_blocks.values():
        lfem_params += count_parameters(blk)
    proj_params = 0
    if dummy.proj_l2 is not None:
        proj_params += count_parameters(dummy.proj_l2)
    if dummy.proj_l9 is not None:
        proj_params += count_parameters(dummy.proj_l9)

    t_l2_ch = infer_layer_channels(dummy.teacher.model, 2, 3)
    t_l9_ch = infer_layer_channels(dummy.teacher.model, 9, 3)

    print(f"  Teacher L2 channels : {t_l2_ch}")
    print(f"  Teacher L9 channels : {t_l9_ch}")
    print(f"  Student LFEM-L2 (WeakDynamic) in/out: {dummy._lfem_blocks['2'].in_channels}")
    print(f"  Student LFEM-L9 (WeakDynamic) in/out: {dummy._lfem_blocks['9'].in_channels}")
    print(f"  LFEM params     : {lfem_params}")
    print(f"  Projection params: {proj_params}")
    print(f"  Teacher params  : {count_parameters(dummy.teacher):,}")
    print("=" * 80)
    del dummy

    trainer = DistillationTrainer(overrides=build_overrides(exp_name))
    trainer.train()

    results_csv = Path(trainer.save_dir) / "results.csv"
    if results_csv.exists():
        with open(results_csv) as f:
            rows = list(csv.DictReader(f))
        if rows:
            best = max(
                rows,
                key=lambda r: float(r.get("metrics/mAP50-95(B)", 0) or 0)
                + float(r.get("metrics/mAP50-95(M)", 0) or 0),
            )
            print(
                f"\n  [{mode}] Best epoch {int(float(best['epoch']))}: "
                f"mAP50-95(B)={float(best['metrics/mAP50-95(B)']):.4f}, "
                f"mAP50-95(M)={float(best['metrics/mAP50-95(M)']):.4f}, "
                f"mAP50(B)={float(best['metrics/mAP50(B)']):.4f}, "
                f"mAP50(M)={float(best['metrics/mAP50(M)']):.4f}"
            )

    return trainer


# ==================== Entry Point ====================
def main():
    mode_arg = sys.argv[1] if len(sys.argv) > 1 else "l9"

    if mode_arg == "all":
        modes = ("l9", "l2_l9", "l2_l9_logit")
    elif mode_arg in ("advanced", "skip_l9"):
        modes = ("l2_l9", "l2_l9_logit")
    elif mode_arg in EXP_NAMES:
        run_experiment(mode_arg)
        return
    else:
        print(f"Unknown mode: {mode_arg}")
        print(f"Available: {list(EXP_NAMES.keys())} or 'all' / 'advanced'")
        return

    for i, mode in enumerate(modes):
        if i > 0:
            torch.cuda.empty_cache()
        print(f"\n{'#' * 80}")
        print(f"#  Experiment {i + 1}/{len(modes)}: {mode}")
        print(f"{'#' * 80}\n")
        run_experiment(mode)


if __name__ == "__main__":
    main()