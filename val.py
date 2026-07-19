"""Evaluate LFMA-YOLO(distil) on Degradation test set (4481 images, 30214 instances)."""
import sys, json, os, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CKPT = ROOT / "models" / "LFMA-YOLO(distil).pt"
DATASET_YAML = ROOT / "data" / "Degradation test set" / "dataset.yaml"
OUTPUT_DIR = ROOT / "runs" / "lfma_yolo_distil_eval"

CONF = 0.6
IOU = 0.7
IMG_SIZE = 640


def compute_f1(p, r):
    return 0.0 if p + r == 0 else round(2 * p * r / (p + r), 4)


def parse_metrics(results):
    """Extract box/mask mAP, P, R, F1 from validation results."""
    metrics = {}
    if hasattr(results, "box") and results.box is not None:
        metrics["box_mAP50"] = round(float(results.box.map50), 4)
        metrics["box_mAP50_95"] = round(float(results.box.map), 4)
        if hasattr(results.box, "p"):
            p_arr = np.atleast_1d(results.box.p)
            r_arr = np.atleast_1d(results.box.r)
            metrics["box_P"] = round(float(p_arr.mean()), 4)
            metrics["box_R"] = round(float(r_arr.mean()), 4)
            metrics["box_F1"] = compute_f1(metrics["box_P"], metrics["box_R"])
    if hasattr(results, "seg") and results.seg is not None:
        metrics["mask_mAP50"] = round(float(results.seg.map50), 4)
        metrics["mask_mAP50_95"] = round(float(results.seg.map), 4)
        if hasattr(results.seg, "p"):
            p_arr = np.atleast_1d(results.seg.p)
            r_arr = np.atleast_1d(results.seg.r)
            metrics["mask_P"] = round(float(p_arr.mean()), 4)
            metrics["mask_R"] = round(float(r_arr.mean()), 4)
            metrics["mask_F1"] = compute_f1(metrics["mask_P"], metrics["mask_R"])
    return metrics


def get_model_info(model):
    """Count params (excluding teacher) and estimate GFLOPs."""
    mm = model.model
    if hasattr(mm, '_lfem_blocks') and hasattr(mm, 'proj_l2'):
        # DistillationSegModel: student backbone + LFEM
        params = sum(p.numel() for p in mm.model.parameters())
        if mm._lfem_blocks is not None:
            params += sum(p.numel() for p in mm._lfem_blocks.parameters())
    elif hasattr(mm, '_attn_blocks'):
        # Attention models (SE/CBAM/ECA/EMA)
        params = sum(p.numel() for p in mm.model.parameters())
        if mm._attn_blocks is not None:
            params += sum(p.numel() for p in mm._attn_blocks.parameters())
    else:
        params = sum(p.numel() for p in mm.parameters())
        if hasattr(mm, 'teacher') and mm.teacher is not None:
            tp = sum(p.numel() for p in mm.teacher.parameters())
            params -= tp
    gflops = 0.0
    try:
        if hasattr(mm, 'info') and callable(mm.info):
            info = mm.info(verbose=False)
            if isinstance(info, dict):
                gflops = info.get('GFLOPs', 0.0)
    except Exception:
        pass
    if gflops == 0.0 and hasattr(mm, 'GFLOPs'):
        gflops = mm.GFLOPs
    return int(params), round(gflops, 1)


def register_all_custom_classes():
    """Register custom LFEM and distillation classes in __main__ for pickle loading."""
    import __main__
    from lfem_plugin.lfem_v6_8 import LFEM_v6_8_WeakDynamic
    from lfem_plugin.attention_modules import SEModule, CBAMModule, ECAModule, EMMAModule
    from lfem_plugin.yolo_injector import infer_layer_channels

    __main__.LFEM_v6_8_WeakDynamic = LFEM_v6_8_WeakDynamic
    __main__.SEModule = SEModule
    __main__.CBAMModule = CBAMModule
    __main__.ECAModule = ECAModule
    __main__.EMMAModule = EMMAModule
    __main__.infer_layer_channels = infer_layer_channels

    # Distillation model dependencies
    from train_kd import DistillationSegModel, _FeatureStorage
    __main__.DistillationSegModel = DistillationSegModel
    __main__._FeatureStorage = _FeatureStorage


def main():
    from multiprocessing import freeze_support
    freeze_support()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- Registering custom model classes ---")
    register_all_custom_classes()
    from ultralytics import YOLO

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Model: {CKPT}")
    print(f"Dataset: {DATASET_YAML}")
    print(f"Conf: {CONF}, IoU: {IOU}, ImgSize: {IMG_SIZE}")

    if not CKPT.exists():
        print(f"[ERROR] Checkpoint not found: {CKPT}")
        return

    print(f"\nLoading model: {CKPT.name} ...")
    t0 = time.time()
    try:
        model = YOLO(str(CKPT), task="segment")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return
    print(f"  Loaded in {time.time() - t0:.1f}s")

    params, gflops = get_model_info(model)
    print(f"  Params: {params / 1e6:.2f}M  GFLOPs: {gflops:.1f}")

    print(f"\nEvaluating on Degradation test set (4481 images, 30214 instances) ...")
    t0 = time.time()
    try:
        results = model.val(
            data=str(DATASET_YAML), imgsz=IMG_SIZE, batch=2, device=device,
            conf=CONF, iou=IOU, verbose=True, plots=False, save_json=False, workers=0,
        )
    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return

    elapsed = time.time() - t0
    metrics = parse_metrics(results)

    # Save results
    result = {
        "model": "LFMA-YOLO (distil)",
        "params": int(params),
        "gflops": gflops,
        "dataset": "Degradation test set",
        "conf": CONF,
        "iou": IOU,
        "imgsz": IMG_SIZE,
        "elapsed_seconds": round(elapsed, 1),
        **metrics,
    }

    out_path = OUTPUT_DIR / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nResults saved to: {out_path}")

    # Print summary
    print(f"\n{'=' * 70}")
    print("LFMA-YOLO (distil) - Degradation Test Set Evaluation")
    print("=" * 70)
    print(f"  Params:        {params / 1e6:.2f}M")
    print(f"  GFLOPs:        {gflops:.1f}")
    print(f"  Elapsed:       {elapsed:.0f}s")
    print("-" * 70)
    print(f"  Box   mAP50:   {metrics.get('box_mAP50', 'N/A')}")
    print(f"  Box   mAP50-95:{metrics.get('box_mAP50_95', 'N/A')}")
    print(f"  Box   P:       {metrics.get('box_P', 'N/A')}")
    print(f"  Box   R:       {metrics.get('box_R', 'N/A')}")
    print(f"  Box   F1:      {metrics.get('box_F1', 'N/A')}")
    print("-" * 70)
    print(f"  Mask  mAP50:   {metrics.get('mask_mAP50', 'N/A')}")
    print(f"  Mask  mAP50-95:{metrics.get('mask_mAP50_95', 'N/A')}")
    print(f"  Mask  P:       {metrics.get('mask_P', 'N/A')}")
    print(f"  Mask  R:       {metrics.get('mask_R', 'N/A')}")
    print(f"  Mask  F1:      {metrics.get('mask_F1', 'N/A')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
