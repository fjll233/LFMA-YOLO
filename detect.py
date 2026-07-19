"""LFMA-YOLO inference script. Usage: python detect.py <image_path>"""
import sys
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Register custom classes needed for model pickle loading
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

MODEL_PATH = ROOT / "models" / "LFMA-YOLO(distil).pt"
CONF = 0.25
IOU = 0.7
IMG_SIZE = 640


def main():
    from ultralytics import YOLO

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        return

    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    if image_path is None:
        print("Usage: python detect.py <image_path>")
        return

    print(f"Loading: {MODEL_PATH.name}")
    model = YOLO(str(MODEL_PATH), task="segment")
    print(f"Classes: {model.names}")

    print(f"Inference: {image_path}")
    results = model(image_path, conf=CONF, iou=IOU, imgsz=IMG_SIZE, device=device, verbose=True)

    result = results[0]
    output_path = ROOT / "inference_result.jpg"
    cv2.imwrite(str(output_path), result.plot())
    print(f"Saved: {output_path}")

    # Display result window
    cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
    h, w = result.orig_img.shape[:2]
    scale = min(1280 / w, 1.0)
    cv2.resizeWindow("Result", int(w * scale), int(h * scale))
    cv2.imshow("Result", result.plot())
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
