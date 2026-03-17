import os
import cv2 as cv
import torch
import numpy as np
import moge
from moge.model.v2 import MoGeModel
from utils.download_model import check_for_weights


# loads model
def moge_load_model(path_to_model: str = "weights/moge-2-vit-l.pt", device: str = "cuda" if torch.cuda.is_available() else "cpu") -> moge.model.v2.MoGeModel:
    # Download model weights if not available
    check_for_weights(path_to_model)

    # Device festlegen
    device_moge = torch.device(device)

    # Model laden
    model = MoGeModel.from_pretrained(path_to_model).to(device_moge)

    return model


# Runs inference for a single image
def moge_infer(model: moge.model.v2.MoGeModel, img: np.ndarray) -> np.ndarray:
    # convert to tensor (3, H, W) with RGB values normalized to [0, 1] and move to device
    device = model.device
    input_image = torch.tensor(img / 255, dtype=torch.float32, device=device).permute(2, 0, 1)

    # Inferenz
    output = model.infer(input_image)

    """
    `output` has keys "points", "depth", "mask", "normal" (optional) and "intrinsics",
    The maps are in the same size as the input image. 
    {
        "points": (H, W, 3),    # point map in OpenCV camera coordinate system (x right, y down, z forward). For MoGe-2, the point map is in metric scale.
        "depth": (H, W),        # depth map
        "normal": (H, W, 3)     # normal map in OpenCV camera coordinate system. (available for MoGe-2-normal)
        "mask": (H, W),         # a binary mask for valid pixels. 
        "intrinsics": (3, 3),   # normalized camera intrinsics
    }
    """

    # Wichtige Parameter extrahieren
    depth = output["depth"]                         # torch.tensor w/ torch.Size([H, W])
    depth_np = depth.cpu().numpy()                  # np.ndarray w/ Shape: [H, W]
    intrinsics = output["intrinsics"]               # torch.tensor w/ torch.Size([3, 3]
    intrinsics_np = intrinsics.cpu().tolist()       # list

    return depth_np


# Funktionsaufruf
if __name__ == "__main__":
    img_path = "data/zed-recordings-20251022-filtered-MoGe2/neural_plus/package_1/20251022_120110/20251022_120110.png"
    weights_path = "../weights/moge-2-vit-l.pt"

    import time
    start_time = time.time()
    model = moge_load_model()
    model_time = time.time()

    img = cv.imread(img_path, cv.IMREAD_COLOR_RGB)
    depth = moge_infer(model, img)
    end_time = time.time()

    print("Model Load time: ", model_time - start_time)
    print("Inference time: ", end_time - model_time)
