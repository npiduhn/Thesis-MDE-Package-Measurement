import time
import os
import cv2 as cv
import numpy as np
from package_measurement.rescale_depth_map import rescale_dmap
from package_measurement.depth_map_to_point_cloud import dmap_to_pcl, get_camera_params
from package_measurement.filter_point_cloud import filter_pcl
from package_measurement.measure_package import measure_pcl
from utils.moge_depth_estimation import moge_infer, moge_load_model


def run_measurement(model, path_img: str, path_json: str, x_crop: list, y_crop: list, pt1: tuple[int, int], pt2: tuple[int, int]) -> tuple[dict[str, float], float]:
    # Load img
    img = cv.imread(path_img, cv.IMREAD_COLOR_RGB)

    # Crop Image to ROI for Measurement
    img_cropped = img[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # --- Load camera matrix ---
    camera_matrix = get_camera_params(json_path=path_json)      # Extrahiere Kameramatrix
    camera_matrix[0, 2] = camera_matrix[0, 2] - x_crop[0]       # cx - xmin
    camera_matrix[1, 2] = camera_matrix[1, 2] - y_crop[0]       # cy - ymin

    # From img -> dmap (inference)
    start_time_inf = time.time()
    dmap = moge_infer(model=model, img=img)
    end_time_inf = time.time()
    time_inf = end_time_inf - start_time_inf

    # rescale dmap
    dmap_rescaled = rescale_dmap(dmap_est=dmap, depth_pt1=depth_pt1, depth_pt2=depth_pt2, pt1=pt1, pt2=pt2)

    # Crop auf relevanten Bildbereich
    dmap_cropped = dmap_rescaled[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # dmap 2 pcl
    pcl = dmap_to_pcl(dmap=dmap_cropped, camera_matrix=camera_matrix, colored=True, img=img_cropped)

    # filter pcl
    pcl_filtered = filter_pcl(pcl=pcl, debug=False)

    # measure package
    dims = measure_pcl(pcl=pcl_filtered, debug=False)

    return dims, time_inf


# Ausführen
if __name__ == "__main__":
    # Paths
    dir = "../data/examples/data_a/20260302_130539"
    timestamp = os.path.basename(dir)
    img_path = f"{dir}/{timestamp}.png"
    json_path = f"{dir}/{timestamp}.json"

    # Set inference device
    device = "cuda"

    # Set min and max values for measurement & reference points for rescaling depth map
    from config import x_crop, y_crop, pt1, pt2, depth_pt1, depth_pt2

    model = moge_load_model(path_to_model="weights/moge-2-vit-l.pt", device=device)
    print("loaded model")

    start_time = time.time()
    dims, time_inf = run_measurement(model=model, path_img=img_path, path_json=json_path, x_crop=x_crop, y_crop=y_crop, pt1=pt1, pt2=pt2)
    end_time = time.time()

    print(f"Inference Time MDE: {time_inf}")
    print(f"\nTotal time elapsed: {end_time - start_time}")
    print(dims)