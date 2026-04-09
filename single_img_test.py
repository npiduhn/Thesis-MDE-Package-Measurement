import cv2 as cv
import os
import numpy as np
import json
import time
from package_measurement.rescale_depth_map import rescale_dmap
from package_measurement.depth_map_to_point_cloud import dmap_to_pcl, get_camera_params
from package_measurement.filter_point_cloud import filter_pcl
from package_measurement.measure_package import measure_pcl
from utils.visualization import create_comparison_img_with_dmaps
from utils.moge_depth_estimation import moge_infer, moge_load_model


# Set Directory for inference
dir = "../data/examples/data_a/20260302_130539"  # e.g. "data/BA_data_ultra/20260218_192014"
run_inf = True
visualize = False
# Set min and max values for measurement & reference points for rescaling depth map
from config import x_crop, y_crop, pt1, pt2, depth_pt1, depth_pt2


########################################################################################################################


def measure_single_img(directory: str, visualize: bool, run_inf: bool, x_crop: list, y_crop: list, pt1: tuple[int, int], pt2: tuple[int, int], depth_pt1: float, depth_pt2: float) -> list[dict[str, float]]:
    # Set all paths
    timestamp = os.path.basename(directory)
    img_path = f"{directory}/{timestamp}.png"
    json_path = f"{directory}/{timestamp}.json"
    dmap_path = f"{directory}/{timestamp}.npy"
    pred_path = f"{directory}/{timestamp}_est.npy"

    # RGB Bild laden
    rgb_img = cv.imread(img_path, cv.IMREAD_COLOR_RGB)
    # Crop Image to ROI for Measurement
    rgb_img_cropped = rgb_img[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # --- Load camera matrix ---
    camera_matrix = get_camera_params(json_path=json_path)      # Extrahiere Kameramatrix
    camera_matrix[0, 2] = camera_matrix[0, 2] - x_crop[0]       # cx - xmin
    camera_matrix[1, 2] = camera_matrix[1, 2] - y_crop[0]       # cy - ymin

    # Load Depth Maps
    dmap_zed = np.load(dmap_path)
    if run_inf is False:
        dmap_est = np.load(pred_path)
    else:
        # Predict Depth Map with RGB image
        model = moge_load_model(path_to_model="weights/moge-2-vit-l.pt")
        dmap_est = moge_infer(model=model, img=rgb_img)

    # Rescale predicted Depth Map
    dmap_est = rescale_dmap(dmap_est=dmap_est, depth_pt1=depth_pt1, depth_pt2=depth_pt2, pt1=pt1, pt2=pt2)

    # Vergleichen
    if visualize:
        plt = create_comparison_img_with_dmaps(img=rgb_img, dmap1=dmap_zed, dmap2=dmap_est)
        plt.show()

    # -------------------------------
    # --- Punktwolken verarbeiten ---
    #--------------------------------
    # -- ZED --
    # Crop auf relevanten Bildbereich
    dmap_zed_cropped = dmap_zed[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # Depth Map ZED ind Punktwolke umwandeln
    pcl_zed = dmap_to_pcl(dmap=dmap_zed_cropped, camera_matrix=camera_matrix, colored=True, img=rgb_img_cropped)

    # Punktwolke ZED filtern & vermessen
    filtered_pcl_zed = filter_pcl(pcl=pcl_zed, debug=False)
    dims_zed = measure_pcl(pcl=filtered_pcl_zed, debug=False)
    dims_zed_rounded = {k: round(v, 3) for k, v in dims_zed.items()}


    # -- Prediction --
    # Crop auf relevanten Bildbereich
    dmap_est_cropped = dmap_est[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # Punktwolke Est laden
    pcl_est = dmap_to_pcl(dmap=dmap_est_cropped, camera_matrix=camera_matrix, colored=True, img=rgb_img_cropped)

    # Punktwolke Schätzung filtern & vermessen
    filtered_pcl_est = filter_pcl(pcl=pcl_est, debug=False)
    dims_est = measure_pcl(pcl=filtered_pcl_est, debug=False)
    dims_est_rounded = {k: round(v, 3) for k, v in dims_est.items()}


    # -- Load real package dimensions --
    with open(json_path, 'r') as f:
        data_gt = json.load(f)
    # Zugriff auf die Werte in "metadata"
    p_length = data_gt['metadata']['p_length']
    p_width = data_gt['metadata']['p_width']
    p_height = data_gt['metadata']['p_height']
    dims_real = {
        'length_m': round(p_length, 3),
        'width_m': round(p_width, 3),
        'height_m': round(p_height, 3)
    }

    return [dims_zed_rounded, dims_est_rounded, dims_real]


# Funktionsaufruf
if __name__ == "__main__":
    start_time = time.time()
    dims = measure_single_img(directory=dir, visualize=visualize, run_inf=run_inf, x_crop=x_crop, y_crop=y_crop, pt1=pt1, pt2=pt2, depth_pt1=depth_pt1, depth_pt2=depth_pt2)
    end_time = time.time()
    print("time elapsed: ", end_time - start_time)

    print("dims zed: ", dims[0])
    print("dims est: ", dims[1])
    print("dims real: ", dims[2])