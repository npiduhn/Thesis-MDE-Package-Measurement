import time
import os
import cv2 as cv
import numpy as np
from package_measurement.rescale_depth_map import rescale_dmap
from package_measurement.depth_map_to_point_cloud import dmap_to_pcl, get_camera_params
from package_measurement.filter_point_cloud import filter_pcl
from package_measurement.measure_package import measure_pcl
from utils.moge_depth_estimation import moge_infer, moge_load_model


def measure_inf_time(model, path_img: str, path_json: str, x_crop: list, y_crop: list, pt1: tuple[int, int], pt2: tuple[int, int]) -> tuple[float, float]:
    # Erfassen der Startzeit
    start_time = time.time()

    # Load img
    img = cv.imread(path_img, cv.IMREAD_COLOR_RGB)

    # Crop Image to ROI for Measurement
    img_cropped = img[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # --- Load camera matrix ---
    camera_matrix = get_camera_params(json_path=path_json)  # Extrahiere Kameramatrix
    camera_matrix[0, 2] = camera_matrix[0, 2] - x_crop[0]   # cx - xmin
    camera_matrix[1, 2] = camera_matrix[1, 2] - y_crop[0]   # cy - ymin

    # From img -> dmap (inference)
    start_time_inf = time.time()                # Startzeit Inferenz MDE
    dmap = moge_infer(model=model, img=img)     # Tiefenschätzung
    end_time_inf = time.time()                  # Endzeit Inferenz MDE
    time_inf = end_time_inf - start_time_inf    # Gesamtzeit Inferenz MDE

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

    # Erfassen der Endzeit
    end_time = time.time()
    # Gesamtzeit
    total_time = end_time - start_time

    return total_time, time_inf


# Ausführen
if __name__ == "__main__":
    # Paths
    dir = "data/dataset_20260302/data_a/ULTRA"    # Pfad zu Datensatz A

    # Set inference device
    device = "cuda"     # "cuda" für GPU und "cpu" für CPU

    # Laden der Referenzpunkte und der Bildbereiche für den Crop
    from config import x_crop, y_crop, pt1, pt2, depth_pt1, depth_pt2

    # Model MoGe-2 laden
    model = moge_load_model(path_to_model="weights/moge-2-vit-l.pt", device=device)

    # Sammle Pfade
    img_files = []
    json_files = []
    for dirpath, _, filenames in os.walk(dir):
        for filename in filenames:
            if filename.endswith(".png"):
                img_files.append(os.path.join(dirpath, filename))
            elif filename.endswith(".json"):
                json_files.append(os.path.join(dirpath, filename))

    # Listen zum Sammeln der Zeiten
    total = []  # Gesamt
    inf = []    # MDE

    # Iterieren über alle Pfade
    for file in img_files:
        img_path = file
        base, ext = os.path.splitext(file)
        json_file = base + ".json"

        total_time, time_inf = measure_inf_time(model=model, path_img=img_path, path_json=json_file, x_crop=x_crop, y_crop=y_crop, pt1=pt1, pt2=pt2)

        total.append(total_time)
        inf.append(time_inf)
        print(file, ":")
        print(total_time, time_inf)

    mean_total = np.mean(total)
    mean_inf = np.mean(inf)

    print(mean_total, mean_inf)
