import os
import open3d as o3d
import numpy as np
import cv2 as cv
import json
import time
import gc
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils.process_input_files import get_files, check_recordings
from utils.moge_depth_estimation import moge_load_model, moge_infer
from package_measurement.rescale_depth_map import rescale_dmap
from package_measurement.depth_map_to_point_cloud import dmap_to_pcl, get_camera_params
from package_measurement.filter_point_cloud import filter_pcl
from package_measurement.measure_package import measure_pcl
from utils.visualization import create_comparison_img_with_dmaps, save_pcl_as_image
from utils.metrics import create_metrics
from utils.evaluate_dmaps import compute_dmap_metrics


# Create Predictions for input rgb-images (monocular depth estimation) and saves them as .npy in recordings_dir
def create_predictions(model, path_rgb_img: str, create_new_dmaps: bool = True):
    # Create save_path
    base, _ = os.path.splitext(path_rgb_img)    # Path without extension (".png")
    save_path_est = base + "_est.npy"      # Depth Estimation


    if create_new_dmaps:
        # Load Image
        img = cv.imread(path_rgb_img, cv.IMREAD_COLOR_RGB)              # Input Image

        # Depth Estimation
        dmap_est = moge_infer(model=model, img=img)     # Output: Depth Map [np.ndarray]

        # Save Depth Estimation
        np.save(save_path_est, dmap_est)


# Gesamte Vermessungspipeline + Speichern der Outputs
def measurement_pipeline(path_rgb_img: str, path_dmap_zed: str, path_dmap_est: str, json_path: str, save_dir: str,
                         x_crop: list, y_crop: list, pt1_rescale: tuple[int, int], pt2_rescale: tuple[int, int], depth_pt1: float, depth_pt2: float):
    # --- Load input img (RGB) ---
    img_rgb = cv.imread(path_rgb_img, cv.IMREAD_COLOR_RGB)

    # --- Crop Images to ROI for Measurement ---
    img_rgb_cropped = img_rgb[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # --- Load camera matrix ---
    camera_matrix = get_camera_params(json_path=json_path)      # Extrahiere Kameramatrix
    # Crop anwenden -> Passe Bildmittelpunkt an
    camera_matrix[0, 2] = camera_matrix[0, 2] - x_crop[0]       # cx - xmin
    camera_matrix[1, 2] = camera_matrix[1, 2] - y_crop[0]       # cy - ymin

    # --- Stereocamera (Ground Truth) ---
    # Load ZED Depth Map
    dmap_zed = np.load(path_dmap_zed)                                                                               # Output: Depth Map [np.ndarray]

    # Crop auf relevanten Bildbereich
    dmap_zed_cropped = dmap_zed[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]                                           # Output: Depth Map [np.ndarray]

    # Transform Depth Map to Point Cloud (can not load pcl directly, as crop happens in dmap_to_pcl)
    pcl_zed = dmap_to_pcl(dmap=dmap_zed_cropped, camera_matrix=camera_matrix, colored=True, img=img_rgb_cropped)    # Output: Point Cloud [.ply]

    # Filter ZED Point Cloud
    filtered_pcl_zed = filter_pcl(pcl=pcl_zed)                                                                      # Output: Point Cloud [.ply]

    # Measure ZED Point Cloud
    dims_zed = measure_pcl(pcl=filtered_pcl_zed)                                                                    # Output: dict[str, float]


    # --- AI Depth Estimation (MDE) ---
    # Load Depth Estimation
    dmap_est = np.load(path_dmap_est)       # Output: Depth Map [np.ndarray]

    # Rescale Depth Estimation with 2 Reference points
    dmap_est = rescale_dmap(dmap_est=dmap_est, depth_pt1=depth_pt1, depth_pt2=depth_pt2, pt1=pt1_rescale, pt2=pt2_rescale)  # Output: Depth Map [np.ndarray]

    # Crop auf relevanten Bildbereich
    dmap_est_cropped = dmap_est[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]                                                   # Output: Depth Map [np.ndarray]

    # Transform Depth Map to Point Cloud
    pcl_est = dmap_to_pcl(dmap=dmap_est_cropped, camera_matrix=camera_matrix, colored=True, img=img_rgb_cropped)            # Output: Point Cloud [.ply]

    # Filter Point Cloud
    filtered_pcl_est = filter_pcl(pcl=pcl_est)                                                                              # Output: Point Cloud [.ply]

    # Measure Point Cloud
    dims_est = measure_pcl(pcl=filtered_pcl_est)                                                                            # Output: dict[str, float]


    # --- Evaluate Quality of Estimated Depth Map ---
    dmap_metrics = compute_dmap_metrics(dmap_gt=dmap_zed_cropped, dmap_est=dmap_est_cropped)


    # --- Visualization and Measurements ---
    # Visualize Image, Depth Ground Truth (dmap_zed), Estimated Depth (dmap_est)
    plt_comparison = create_comparison_img_with_dmaps(img=img_rgb, dmap1=dmap_zed, dmap2=dmap_est, cmap="gray")
    plt_comparison_cropped = create_comparison_img_with_dmaps(img=img_rgb_cropped, dmap1=dmap_zed_cropped, dmap2=dmap_est_cropped, cmap="gray")
    # Add measurements to .json file
    with open(json_path, "r") as f:     # load json
        metadata = json.load(f)
    new_json = {                        # create a new updated .json
        "metadata": metadata["metadata"],
        "measurements": {
            "dims_zed": dims_zed,
            "dims_est": dims_est,
        },
        "dmap_metrics": dmap_metrics,
        "cam_params": metadata["cam_params"],
    }


    # --- Speichern ---
    # Filename & Pfade festlegen
    basename = os.path.basename(path_rgb_img)       # Basisnahmen aus Pfad extrahieren (z.B. "aufnahme_001.png")
    filename = os.path.splitext(basename)[0]        # Endung entfernen (>> z.B. "aufnahme_001")
    save_path = os.path.join(save_dir, filename)    # Setze Output Pfad für alle Dateien der Aufnahme
    os.makedirs(save_path, exist_ok=True)           # Erstelle Output Pfad/Ordner
    # RGB - Image(Input)[.jpg]
    save_path_rgb = os.path.join(save_path, filename + "_rgb_img.png")
    cv.imwrite(save_path_rgb, cv.cvtColor(img_rgb, cv.COLOR_RGB2BGR))   # convert to BGR to save it correctly via cv2
    # Depth Map (ZED)[.npy] (not needed?)
    save_path_dmap_zed = os.path.join(save_path, filename + "_dmap_zed.npy")
    np.save(save_path_dmap_zed, dmap_zed)
    # Depth Map (Estimated)[.npy]
    save_path_dmap_est = os.path.join(save_path, filename + "_dmap_est.npy")
    np.save(save_path_dmap_est, dmap_est)
    # ZED Point Cloud (ZED, Source)
    save_path_pcl_source = os.path.join(save_path, filename + "_pcl_zed.ply")
    o3d.io.write_point_cloud(save_path_pcl_source, pcl_zed, write_ascii=True)
    # Filtered Point Cloud (ZED)[.ply]
    save_path_pcl_filtered_zed = os.path.join(save_path, filename + "_pcl_filtered_zed.ply")
    o3d.io.write_point_cloud(save_path_pcl_filtered_zed, filtered_pcl_zed, write_ascii=True)
    # Save image of the Filtered Point Cloud (ZED) [.jpg]
    save_path_pcl_filtered_zed_img = os.path.join(save_path, filename + "_img_pcl_filtered_zed.png")
    save_pcl_as_image(pcl=filtered_pcl_zed, save_path=save_path_pcl_filtered_zed_img, width=1920, height=1080)
    # MDE Point Cloud (Estimated) [.ply]
    save_path_pcl_est = os.path.join(save_path, filename + "_pcl_est.ply")
    o3d.io.write_point_cloud(save_path_pcl_est, pcl_est, write_ascii=True)
    # Filtered Point Cloud (Estimated)[.ply]
    save_path_pcl_filtered_est = os.path.join(save_path, filename + "_pcl_filtered_est.ply")
    o3d.io.write_point_cloud(save_path_pcl_filtered_est, filtered_pcl_est, write_ascii=True)
    # Save image of the Filtered Point Cloud (Estimated) [.jpg]
    save_path_pcl_filtered_est_img = os.path.join(save_path, filename + "_img_pcl_filtered_est.png")
    save_pcl_as_image(pcl=filtered_pcl_est, save_path=save_path_pcl_filtered_est_img, width=1920, height=1080)
    # Save Plot as .jpg
    save_path_plot = os.path.join(save_path, filename + "_plot_dmaps.jpg")
    plt_comparison.savefig(save_path_plot)
    # Save cropped Plot as .jpg
    save_path_plot_cropped = os.path.join(save_path, filename + "_plot_dmaps_cropped.jpg")
    plt_comparison_cropped.savefig(save_path_plot_cropped)
    # Save updated json with measurements
    save_path_new_json = os.path.join(save_path, filename + ".json")
    with open(save_path_new_json, "w") as f:
        json.dump(new_json, f, indent=4)

    # --- Ressourcen wieder freigeben
    # Plots
    plt.close(plt_comparison)
    plt.close(plt_comparison_cropped)
    plt.close('all')

    # Point Clouds
    del pcl_zed
    del filtered_pcl_zed
    del pcl_est
    del filtered_pcl_est

    # Numpy Arrays
    del dmap_zed
    del dmap_est
    del img_rgb

    # Garbage Collector zwingen, jetzt aufzuräumen
    gc.collect()



# Kombiniert alle Funktionen
def main(recordings_dir: str, output_dir: str, create_new_dmaps: bool, x_crop: list, y_crop: list, pt1_rescale: tuple[int, int], pt2_rescale: tuple[int, int], depth_pt1: float, depth_pt2: float):
    start_time_total = time.time()
    # --- Predictions erstellen ---
    # Erfasse alle Pfade
    recordings = get_files(recordings_dir=recordings_dir)

    # Lade Model, falls create_new_dmaps = True
    if create_new_dmaps:
        model = moge_load_model(path_to_model="weights/moge-2-vit-l.pt")

    # Iteriere über Pfade
    for rec in tqdm(recordings, desc="Run MDE and collect Paths"):
        path_rgb_img = rec[0]

        # Erstelle predictions
        if create_new_dmaps:
            create_predictions(model=model, path_rgb_img=path_rgb_img)

        # Paths for Estimations
        base, _ = os.path.splitext(path_rgb_img)  # Path without extension (".png")
        path_dmap_est = base + "_est.npy"

        # Neuen Pfad an Liste anhängen
        rec.append(path_dmap_est)   # recordings[i] = [RGB, Depth (ZED), JSON, PLY, Depth (Estimated)]


    # --- Filterungen & Berechnungen ausführen (main Routine) ---
    # recordings auf Vollständigkeit prüfen
    time.sleep(1)
    check_recordings(recordings=recordings, num_recordings=4)
    time.sleep(1)

    # Inferenz über alle gesammelten Dateien
    pbar = tqdm(recordings, desc="Measure packages")
    for rec in pbar:
        pbar.set_postfix(file=os.path.dirname(rec[0]))
        path_rgb_img = rec[0]
        path_dmap_zed = rec[1]
        path_json = rec[2]
        path_dmap_est = rec[3]

        # Führe main Funktion aus
        measurement_pipeline(path_rgb_img=path_rgb_img,
                             path_dmap_zed=path_dmap_zed,
                             path_dmap_est=path_dmap_est,
                             json_path=path_json,
                             save_dir=output_dir,
                             x_crop=x_crop,
                             y_crop=y_crop,
                             pt1_rescale=pt1_rescale,
                             pt2_rescale=pt2_rescale,
                             depth_pt1=depth_pt1,
                             depth_pt2=depth_pt2)


    # --- Gesamtmetriken erstellen (für alle recordings) ---
    print("\ncreate metrics", flush=True)
    create_metrics(output_dir=output_dir)

    # --- Gesamtzeit ausgeben ---
    end_time_total = time.time()
    elapsed_time = end_time_total - start_time_total
    print(f"Total elapsed time: {elapsed_time:.2f} seconds.\n")



# Skriptaufruf
if __name__ == "__main__":
    # --- Pfade setzen ---
    recordings_dir = "data/examples/data_a"
    output_dir = "output/1"
    create_new_dmaps = True

    # Set min and max values for measurement are (crop)
    from config import x_crop, y_crop, pt1, pt2, depth_pt1, depth_pt2

    main(recordings_dir=recordings_dir, output_dir=output_dir, create_new_dmaps=create_new_dmaps, x_crop=x_crop, y_crop=y_crop, pt1_rescale=pt1, pt2_rescale=pt2, depth_pt1=depth_pt1, depth_pt2=depth_pt2)