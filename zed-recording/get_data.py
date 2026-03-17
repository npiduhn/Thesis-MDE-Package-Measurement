import pyzed.sl as sl
import cv2 as cv
import numpy as np
import os
import json
from datetime import datetime

from init_parameters import init_params
from zed_calibration import zed_calibrate

# Speichert Source Dateien zur Vermessung (RGB-Bild, Tiefenkarte, Punktwolke)
def zed_recording(init_params, save_dir: str, metadata: dict):
    # --- Kalibriere Kamera ---
    cam_params = zed_calibrate(init_params=init_params, save_path=save_dir, save=False)

    # --- Camera Settings ---
    # Create a Camera object
    zed = sl.Camera()

    # Open the camera
    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:  # Ensure the camera has opened succesfully
        print("Camera Open : " + repr(status) + ". Exit program.")
        exit()

    # Create RuntimeParams
    runtime_params = sl.RuntimeParameters()
    runtime_params.enable_fill_mode = False     # Enabling overrides values for confidence_threshold & texture_confidence_threshold (Default: False)

    # Erstelle Image Objekt
    live_img = sl.Mat()
    image = sl.Mat()
    depth = sl.Mat()
    pcd = sl.Mat()

    # --- Datenerfassung ---
    while True:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(live_img, sl.VIEW.LEFT)
            live_img_np = live_img.get_data()
            cv.namedWindow("Livebild", cv.WINDOW_NORMAL)
            cv.resizeWindow("Livebild", 1280, 720)
            cv.imshow("Livebild", live_img_np)

            key = cv.waitKey(10)
            if key == ord('s'):
                # --- Retrieve data ---
                # Retrieve left image
                zed.retrieve_image(image, sl.VIEW.LEFT)
                # Retrieve depth map. Depth is aligned on the left image
                zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
                depth_np = depth.get_data()
                # Retrieve colored point cloud. Point cloud is aligned on the left image.
                zed.retrieve_measure(pcd, sl.MEASURE.XYZRGBA)

                # Vllt. ungültige Werte (inf/-inf, NaN) vor dem Speichern behandeln (depthmap, pcd)

                # --- Speichern ---
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(save_dir, timestamp)
                os.makedirs(save_path, exist_ok=True)

                # Metadata um timestamp ergänzen
                metadata["timestamp"] = timestamp
                # Kameraparameter an metadata anhängen
                combined = {
                    "metadata": metadata,
                    "cam_params": cam_params
                }

                # RGB-Bild
                image.write(f"{save_path}/{timestamp}.png")
                # Tiefendaten
                np.save(f"{save_path}/{timestamp}.npy", depth_np)
                # Punktwolke
                pcd.write(f"{save_path}/{timestamp}.ply")
                # Metadata
                with open(f"{save_path}/{timestamp}.json", "w") as f:
                    json.dump(combined, f, indent=4)

            elif key == ord('q'):
                break

    zed.close()
    cv.destroyAllWindows()


# Funktionsaufruf
if __name__ == "__main__":
    save_dir = "../data/zed_recordings"
    length = 10.20       # in cm
    width = 6.30         # in cm
    height = 4.80        # in cm

    metadata = {
        "p_id": None,                   # Package ID zur eindeutigen Zuordnung für die BA
        "p_length": float(length/100),  # in m
        "p_width": float(width/100),    # in m
        "p_height": float(height/100),  # in m
        "max_depth": None,              # in m
        "depth_mode": "Ultra",          # use "Ultra", "Neural" or "Neural_Plus"
    }

    # Setze init params
    if metadata["max_depth"] is not None:
        init_params.depth_maximum_distance = metadata["max_depth"]

    if metadata["depth_mode"] == "Ultra":
        init_params.depth_mode = sl.DEPTH_MODE.ULTRA
    elif metadata["depth_mode"] == "Neural":
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    elif metadata["depth_mode"] == "Neural_Plus":
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS

    zed_recording(init_params, save_dir, metadata)
