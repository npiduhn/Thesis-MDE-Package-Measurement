import pyzed.sl as sl
import cv2 as cv
import numpy as np
import os
import json
from datetime import datetime

from init_parameters import init_params
from zed_calibration import zed_calibrate


# Hilfsfunktion zum Speichern (ausgelagert für Sauberkeit)
def save_zed_data(zed, runtime_params, base_dir, metadata, cam_params, timestamp, mode_label):
    image = sl.Mat()
    depth = sl.Mat()
    pcd = sl.Mat()

    # Wichtig: Ein Grab() vor dem Retrieve, damit der Puffer aktuell ist
    if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
        zed.retrieve_image(image, sl.VIEW.LEFT)
        zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
        zed.retrieve_measure(pcd, sl.MEASURE.XYZRGBA)

        depth_np = depth.get_data()

        # Ordnerstruktur: base_dir / MODE / TIMESTAMP
        save_path = os.path.join(base_dir, mode_label, timestamp)
        os.makedirs(save_path, exist_ok=True)

        # Metadaten kopieren und ergänzen
        current_metadata = metadata.copy()
        current_metadata["timestamp"] = timestamp
        current_metadata["depth_mode"] = mode_label

        combined = {
            "metadata": current_metadata,
            "cam_params": cam_params
        }

        # Speichern der Dateien
        image.write(f"{save_path}/{timestamp}.png")
        np.save(f"{save_path}/{timestamp}.npy", depth_np)
        pcd.write(f"{save_path}/{timestamp}.ply")

        with open(f"{save_path}/{timestamp}.json", "w") as f:
            json.dump(combined, f, indent=4)

        print(f"Erfolgreich gespeichert unter: {save_path}")
    else:
        print(f"Fehler: Grab() im Modus {mode_label} fehlgeschlagen.")


def zed_recording(init_params, save_dir: str, metadata: dict):
    # Kalibrierung (Dummy oder Aufruf)
    cam_params = zed_calibrate(init_params=init_params, save_path=save_dir, save=False)

    zed = sl.Camera()
    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Kamera Fehler: {status}")
        return

    runtime_params = sl.RuntimeParameters()
    live_img = sl.Mat()

    print("Bereit. 's' für Dual-Capture, 'q' zum Beenden.")

    while True:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(live_img, sl.VIEW.LEFT)
            cv.namedWindow("Livebild", cv.WINDOW_NORMAL)
            cv.resizeWindow("Livebild", 1280, 720)
            cv.imshow("Livebild", live_img.get_data())

            key = cv.waitKey(10)
            if key == ord('s'):
                # 1. Gemeinsamen Timestamp festlegen
                shared_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                # Merken des ursprünglichen Modus
                orig_mode_enum = init_params.depth_mode
                orig_mode_str = str(orig_mode_enum).split('.')[-1]

                # --- CAPTURE 1 (Original Modus) ---
                save_zed_data(zed, runtime_params, save_dir, metadata, cam_params, shared_timestamp, orig_mode_str)

                # --- WECHSEL ---
                zed.close()
                # Logik für den zweiten Modus (hier: Ultra als Fallback)
                second_mode_enum = sl.DEPTH_MODE.ULTRA if orig_mode_enum != sl.DEPTH_MODE.ULTRA else sl.DEPTH_MODE.NEURAL_PLUS
                second_mode_str = str(second_mode_enum).split('.')[-1]

                init_params.depth_mode = second_mode_enum

                print(f"Wechsle zu {second_mode_str}...")
                if zed.open(init_params) == sl.ERROR_CODE.SUCCESS:
                    # --- CAPTURE 2 (Zweiter Modus) ---
                    save_zed_data(zed, runtime_params, save_dir, metadata, cam_params, shared_timestamp,
                                  second_mode_str)
                    zed.close()
                else:
                    print("Zweiter Modus konnte nicht gestartet werden.")

                # Zurück zum Live-Modus
                init_params.depth_mode = orig_mode_enum
                zed.open(init_params)
                print("Zurück im Live-Modus.")

            elif key == ord('q'):
                break

    zed.close()
    cv.destroyAllWindows()

# Funktionsaufruf
if __name__ == "__main__":
    save_dir = "../data/dataset"
    length = 28.720  # in cm
    width = 20.675  # in cm
    height = 21.375  # in cm
    package_id = 22

    metadata = {
        "p_id": int(package_id),  # Package ID zur eindeutigen Zuordnung für die BA
        "p_length": float(length / 100),  # in m
        "p_width": float(width / 100),  # in m
        "p_height": float(height / 100),  # in m
        "max_depth": float(1.5),  # in m
        "depth_mode": "Ultra",  # use "Ultra" or "Neural_Plus"
    }

    # Setze init params
    if metadata["max_depth"] is not None:
        init_params.depth_maximum_distance = metadata["max_depth"]

    if metadata["depth_mode"] == "Ultra":
        init_params.depth_mode = sl.DEPTH_MODE.ULTRA
    elif metadata["depth_mode"] == "Neural_Plus":
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS

    zed_recording(init_params, save_dir, metadata)