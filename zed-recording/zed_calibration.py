import pyzed.sl as sl
import json

from init_parameters import init_params

# Erstellt die Kameramatrix für die ZED-Kamera
def zed_calibrate(init_params, save_path: str = "", save: bool = True) -> dict:
    # Create a Camera object
    zed = sl.Camera()

    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print("Kamera konnte nicht geöffnet werden:", status)
        exit(1)


    # Lade Calibration Params
    calibration_params = zed.get_camera_information().camera_configuration.calibration_parameters

    # Focal length of the left eye in pixels
    fx_left = calibration_params.left_cam.fx
    fy_left = calibration_params.left_cam.fy
    cx_left = calibration_params.left_cam.cx
    cy_left = calibration_params.left_cam.cy

    # Intrinsische Matrix für linke Kamera
    intrinsic_matrix_left = [
        [fx_left, 0, cx_left],
        [0, fy_left, cy_left],
        [0, 0, 1]
    ]

    # First radial distortion coefficient
    k1 = calibration_params.left_cam.disto[0]
    k2 = calibration_params.left_cam.disto[1]
    k3 = calibration_params.left_cam.disto[2]
    p1 = calibration_params.left_cam.disto[3]
    p2 = calibration_params.left_cam.disto[4]

    dist_coeff = list([k1, k2, k3, p1, p2])
    #
    # # Translation between left and right eye on x-axis
    # tx = calibration_params.stereo_transform.get_translation().get()[0]
    # # Horizontal field of view of the left eye in degrees
    # h_fov = calibration_params.left_cam.h_fov

    zed.close()


    # Speichern der Parameter in json
    params = {
        "camera_matrix": intrinsic_matrix_left,
        "dist_coeff": dist_coeff,
    }

    if save:
        with open(f"{save_path}/zed_camera_params.json", "w") as f:
            json.dump(params, f, indent=4)

        print(f"ZED-Kameraparameter als JSON gespeichert unter: {save_path}/zed_camera_params.json\n")

    return params


# Funktionsaufruf
if __name__ == "__main__":
    save_path = "../data"

    params = zed_calibrate(init_params, save_path, save=True)
    print(params)
