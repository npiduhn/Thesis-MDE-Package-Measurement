import json
import os
import numpy as np
import cv2 as cv
import open3d as o3d

# Get Camera-Matrix
def get_camera_params(json_path: str) -> np.ndarray:
    """
    :param json_path:   path to json file containing camera parameters. Needs the following format: "cam_params": { "camera_matrix": [...], [...], [...] }
    :return:            array of camera matrix ([fx, 0, cx], [0, fy, cy], [0, 0, 1])
    """
    with open(json_path, "r") as f:
        params = json.load(f)

    camera_matrix = np.array(params["cam_params"]["camera_matrix"])

    return camera_matrix


# Convert depth map to point cloud
def dmap_to_pcl(dmap: np.ndarray, camera_matrix, colored: bool = False, img: np.ndarray = None) -> o3d.geometry.PointCloud:
    """
    Converts a 2d depth map to 3d point cloud using the pinhole camera model
    Info: Undistortion can be skipped when using the ZED-2i Camera, as the output image is already undistorted
    :param dmap:                depth map as numpy array
    :param camera_matrix:       camera matrix containing the camera intrinsics
    :param colored:             sets if the returned point cloud should be colored
    :param img:                 matching image (np array) to the dmap, only needed if "colored = True" (should be RGB, not BGR)
    :return:                    3D Point Cloud of the input depth map
    """

    # Extrahiere Kameraparameter
    fx = camera_matrix[0, 0]  # Brennweite x (fx)
    fy = camera_matrix[1, 1]  # Brennweite y (fy)
    cx = camera_matrix[0, 2]  # Optisches Zentrum x (cx)
    cy = camera_matrix[1, 2]  # Optisches Zentrum y (cy)

    # Lade Depth Map als np.array
    height, width = dmap.shape
    # Erzeuge 2D-Arrays mit den Pixelkoordinaten
    i, j = np.indices((height, width))

    # Flatten alle Arrays, um Punktwolke zu erzeugen
    Z = dmap.flatten()                  # Tiefe pro Pixel
    X = (j.flatten() - cx) * Z / fx     # Berechnung der X-Koordinate im 3D-Raum
    Y = (i.flatten() - cy) * Z / fy     # Berechnung der Y-Koordinate im 3D-Raum

    # Staple X, Y, Z zu Nx3 Array
    points_3d = np.vstack((X, Y, Z)).T

    # Ungültige Tiefen (z <= 0, NaN oder Unendlich) entfernen
    valid = np.isfinite(Z) & (Z > 0)
    points_3d = points_3d[valid]

    # Erzeuge Open3D-Punktwolke
    pcl = o3d.geometry.PointCloud()
    # Punkte der Punktwolke zuweisen
    pcl.points = o3d.utility.Vector3dVector(points_3d)

    # Einfärben der Punkte
    if colored:
        if img is not None:
            if img.shape[:2] != (height, width):
                raise ValueError("Bildgröße passt nicht zur Depthmap")
            # Bild normalisieren
            colors = img.reshape(-1, 3) / 255.0     # (N, 3) & Farbwerte von 0-1
            # Ungültige Tiefen entfernen
            colors = colors[valid]                  # gleiche Maske wie für Punkte
            # Farben zuweisen
            pcl.colors = o3d.utility.Vector3dVector(colors)
        else:
            raise ValueError("img_path wurde nicht richtig gesetzt")

    return pcl


# Funktionsaufruf
if __name__ == "__main__":
    from utils.visualization import visualize_pcl
    from utils.moge_depth_estimation import moge_infer, moge_load_model
    from rescale_depth_map import rescale_dmap

    # Paths
    dir = "../data/examples/data_a/20260302_130539"
    timestamp = os.path.basename(dir)
    img_path = f"{dir}/{timestamp}.png"
    json_path = f"{dir}/{timestamp}.json"
    dmap_zed_path = f"{dir}/{timestamp}.npy"

    # Set Parameter
    from config import x_crop, y_crop, pt1, pt2, depth_pt1, depth_pt2
    estimated_depth = True
    debug = False

    # 0. Daten Laden
    img = cv.imread(img_path, cv.IMREAD_COLOR_RGB)
    dmap_zed = np.load(dmap_zed_path)

    # 1. Tiefenkarte erstellen (Prediction)
    if estimated_depth:
        model = moge_load_model(path_to_model="../weights/moge-2-vit-l.pt")
        depth = moge_infer(model=model, img=img)

        # 2. Rescale Depth Map
        rescaled_depth = rescale_dmap(dmap_est=depth, depth_pt1=depth_pt1, depth_pt2=depth_pt2, pt1=pt1, pt2=pt2, debug=debug)
    else:
        depth = dmap_zed
        rescaled_depth = depth

    # 3. Crop Bild & Tiefe auf relevanten Bereich
    depth_cropped = rescaled_depth[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]
    img_cropped = img[y_crop[0]:y_crop[1], x_crop[0]:x_crop[1]]

    # 4. Transform DMap zu PCL
    camera_matrix = get_camera_params(json_path=json_path)      # Extrahiere Kameramatrix
    camera_matrix[0, 2] = camera_matrix[0, 2] - x_crop[0]       # cx - xmin, Crop anwenden -> Passe Bildmittelpunkt an
    camera_matrix[1, 2] = camera_matrix[1, 2] - y_crop[0]       # cy - ymin, Crop anwenden -> Passe Bildmittelpunkt an
    pcl = dmap_to_pcl(dmap=depth_cropped, camera_matrix=camera_matrix, colored=True, img=img_cropped)  # DMap zu PCL umformen

    # Visualisierung
    from utils.visualization import visualize_pcl
    visualize_pcl(pcl)