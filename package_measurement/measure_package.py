import open3d as o3d
import os
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt


# Visualisiere Messung in 3D (bounding box)
def visualize_measurement_3d(pcl: o3d.geometry.PointCloud, box_2d: np.ndarray, z_min: float, z_max: float):
    # 3D-Ecken der Bounding Box erzeugen
    box_bottom = np.c_[box_2d, np.full(4, z_min)]
    box_top = np.c_[box_2d, np.full(4, z_max)]
    # 3D-Linien zwischen den Ecken
    lines = [
        [0,1],[1,2],[2,3],[3,0],  # Boden
        [4,5],[5,6],[6,7],[7,4],  # Deckel
        [0,4],[1,5],[2,6],[3,7]   # Säulen
    ]
    points = np.vstack([box_bottom, box_top])
    colors = [[1,0,0] for _ in range(len(lines))]  # rot

    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines),
    )
    line_set.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcl, line_set], window_name="3D-Messung")


# Visualisiere Messung in 2D
def visualize_measurement_2d(points_2d: np.ndarray, box_2d: np.ndarray, cx: float, cy: float):
    plt.figure(figsize=(6, 6))
    plt.scatter(points_2d[:, 0], points_2d[:, 1], s=1, c='gray', label='Punkte')
    box_closed = np.vstack([box_2d, box_2d[0]])  # letzte Ecke = erste Ecke (geschlossenes Polygon)
    plt.plot(box_closed[:, 0], box_closed[:, 1], 'r-', linewidth=2, label='minAreaRect')
    plt.scatter(cx, cy, c='blue', marker='x', label='Center')
    plt.axis('equal')
    plt.title("Draufsicht (XY) mit minAreaRect")
    plt.legend()
    plt.show()


# Vermessung des Packstückes
def measure_pcl(pcl: o3d.geometry.PointCloud, debug: bool = False) -> dict[str, float]:
    # --- 1. Länge & Breite ermitteln ---
    # Von 3D auf 2D reduzieren
    points_3d =  np.asarray(pcl.points)
    points_2d = points_3d[:, :2].astype(np.float32)    # Nur x und y behalten [class 'numpy.ndarray']

    if len(points_3d) == 0:     # z.B. wenn kein cluster gefunden
        print("\033[91mPCL konnte nicht vermessen werden - Setze dims = None\033[0m")
        dims = {
            "length_m": None,
            "width_m": None,
            "height_m": None
        }
        return dims

    rect = cv.minAreaRect(points_2d)        # Kleinstes Rechteck um 2D-Punkte bilden (alle Punkte enthalten)

    # Länge und Breite bestimmen
    (cx, cy), (length, width), angle = rect     # liefert size = (x, y)
    # Sicherstellen, dass length > width
    length, width = max(length, width), min(length, width)

    # --- 2. Höhe ermitteln ---
    z_min = points_3d[:, 2].min()   # Oberseite Packstück
    z_max = points_3d[:, 2].max()   # Unterseite Packstück
    height = z_max - z_min

    # --- 3. Ergebnisse in dictionary speichern ---
    dims = {
        "length_m": float(length),
        "width_m": float(width),
        "height_m": float(height)
    }

    # --- 4. Visualisierung ---
    if debug:
        box = cv.boxPoints(rect)            # Gibt die vier Eckpunkte des Rechtecks zurück
        box = np.round(box, 4)      # Rundet Eckpunkte auf 4 Nachkommastellen
        visualize_measurement_3d(pcl, box, z_min, z_max)
        visualize_measurement_2d(points_2d, box, cx, cy)

    return dims


# Funktionsaufruf
if __name__ == "__main__":
    from utils.visualization import visualize_pcl
    from utils.moge_depth_estimation import moge_infer, moge_load_model
    from rescale_depth_map import rescale_dmap
    from depth_map_to_point_cloud import dmap_to_pcl, get_camera_params
    from filter_point_cloud import filter_pcl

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
        rescaled_depth = rescale_dmap(dmap_est=depth, depth_pt1=depth_pt1, depth_pt2=depth_pt2, pt1=pt1, pt2=pt2, debug=False)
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

    # --- Point Cloud filtern ---
    pcl_filtered = filter_pcl(pcl=pcl, debug=False)

    # Packstück vermessen
    dims = measure_pcl(pcl=pcl_filtered, debug=debug)
    dims_rounded = {k: round(v, 4) for k, v in dims.items()}
    print("dims est: ", dims_rounded)


    # Echte Maße
    import json
    with open(json_path, 'r') as f:
        data = json.load(f)
    # Zugriff auf die Werte in "metadata"
    p_length = data['metadata']['p_length']
    p_width = data['metadata']['p_width']
    p_height = data['metadata']['p_height']
    dims_real = {
        'length_m': round(p_length, 4),
        'width_m': round(p_width, 4),
        'height_m': round(p_height, 4)
    }
    print("dims real: ", dims_real)