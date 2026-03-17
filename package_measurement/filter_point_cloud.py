import os.path
import cv2 as cv
import open3d as o3d
import numpy as np
from utils.visualization import visualize_pcl, visualize_geoms

"""
0. Rohdaten laden
1. Rohdaten downsizen & Outlier Removal (entfernt Ausreißer auf Rückseite) >> Rauschreduktion
2. Untergrund segmentieren (RANSAC) für anschließende Rotation
3. Packstück an x-y-Ebene ausrichten
4. Normalen bestimmen 
5. Untergrund aus vertikalen normalen bestimmen
6. Alle Punkte weiter entfernt als z_min plan abschneiden
7. Clustering (DBSCAN) zur Packstückextraktion -> Ausreißer entfernen
"""

# ------------------------------------------------------------------
# Hilfsfunktionen
# ------------------------------------------------------------------

# Removes Outliers and samples down the PCL
def outlier_removal(pcl: o3d.geometry.PointCloud,
                    voxel_size: float = 0.004,  # Kantenlänge Voxel
                    nb_neighbors: int = 30,     # Anzahl nächste Nachbarn für mittlere Distanz
                    std_ratio: float = 1.0      # Multiplikator Standardabweichung
                    ) -> o3d.geometry.PointCloud:
    pcl = pcl.voxel_down_sample(voxel_size=voxel_size)                                          # Downsampling
    pcl, ind = pcl.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)   # Outlier Removal

    return pcl


# Returns the biggest cluster in the point cloud
def clustering(pcl: o3d.geometry.PointCloud,
               dbscan_eps: float = 0.0125,
               dbscan_min_points: int = 40      # Weniger Punkte = Kein Cluster
               ) -> o3d.geometry.PointCloud:
    # DBSCAN (mit object_cloud aus 2. RANSAC)
    labels = np.array(pcl.cluster_dbscan(eps=dbscan_eps, min_points=dbscan_min_points))
    # Fehler abfangen
    if labels.size == 0:
        print("\033[91mFehler: DBSCAN hat 0 Punkte erhalten – object_cloud ist leer.\033[0m")
        return pcl
    if labels.max() < 0:
        print("\033[91mWarnung: Kein Cluster erkannt – Rückgabe: None\033[0m")
        return pcl
    # Größtes Cluster filtern
    largest_cluster = np.bincount(labels[labels >= 0]).argmax()
    biggest_structure = pcl.select_by_index(np.where(labels == largest_cluster)[0])    # sollte Packstück sein

    return biggest_structure


# Get dominant Plane through RANSAC
def get_dominant_plane(pcl: o3d.geometry.PointCloud,
                       dist: float = 0.01,
                       ransac_n: int = 3,
                       num_iterations: int = 2000
                       ) -> tuple[np.ndarray, o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    plane_model, inliers = pcl.segment_plane(
        distance_threshold=dist,
        ransac_n=ransac_n,
        num_iterations=num_iterations
    )
    plane = pcl.select_by_index(inliers)
    rest = pcl.select_by_index(inliers, invert=True)

    return plane_model, plane, rest


# Hilfsfunktion: Rotiert die Punktwolke parallel zu XY-Ebene (senkrecht zur z-Achse)
def align_xy(pcl: o3d.geometry.PointCloud, plane_model: np.ndarray) -> o3d.geometry.PointCloud:
    [a, b, c, d] = plane_model
    ground_normal = np.array([a, b, c]) / np.linalg.norm([a, b, c])     # Normierter Vektor Ebene
    target_normal = np.array([0, 0, 1])                                 # Normierter Vektor Ziel

    def rotation_matrix(v1, v2):
        cross = np.cross(v1, v2)            # Kreuzprodukt (v1 x v2)
        cross_len = np.linalg.norm(cross)   # Betrag cross (||cross||)
        s = np.dot(v1, v2)                  # Skalarprodukt (v1 * v2)
        if cross_len == 0:
            return np.eye(3)                # Handelt theta=0 und theta=180 Grad ab, ohne Division durch Null

        # Parameter
        k = cross / cross_len               # Rotationsachse k (normiert)
        sin_theta = cross_len               # v1 x v2 = ||v1|| * ||v2|| * sin(theta) mit ||v1|| & ||v2|| = 1
        cos_theta = s                       # v1 * v2 = ||v1|| * ||v2|| * cos(theta) mit ||v1|| & ||v2|| = 1

        # Rotationsmatrix
        kmat = np.array([[0,    -k[2],  k[1]],
                         [k[2],     0, -k[0]],
                         [-k[1], k[0],  0]])

        return np.eye(3) + sin_theta * kmat + (1 - cos_theta) * (kmat@kmat)

    # Punktwolke rotieren
    R = rotation_matrix(ground_normal, target_normal)
    pcl.rotate(R, center=(0, 0, 0))
    return pcl


# Estimates normals of every point: dot = 1.0 >> Vertikale Normale, dot = 0.0 >> Horizontale Normale, dot = 0.707 >> Schräge Normale (45°)
def estimate_normals(pcl: o3d.geometry.PointCloud, radius: float = 0.02, max_nn: int = 30) -> tuple[np.ndarray, np.ndarray]:
    pcl.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius,
            max_nn=max_nn
        )
    )
    normals = np.asarray(pcl.normals)
    z_axis = np.array([0, 0, 1])
    dot = np.abs(normals @ z_axis)

    return normals, dot


# ------------------------------------------------------------------
# Main Script
# ------------------------------------------------------------------

# Extrahiert das Packstück aus der Punktwolke
def filter_pcl(pcl: o3d.geometry.PointCloud,
               voxel_size: float = 0.0035,          # für downsampling (1.)
               nb_neighbors: int = 50,              # für Outlier removal (1.)
               std_ratio: float = 1.5,              # für Outlier removal (1.)
               distance_threshold: float = 0.005,   # für Untergrund Segmentierung (2.)
               ransac_n: int = 3,                   # für Untergrund Segmentierung (2.)
               num_iterations: int = 5000,          # für Untergrund Segmentierung (2.)
               radius: float = 0.02,                # für Normalen (4.)
               max_nn: int = 30,                    # für Normalen (4.)
               dbscan_eps: float = 0.0125,          # Clustering (7.)
               dbscan_min_points: int = 40,         # Clustering (7.)
               debug: bool = False) -> o3d.geometry.PointCloud:
    """
    Extrahiert automatisch ein quaderförmiges Packstück von einem flachen Untergrund aus einer Punktwolke
    und rekonstruiert die verdeckten Seiten.
    """

    # --- 0. Rohdaten laden & anzeigen ---
    # Visualisierung
    if debug:
        visualize_pcl(pcl=pcl, title="0. Rohdaten")


    # --- 1. Rohdaten downsamplen & Outlier Removal ---
    pcl = outlier_removal(pcl=pcl, voxel_size=voxel_size, nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    # Visualisierung
    if debug:
        visualize_pcl(pcl=pcl, title="1. Rohdaten gefiltert (Downsampling & Outlier Removal)")


    # --- 2. Untergrund segmentieren (RANSAC) -> für anschließende Rotation ---
    # RANSAC
    plane_model, dominant_plane, rest = get_dominant_plane(pcl=pcl, dist=0.02, ransac_n=ransac_n, num_iterations=num_iterations)
    # Visualisierung
    if debug:
        visualize_geoms([dominant_plane, rest], [(1, 0.7, 0.2), (0.6, 0.6, 0.6)], title="2. RANSAC (Boden (orange) & Rest (grau))")


    # --- 3. Packstück an x-y-Ebene ausrichten (Punktwolke rotieren) ---
    # Rotation anwenden
    pcl_rotated = align_xy(pcl=pcl, plane_model=plane_model)                     # Rotierte Punktwolke (gesamt)
    # Visualisierung
    if debug:
        visualize_pcl(pcl_rotated, title="3. Rotierte Punktwolke")


    # --- 4. Normalen bestimmen ---
    normals, dot = estimate_normals(pcl=pcl_rotated, radius=radius, max_nn=max_nn)
    vert_idx = np.where(dot > 0.85)[0]
    hori_idx = np.where(dot < 0.5)[0]
    vert_cloud = pcl_rotated.select_by_index(vert_idx)
    side_cloud = pcl_rotated.select_by_index(hori_idx)

    # Visualisierung
    if debug:
        visualize_geoms([vert_cloud, side_cloud], [(1, 0.7, 0.2), (0.6, 0.6, 0.6)], title="4. Vertikale (orange) vs Horizontale Normalen (gray)")


    # --- 5. Untergrund aus vertikaler Ebene segmentieren (RANSAC) ---
    # RANSAC
    _, plane, rest = get_dominant_plane(pcl=vert_cloud, dist=0.01, ransac_n=ransac_n, num_iterations=num_iterations)
    if debug:
        visualize_geoms([rest, plane], [(1, 0.7, 0.2), (0.6, 0.6, 0.6)], title="5. Packstück (orange) und Ebene (grau) trennen")


    # --- 6. Alle Punkte weiter entfernt als z_min plan abschneiden---
    # z-Wert der Untergrundebene bestimmen
    plane_points = np.asarray(plane.points)
    z_plane_min = np.min(plane_points[:, 2])
    z_plane_median = np.median(plane_points[:, 2])

    # Punkte laden
    vert_points = np.asarray(vert_cloud.points)
    vert_colors = np.asarray(vert_cloud.colors)
    side_points = np.asarray(side_cloud.points)
    side_colors = np.asarray(side_cloud.colors)

    # Nur Punkte behalten, die oberhalb der Tischhöhe liegen
    mask_vert = vert_points[:, 2] < (z_plane_min - 0.003)  # min - toleranz von 3mm, damit Ebene vollständig entfernt
    mask_side = side_points[:, 2] < z_plane_median

    vert_cut_points = vert_points[mask_vert]
    vert_cut_colors = vert_colors[mask_vert]
    side_cut_points = side_points[mask_side]
    side_cut_colors = side_colors[mask_side]

    # Punkte kombinieren
    all_points = np.vstack((vert_cut_points, side_cut_points))
    all_colors = np.vstack((vert_cut_colors, side_cut_colors))

    # neue Punktwolke erzeugen
    pkg = o3d.geometry.PointCloud()
    pkg.points = o3d.utility.Vector3dVector(all_points)
    pkg.colors = o3d.utility.Vector3dVector(all_colors)

    if debug:
        visualize_pcl(pkg, title="6. Punkte unterhalb Tischhöhe entfernt (nur vertikale Normalen)")


    # --- 7. Clustering (DBSCAN) -> Ausreißer entfernen---
    # DBSCAN (mit pkg aus 5. RANSAC)
    biggest_structure = clustering(pcl=pkg, dbscan_eps=dbscan_eps, dbscan_min_points=dbscan_min_points)
    # Visualisierung
    if debug:
        visualize_pcl(biggest_structure, title="7. Clustering: Biggest Structure")

    return biggest_structure



# Funktionsaufruf
if __name__ == "__main__":
    from utils.moge_depth_estimation import moge_infer, moge_load_model
    from rescale_depth_map import rescale_dmap
    from depth_map_to_point_cloud import dmap_to_pcl, get_camera_params

    # Paths
    dir = "../data/examples/data_a/20260302_130539"
    timestamp = os.path.basename(dir)
    img_path = f"{dir}/{timestamp}.png"
    json_path = f"{dir}/{timestamp}.json"
    dmap_zed_path = f"{dir}/{timestamp}.npy"

    # Set Parameter
    from config import x_crop, y_crop, pt1, pt2, depth_pt1, depth_pt2
    estimated_depth = True
    debug = True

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
    import time
    start = time.time()
    pcl_filtered = filter_pcl(pcl=pcl, debug=debug)
    end = time.time()
    print(f"Filtering time: {end - start}")

    # --- Visualisierung ---
    visualize_pcl(pcl, title="unfiltered")              # Source
    visualize_pcl(pcl_filtered, title="filtered")       # Filtered

    # # --- Speichern ---
    # o3d.io.write_point_cloud("test.ply", pcl_filtered, write_ascii=True)