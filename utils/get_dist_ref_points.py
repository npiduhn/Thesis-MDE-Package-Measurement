import os
import numpy as np
import cv2 as cv

from config import pt1, pt2

recordings_dir = "../data/dataset_20260302/data/NEURAL_PLUS"

def get_depth_ref_points(recordings_dir):
    dmap_zed_files = []
    # Durchlaufe alle Unterordner und sammele Dateipfade in entsprechender Liste
    for dirpath, _, filenames in os.walk(recordings_dir):
        for filename in filenames:
            if filename.endswith(".npy"):
                if not filename.endswith("_est.npy"):
                    dmap_zed_files.append(os.path.join(dirpath, filename))

    depth_values_pt1 = []
    depth_values_pt2 = []

    # Iteriere über jede gefundene Depth Map (ZED)
    for file in dmap_zed_files:
        dmap = np.load(file)

        depth_pt1 = dmap[pt1]
        depth_pt2 = dmap[pt2]

        depth_values_pt1.append(depth_pt1)
        depth_values_pt2.append(depth_pt2)

    # Bestimme mittlere Tiefe
    mean_pt1 = np.mean(depth_values_pt1)
    mean_pt2 = np.mean(depth_values_pt2)

    return mean_pt1, mean_pt2

if __name__ == "__main__":
    depth_pt1, depth_pt2 = get_depth_ref_points(recordings_dir)
    print("mean depth pt1: ", depth_pt1, "mean depth pt2: ",depth_pt2)