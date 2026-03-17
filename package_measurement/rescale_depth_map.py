import cv2 as cv
import os
import numpy as np
import matplotlib.pyplot as plt

"""
Ggf. Mittelwerte in Umgebung der Extremstellen verwerten.
Erst mit neuen Daten und endgültiger Konstruktion umsetzbar
Divison durch null bei Berechnung S absichern (z.B. mit +1e-6 bei beiden subtraktionen)
"""

# Funktion zum Wählen der Referenzpunkte -> Printed Koordinaten des Mausklicks
def point_picker(img: np.ndarray):
    """
    Choose exactly two points
    Shows live coordinates while hovering with mouse
    :param img: can be img or dmap
    """
    # Bild von RGB in BGR konvertieren (für opencv Anzeige)
    img = cv.cvtColor(img, cv.COLOR_RGB2BGR)

    # Statusleiste zur Koordinatenanzeige anhängen
    h, w = img.shape[:2]
    status_h = 30  # Höhe der Koordinatenleiste
    # Neues Bild mit Platz unten
    canvas = np.zeros((h + status_h, w, 3), dtype=np.uint8)
    canvas[:h, :, :] = img

    points = []

    def mouse_callback(event, x, y, flags, param):
        display = canvas.copy()     # Kopie um Originalbild nicht zu verändern

        # Statusleiste
        cv.rectangle(display, (0, h), (w, h + status_h), (40, 40, 40), -1)
        if x > w or x < 0 or y > h or y < 0:
            text = "out of frame"
        else:
            text = f"x={x}, y={y}"
        cv.putText(display, text, (10, h + 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # Klick speichern (max. 2, nur im Bild)
        if event == cv.EVENT_LBUTTONDOWN and y < h and len(points) < 2:
            points.append((x, y))
            print(f"Punkt {len(points)}: x={x}, y={y}")

        # Bereits gesetzte Punkte anzeigen
        for p in points:
            cv.circle(display, p, 5, (0, 0, 255), -1)

        cv.imshow("img", display)

    cv.namedWindow("img", cv.WINDOW_NORMAL)
    cv.resizeWindow("img", 1400, 900)
    cv.imshow("img", canvas)
    cv.setMouseCallback("img", mouse_callback)

    # Bild schließen
    cv.waitKey(0)
    cv.destroyAllWindows()

    return points[0], points[1]


# Rescale depth maps to accurate metric scale with the help of two reference points
def rescale_dmap(dmap_est: np.ndarray, depth_pt1: float, depth_pt2: float, pt1: tuple[int, int] = (900, 550), pt2: tuple[int, int] = (420, 1300), debug: bool = False) -> np.ndarray:
    """
    :param dmap_est: estimated depth map
    :param depth_pt1: real depth at pt1
    :param depth_pt2: real depth at pt2
    :param pt1: first reference point (y, x)
    :param pt2: second reference point (y, x)
    :param debug: flag to show intermediate results
    :return:
    """

    # Lese zwei Randpunkte des Tisches aus, um ein Verhältnis herzustellen
    depth_1 = depth_pt1         # hoher Tiefenwert (näherungsweise depth_max)
    depth_2 = depth_pt2         # niedriger Tiefenwert (näherungsweise depth_min)
    z_rel_1 = dmap_est[pt1]     # hoher Tiefenwert (näherungsweise z_max)
    z_rel_2 = dmap_est[pt2]     # niedriger Tiefenwert (näherungsweise z_min)
    if debug:
        print("pt1, pt2: ", pt1, pt2)

    # Gleichung aufstellen
    """
    D_metrisch = S * Z_rel + Off
    """
    S = (depth_2 - depth_1) / (z_rel_2 - z_rel_1)   # Skalierungsfaktor
    Offset1 = depth_1 - S * z_rel_1
    # print("Offset 1:", Offset1)
    Offset2 = depth_2 - S * z_rel_2
    # print("Offset 2:", Offset2)
    Offset = (0.5 * Offset1) + (0.5 * Offset2)
    if debug:
        print("S: ", S)
        print("Offset:", Offset)

    # dmap_est rescalen mit extrahierter Gleichung
    dmap_est_rescaled = S * dmap_est + Offset

    return dmap_est_rescaled



# Funktionsaufruf
if __name__ == "__main__":
    # Paths festlegen
    from utils.visualization import visualize_dmap, create_comparison_img_with_dmaps
    from utils.moge_depth_estimation import moge_infer, moge_load_model
    from config import depth_pt1, depth_pt2, pt1, pt2
    # Paths
    dir = "../data/examples/data_a/20260302_130539"
    timestamp = os.path.basename(dir)
    img_path = f"{dir}/{timestamp}.png"
    json_path = f"{dir}/{timestamp}.json"
    dmap_zed_path = f"{dir}/{timestamp}.npy"


    # Bilder laden
    img = cv.imread(img_path, cv.IMREAD_COLOR_RGB)
    dmap_zed = np.load(dmap_zed_path)
    model = moge_load_model(path_to_model="../weights/moge-2-vit-l.pt")
    dmap_est = moge_infer(model=model, img=img)

    # --- Point Picker ---
    # pt1, pt2 = point_picker(img)

    # --- Rescale ---
    # Vorher
    fig = create_comparison_img_with_dmaps(img=img, dmap1=dmap_zed, dmap2=dmap_est, title2="Depth Map - Estimated Source")
    plt.show()

    # Rescalen
    dmap_est_rescaled = rescale_dmap(dmap_est=dmap_est, depth_pt1=depth_pt1, depth_pt2=depth_pt2, pt1=pt1, pt2=pt2, debug=True)

    # Nachher
    fig2 = create_comparison_img_with_dmaps(img=img, dmap1=dmap_zed, dmap2=dmap_est_rescaled, title2="DMap - Rescaled 1")
    plt.show()
