import open3d as o3d
import numpy as np
import os
import copy
import matplotlib.pyplot as plt
import matplotlib
from mpl_toolkits.axes_grid1 import make_axes_locatable

matplotlib.use('TkAgg')  # Auf interaktives backend wechseln
os.environ['XDG_SESSION_TYPE'] = 'x11'


# Visualisiere eine Punktwolke
def visualize_pcl(pcl: o3d.geometry.PointCloud, title: str = ""):
    """
    Zeigt eine Punktwolke mit Koordinatensystem an.
    Achsen: x - Rot, y - Grün, z - Blau
    """
    if len(pcl.points) == 0:
        print("Punktwolke ist leer!")
        return

    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])

    o3d.visualization.draw_geometries(
        [pcl, axes],
        window_name=title,
        width=1280,
        height=720,
        zoom=0.65,
        front=[0, 0, -1],        # Kamera schaut entlang -Z (wie OpenCV)
        lookat=np.mean(np.asarray(pcl.points), axis=0),
        up=[0, -1, 0]            # Y zeigt nach unten
    )


# Speichert die Visualisierung einer Punktwolke als Bilddatei
def save_pcl_as_image(pcl: o3d.geometry.PointCloud, save_path: str = "pcl.jpg", width: int = 1280, height: int = 720, color: list = None):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=width, height=height)
    vis.add_geometry(pcl)

    # Punktwolke einfärben
    # Falls eine Farbe übergeben wurde (z.B. [1, 0.7, 0.2]), färbe die Kopie ein
    if color is not None:
        pcl.paint_uniform_color(color)
    elif not pcl.has_colors():
        # Falls keine Farbe übergeben wurde UND die PCL keine Farben hat -> Standard Orange
        pcl.paint_uniform_color([1, 0.7, 0.2])

    # Kameraeinstellungen anpassen (Blickrichtung)
    ctr = vis.get_view_control()
    ctr.set_zoom(1.25)
    ctr.set_front([0, 0.5, -1])  # Kamera entlang -Z (wie OpenCV)
    ctr.set_lookat(np.mean(np.asarray(pcl.points), axis=0))
    ctr.set_up([0, -1, 0])     # Y zeigt nach unten

    vis.poll_events()
    vis.update_renderer()

    vis.capture_screen_image(save_path)
    vis.destroy_window()


# Visualisiert mehrere Open3d Geometrien gleichzeitig (optional in verschiedenen Farben)
def visualize_geoms(geometries: list[o3d.geometry.Geometry],
                    colors: list[tuple[float, float, float]] = None,
                    title: str = ""):
    """
    Zeigt mehrere Geometrien mit optionalen Farben an.
    Args:
        geometries: Liste von Open3D-Geometrien (Punktwolken, Meshes, etc.).
        colors: Liste von RGB-Farben für jede Geometrie (Werte zwischen 0 und 1).
        title: Fenstertitel.
    """
    if not geometries:
        print("Keine Geometrien zum Anzeigen!")
        return

        # Wir erstellen eine neue Liste für die Anzeige, um die Originale nicht zu verändern
    display_geoms = []

    for i, geom in enumerate(geometries):
        # Erstelle eine tiefe Kopie des Objekts
        temp_geom = copy.deepcopy(geom)

        # Nur wenn eine Farbe für diesen Index definiert ist, färben wir ein
        if colors and i < len(colors):
            if isinstance(temp_geom, o3d.geometry.PointCloud):
                temp_geom.paint_uniform_color(colors[i])

        display_geoms.append(temp_geom)

    # Koordinatensystem hinzufügen
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2, origin=[0, 0, 0])
    display_geoms.append(axes)

    # Mittelpunkt-Berechnung (Nutze die Kopien, Ergebnis bleibt gleich)
    all_points = []
    for geom in display_geoms:
        if isinstance(geom, o3d.geometry.PointCloud) and len(geom.points) > 0:
            all_points.append(np.asarray(geom.points))

    center = np.mean(np.vstack(all_points), axis=0) if all_points else np.array([0, 0, 0])

    o3d.visualization.draw_geometries(
        display_geoms,
        window_name=title,
        width=1280,
        height=720,
        zoom=0.65,
        front=[0, 0, -1],
        lookat=center,
        up=[0, -1, 0]
    )


# Visualisiere eine Depth Map (interaktiv)
def visualize_dmap(dmap: np.ndarray, title: str = "Depth Map", cmap: str = "gray"):
    # Visualisierung
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot Tiefenkarte mit Colormap
    img = ax.imshow(dmap, cmap=cmap)
    ax.set_title(title)
    fig.colorbar(img, ax=ax, fraction=0.046 * (dmap.shape[0] / dmap.shape[1]))

    # Interaktives Tool-Tip
    annot = ax.annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)

    def update_annot(event):
        if event.inaxes == ax and event.xdata is not None and event.ydata is not None:
            x, y = int(event.xdata + 0.5), int(event.ydata + 0.5)
            if 0 <= x < dmap.shape[1] and 0 <= y < dmap.shape[0]:
                z = dmap[y, x]
                annot.xy = (x, y)
                text = f"x: {x},\ny: {y},\nz: {z:.3f}"
                annot.set_text(text)
                annot.set_visible(True)
                fig.canvas.draw_idle()
            else:
                annot.set_visible(False)
                fig.canvas.draw_idle()
        else:
            annot.set_visible(False)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", update_annot)

    plt.tight_layout()
    plt.show()


# Vergleicht ein Bild mit der gemessenen und geschätzten DepthMap (Interaktiver Plot)
def create_comparison_img_with_dmaps(img: np.ndarray, dmap1: np.ndarray, dmap2: np.ndarray, title0: str = "RGB Image", title1: str = "Depth Map - ZED", title2: str = "Depth Map - Estimated", cmap: str = "gray"):
    # Visualisierung
    fig, ax = plt.subplots(1, 3, figsize=(23, 7))

    # Plot image
    ax0 = ax[0].imshow(img, cmap=cmap)
    ax[0].axis('on')
    ax[0].set_title(title0)
    divider0 = make_axes_locatable(ax[0])
    cax0 = divider0.append_axes("right", size="4%", pad=0.05)   # nur Platz reservieren
    cax0.axis('off')                                            # unsichtbar machen, keine Colorbar

    # Plot dmap1
    ax1 = ax[1].imshow(dmap1, cmap=cmap)
    ax[1].axis('on')
    ax[1].set_title(title1)
    divider1 = make_axes_locatable(ax[1])
    cax1 = divider1.append_axes("right", size="4%", pad=0.05)
    fig.colorbar(ax1, cax=cax1)

    # Plot dmap2
    ax2 = ax[2].imshow(dmap2, cmap=cmap)
    ax[2].axis('on')
    ax[2].set_title(title2)
    divider2 = make_axes_locatable(ax[2])
    cax2 = divider2.append_axes("right", size="4%", pad=0.05)
    fig.colorbar(ax2, cax=cax2)

    # Zwei Annotationen (eine je Achse)
    annot0 = ax[0].annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                            bbox=dict(boxstyle="round", fc="w"),
                            arrowprops=dict(arrowstyle="->"))
    annot1 = ax[1].annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                            bbox=dict(boxstyle="round", fc="w"),
                            arrowprops=dict(arrowstyle="->"))
    annot2 = ax[2].annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                            bbox=dict(boxstyle="round", fc="w"),
                            arrowprops=dict(arrowstyle="->"))
    annot0.set_visible(False)
    annot1.set_visible(False)
    annot2.set_visible(False)

    def update_annot(event):
        # Alle Annotationen zunächst ausblenden
        for a in (annot0, annot1, annot2):
            a.set_visible(False)

        if event.inaxes in ax:
            x, y = int(event.xdata + 0.5), int(event.ydata + 0.5)
            h, w = dmap1.shape
            if 0 <= x < w and 0 <= y < h:
                z1 = dmap1[y, x]
                z2 = dmap2[y, x]
                text = f"x: {x}\ny: {y}\nz1: {z1:.3f}\nz2: {z2:.3f}"

                if event.inaxes == ax[0]:
                    annot = annot0
                elif event.inaxes == ax[1]:
                    annot = annot1
                else:
                    annot = annot2

                annot.xy = (x, y)
                annot.set_text(text)
                annot.set_visible(True)
                fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", update_annot)

    plt.tight_layout()

    return fig


