import json
import os
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from PIL import Image
import io
import seaborn as sns


# Erhalte alle Pfade zu den erstellten Output-json files
def get_json_files(output_dir: str) -> list:
    # Liste zur Speicherung
    json_files = []

    # Durchlaufe alle Unterordner und sammele Dateipfade in entsprechender Liste
    for dirpath, _, filenames in os.walk(output_dir):
        for filename in filenames:
            if filename.endswith(".json"):
                json_files.append(os.path.join(dirpath, filename))

    return json_files


# Extrahiere wichtige Werte aus der json für die nächste Zeile
def create_df_row(json_data: dict) -> dict:
    def safe_get(d, *keys, default=None):
        for k in keys:
            if d is None or k not in d:
                return default
            d = d[k]
        return d

    def safe_div(a, b):
        try:
            return a / b if a is not None and b is not None else None
        except ZeroDivisionError:
            return None

    def safe_sub(a, b):
        return a - b if a is not None and b is not None else None

    def safe_mul(*args):
        if any(x is None for x in args):
            return None
        result = 1 # Startwert
        for x in args:
            result *= x
        return result

    # --- Vermessung ---
    # Reale Maße
    p_len = safe_get(json_data, "metadata", "p_length")
    p_wid = safe_get(json_data, "metadata", "p_width")
    p_hei = safe_get(json_data, "metadata", "p_height")
    # p_vol = safe_mul(p_len, p_wid, p_hei)

    # ZED Maße
    z_len = safe_get(json_data, "measurements", "dims_zed", "length_m")
    z_wid = safe_get(json_data, "measurements", "dims_zed", "width_m")
    z_hei = safe_get(json_data, "measurements", "dims_zed", "height_m")
    # z_vol = safe_mul(z_len, z_wid, z_hei)

    # MDE Maße
    e_len = safe_get(json_data, "measurements", "dims_est", "length_m")
    e_wid = safe_get(json_data, "measurements", "dims_est", "width_m")
    e_hei = safe_get(json_data, "measurements", "dims_est", "height_m")
    # e_vol = safe_mul(e_len, e_wid, e_hei)

    row = {
        # Neue Zeile mit Timestamp
        "id": safe_get(json_data, "metadata", "p_id"),
        "timestamp": safe_get(json_data, "metadata", "timestamp"),
        "depth_mode": safe_get(json_data, "metadata", "depth_mode"),

        # Reale gemessene Größen
        "real_length": p_len,
        "real_width": p_wid,
        "real_height": p_hei,
        # "real_volume": p_vol,


        # --- ZED ---
        # Ermittelte Größen (Punktwolke, ZED)
        "measured_length_zed": z_len,
        "measured_width_zed": z_wid,
        "measured_height_zed": z_hei,
        # "measured_volume_zed": z_vol,

        # Relationen bestimmen
        "rel_length_diff_zed": safe_div(z_len, p_len),      # Ermittelt / Real
        "rel_width_diff_zed":  safe_div(z_wid, p_wid),      # Ermittelt / Real
        "rel_height_diff_zed": safe_div(z_hei, p_hei),      # Ermittelt / Real
        # "rel_volume_diff_zed": safe_div(z_vol, p_vol),      # Ermittelt / Real

        # Absolute Abweichungen
        "abs_length_diff_zed": safe_sub(z_len, p_len),      # Ermittelt - Real
        "abs_width_diff_zed":  safe_sub(z_wid, p_wid),      # Ermittelt - Real
        "abs_height_diff_zed": safe_sub(z_hei, p_hei),      # Ermittelt - Real
        # "abs_volume_diff_zed": safe_sub(z_vol, p_vol),      # Ermittelt - Real


        # --- Estimated ---
        # Ermittelte Größen (Punktwolke, Estimated)
        "measured_length_est": e_len,
        "measured_width_est": e_wid,
        "measured_height_est": e_hei,
        # "measured_volume_est": e_vol,

        # Relationen bestimmen
        "rel_length_diff_est": safe_div(e_len, p_len),      # Ermittelt / Real
        "rel_width_diff_est":  safe_div(e_wid, p_wid),      # Ermittelt / Real
        "rel_height_diff_est": safe_div(e_hei, p_hei),      # Ermittelt / Real
        # "rel_volume_diff_est": safe_div(e_vol, p_vol),      # Ermittelt / Real

        # Absolute Abweichungen
        "abs_length_diff_est": safe_sub(e_len, p_len),      # Ermittelt - Real
        "abs_width_diff_est": safe_sub(e_wid, p_wid),       # Ermittelt - Real
        "abs_height_diff_est": safe_sub(e_hei, p_hei),      # Ermittelt - Real
        # "abs_volume_diff_est": safe_sub(e_vol, p_vol),      # Ermittelt - Real


        # --- Depth Map Metrics ---
        "absrel_dmap": safe_get(json_data, "dmap_metrics", "AbsRel"),
        "sqrel_dmap": safe_get(json_data, "dmap_metrics", "SqRel"),
        "rmse_dmap": safe_get(json_data, "dmap_metrics", "RMSE"),
        "rmselog_dmap": safe_get(json_data, "dmap_metrics", "RMSE_log"),
        "delta1_dmap": safe_get(json_data, "dmap_metrics", "delta1"),
        "delta2_dmap": safe_get(json_data, "dmap_metrics", "delta2"),
        "delta3_dmap": safe_get(json_data, "dmap_metrics", "delta3"),
    }

    return row


# Formatiere Excel-Tabelle (Spaltennamen vollständig anzeigen)
def format_excel(path_to_excel: str):
    # --- Excel formatieren ---
    # Excel-Datei laden
    wb = load_workbook(path_to_excel)
    ws = wb.active

    # --- Automatische Spaltenbreite basierend auf längstem Eintrag ---
    for col in ws.columns:
        max_length = 0
        column = col[0].column_letter  # Buchstabe der Spalte
        for cell in col:
            try:
                length = len(str(cell.value))
                if length > max_length:
                    max_length = length
            except:
                pass
        adjusted_width = max_length + 3  # etwas Puffer
        ws.column_dimensions[column].width = adjusted_width

    # --- Bestimmte Spalten auf 4 Nachkommastellen formatieren ---
    exclude_headers = ["id", "timestamp", "depth_mode"]

    for col in ws.columns:
        header_value = str(col[0].value).lower()
        if header_value in exclude_headers:
            continue  # Überspringe Formatierung für IDs und Strings

        col_letter = col[0].column_letter
        for cell in ws[col_letter][1:]:
            if isinstance(cell.value, (int, float)):
                cell.number_format = "0.0000"

    # --- Spalten einfärben für bessere Übersicht ---
    # Farben definieren
    blue_fill = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")    # hellblau
    green_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")   # hellgrün
    red_fill = PatternFill(start_color="F8CBAD", end_color="F8CBAD", fill_type="solid")     # hellrot
    gray_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")    # hellgrau
    purple_fill = PatternFill(start_color="E4DFEC", end_color="E4DFEC", fill_type="solid")  # helllila

    for col in ws.columns:
        header = str(col[0].value).lower()  # Header als String, case-insensitive

        if "_zed" in header:
            fill = blue_fill
        elif "real_" in header:
            fill = red_fill
        elif "_est" in header:
            fill = green_fill
        elif "_dmap" in header:
            fill = purple_fill
        else:
            fill = gray_fill

        # komplette Spalte färben (inkl. Header)
        for cell in col:
            cell.fill = fill

    wb.save(path_to_excel)


# Formatiere den Dataframe für das results.png Bild
def format_df_for_results(df: pd.DataFrame) -> pd.DataFrame:
    # Mittelwerte für die wichtigen Spalten bilden
    # Mean Absolute Error (MAE)
    mean_abs_length_diff_zed = df["abs_length_diff_zed"].abs().mean()
    mean_abs_length_diff_est = df["abs_length_diff_est"].abs().mean()
    mean_abs_width_diff_zed = df["abs_width_diff_zed"].abs().mean()
    mean_abs_width_diff_est = df["abs_width_diff_est"].abs().mean()
    mean_abs_height_diff_zed = df["abs_height_diff_zed"].abs().mean()
    mean_abs_height_diff_est = df["abs_height_diff_est"].abs().mean()

    # Mean Absolute Relative Error (AbsRel)
    mean_rel_length_diff_zed = (df["rel_length_diff_zed"] - 1).abs().mean()
    mean_rel_length_diff_est = (df["rel_length_diff_est"] - 1).abs().mean()
    mean_rel_width_diff_zed = (df["rel_width_diff_zed"] - 1).abs().mean()
    mean_rel_width_diff_est = (df["rel_width_diff_est"] - 1).abs().mean()
    mean_rel_height_diff_zed = (df["rel_height_diff_zed"] - 1).abs().mean()
    mean_rel_height_diff_est = (df["rel_height_diff_est"] - 1).abs().mean()


    # Dataframe ins richtige Format bringen & Mittelwerte zuordnen
    new_df = pd.DataFrame({
        "cat": ["length_diff_zed", "length_diff_mde", "width_diff_zed", "width_diff_mde", "height_diff_zed", "height_diff_mde"],
        "meter": [mean_abs_length_diff_zed, mean_abs_length_diff_est, mean_abs_width_diff_zed, mean_abs_width_diff_est, mean_abs_height_diff_zed, mean_abs_height_diff_est],
        "percent": [mean_rel_length_diff_zed, mean_rel_length_diff_est, mean_rel_width_diff_zed, mean_rel_width_diff_est, mean_rel_height_diff_zed, mean_rel_height_diff_est],
    })

    return new_df


# Erstelle einen Output Plot zur Visualisierung der durchschnittlichen Abweichungen über den Datensatz
def create_results_img(df: pd.DataFrame):
    """
    Dual-Axis Horizontal Barplot:
    - Oben: Meter (obere X-Achse)
    - Unten: Percent (untere X-Achse)
    - Meter-Balken über Percent-Balken
    """
    # --- Verarbeite Dataframe ---
    num_data_points = len(df)               # len(df) = Zeilenanzahl Ursprungsdataframe
    df = format_df_for_results(df)

    # --- Erstelle Plot ---
    y_pos = np.arange(len(df))               # y-Positionen
    fig = plt.figure(figsize=(12, 6))        # Erstelle fig

    ax_p = fig.add_subplot(111)              # Untere Achse = Percent
    ax_m = ax_p.twiny()                      # Obere Achse = Meter
    bar_h = 0.35                             # Höhe der Balken festlegen

    # --- BALKEN: Meter oben, Percent unten ---
    bars_percent = ax_p.barh(
        y_pos + bar_h / 2,      # Percent-Balken leicht nach oben
        df["percent"],
        height=bar_h,
        color="#ff7f0e",
        alpha=0.85,
        label="Percent"
    )
    bars_meter = ax_m.barh(
        y_pos - bar_h / 2,      # Meter-Balken leicht nach unten → über Percent
        df["meter"],
        height=bar_h,
        color="#1f77b4",
        alpha=0.85,
        label="Meter"
    )

    # --- Y-ACHSE ---
    ax_p.set_yticks(y_pos)
    ax_p.set_yticklabels(df["cat"])
    ax_p.invert_yaxis()
    ax_p.set_ylabel("")

    # --- Bereich & Ticks ---
    # Wertebereiche der Achsen
    max_range_m = abs(df["meter"]).max() + (abs(df["meter"]).max() / 20)        # Setze Maximalwert der Achse (max + 5% Puffer)
    max_range_p = abs(df["percent"]).max() + (abs(df["percent"]).max() / 20)    # Setze Maximalwert der Achse (max + 5% Puffer)
    max_range_m = np.ceil(max_range_m * 50) / 50    # Rundet auf nächsthöheres Zwanzigstel
    max_range_p = np.ceil(max_range_p * 20) / 20    # Rundet auf nächsthöheres Zwanzigstel

    # Achsenlimits setzen
    ax_m.set_xlim(0, max_range_m)
    ax_p.set_xlim(0, max_range_p)

    # Hauptticks setzen
    # main_ticks_m = np.arange(0, max_range_m, 0.05)     # Letzter Wert setzt Frequenz der Main Ticks
    # main_ticks_p = np.arange(0, max_range_p, 0.05)     # Letzter Wert setzt Frequenz der Main Ticks
    step = 0.01
    n_ticks_p = int(round(max_range_p / step)) + 1
    main_ticks_p = np.linspace(0, max_range_p, n_ticks_p)

    n_ticks_m = int(round(max_range_m / step)) + 1
    main_ticks_m = np.linspace(0, max_range_m, n_ticks_m)

    # Hauptticks setzen
    ax_m.set_xticks(main_ticks_m)
    ax_p.set_xticks(main_ticks_p)

    # Minor-Ticks
    ax_p.xaxis.set_minor_locator(AutoMinorLocator(n=5))     # 5 Minor-Ticks pro Major-Tick
    ax_m.xaxis.set_minor_locator(AutoMinorLocator(n=5))     # 5 Minor-Ticks pro Major-Tick
    # ax_m.set_xticks(np.arange(0, max_range_m + 0.01, 0.01), minor=True)
    # ax_p.set_xticks(np.arange(0, max_range_p + 0.01, 0.01), minor=True)

    ax_m.tick_params(axis='x', which='minor', length=3, color="gray")
    ax_p.tick_params(axis='x', which='minor', length=3, color="gray")

    # --- Achsenbeschriftungen ---
    ax_m.set_xlabel("durchschnittliche absolute Abweichung [m] (MAE)")              # Oben
    ax_p.set_xlabel("durchschnittliche relative Abweichung [%/100] (AbsRel)")       # Unten

    # --- Nulllinie ---
    ax_m.axvline(0, color="black", linewidth=1)
    ax_p.axvline(0, color="black", linewidth=1)

    # --- Balkenbeschriftungen ---
    def label_bars(ax, bars):
        x_offset = 0.02 * ax.get_xlim()[1]  # 2% der Achsenlänge
        for bar in bars:
            w = bar.get_width()
            if w == 0:
                continue
            ax.text(
                w + x_offset,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}",
                va="center",
                ha="left" if w > 0 else "right",
                fontsize=9
            )

    label_bars(ax_m, bars_meter)
    label_bars(ax_p, bars_percent)

    # --- Legende: oben links innerhalb des Diagramms ---
    fig.legend(
        handles=[bars_meter, bars_percent],
        labels=["Meter", "Prozent"],
        loc="upper left",
        fontsize=10,
        frameon=True
    )

    # --- Titel ---
    plt.title(f"Abweichungen in Meter und Prozent – {num_data_points} Datenpunkte", fontsize=14, pad=20)

    return fig


# Formatiere den Dataframe für das results.png Bild
def format_df_for_bias_metrics(df: pd.DataFrame) -> pd.DataFrame:
    # Bias (Mittelwert der rohen Abweichungen)
    bias_length_zed = df["abs_length_diff_zed"].mean()
    bias_length_est = df["abs_length_diff_est"].mean()
    bias_width_zed = df["abs_width_diff_zed"].mean()
    bias_width_est = df["abs_width_diff_est"].mean()
    bias_height_zed = df["abs_height_diff_zed"].mean()
    bias_height_est = df["abs_height_diff_est"].mean()

    # Neues DataFrame erstellen
    new_df = pd.DataFrame({
        "cat": ["bias_length_zed", "bias_length_est", "bias_width_zed", "bias_width_est", "bias_height_zed", "bias_height_est"],
        "bias": [bias_length_zed, bias_length_est, bias_width_zed, bias_width_est, bias_height_zed, bias_height_est],
    })

    return new_df


# Formatiere den Dataframe für das results.png Bild
def format_df_for_dmap_metrics(df: pd.DataFrame) -> pd.DataFrame:
    # Liste der relevanten Spalten
    columns = [
        "absrel_dmap",
        "sqrel_dmap",
        "rmse_dmap",
        "rmselog_dmap",
        "delta1_dmap",
        "delta2_dmap",
        "delta3_dmap"
    ]

    # Mittelwerte berechnen
    means = df[columns].mean()

    # Neues DataFrame erstellen
    new_df = pd.DataFrame({
        "cat": means.index,
        "meter": means.values
    })

    return new_df


# Erstelle einen Output Plot zur Visualisierung der durchschnittlichen Depth Map Metriken über den Datensatz
def create_metrics_table_img(df: pd.DataFrame, title: str):
    """
    Erzeugt eine Tabelle aus einem DataFrame.
    Jede Kategorie wird eine Spalte, die Werte stehen darunter.
    """
    value_cols = [c for c in df.columns if c != 'cat']
    if not value_cols:
        raise ValueError("Der DataFrame muss neben 'cat' mindestens eine weitere Spalte enthalten.")

    # erste gefundene Spalte als Messwert nehmen (z.B. 'meter', etc.)
    target_col = value_cols[0]

    # Pivotieren: 'cat' wird Spaltenname, 'meter' die Werte
    table_df = df.set_index('cat')[[target_col]].round(5).T     # auf 5 Nachkommastellen runden

    # Dynamische Skalierung der Breite
    num_cols = len(table_df.columns)
    # Pro Spalte ca. 1.8 units Breite, aber mindestens 8 insgesamt
    dynamic_width = max(8, num_cols * 1.8)

    # --- Matplotlib Figure ---
    fig, ax = plt.subplots(figsize=(dynamic_width, 2.5))
    ax.axis('off')  # Achsen ausblenden

    # Tabelle erstellen
    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc='center',
        loc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(0.9, 2)

    # Titel setzen, kleinerer Abstand
    ax.set_title(title, fontsize=14, pad=2, y=0.75)
    plt.tight_layout()

    return fig


# Kombiniere die Bilder zu einem gemeinsamen results.png Bild
def combine_plots(fig1, fig2, fig3, output_dir: str):
    """
    Kombiniert zwei Matplotlib-Figuren in ein PNG-Bild (vertikal) und speichert es.
    """
    whitespace = 30

    # --- Figure 1 in PIL Image konvertieren ---
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format='png', dpi=300, bbox_inches='tight')
    buf1.seek(0)
    img1 = Image.open(buf1)

    # --- Figure 2 in PIL Image konvertieren ---
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format='png', dpi=300, bbox_inches='tight')
    buf2.seek(0)
    img2 = Image.open(buf2)

    # --- Figure 2 in PIL Image konvertieren ---
    buf3 = io.BytesIO()
    fig3.savefig(buf3, format='png', dpi=300, bbox_inches='tight')
    buf3.seek(0)
    img3 = Image.open(buf3)

    # --- Neue Höhe und Breite für das kombinierte Bild ---
    combined_width = max(img1.width, img2.width, img3.width)
    combined_height = img1.height + whitespace + img2.height + whitespace + img3.height

    # Skaliere img2 und img3 direkt (einfacher Einzeiler)
    target_w = img1.width
    img2 = img2.resize((target_w, int(img2.height * target_w / img2.width)), Image.Resampling.LANCZOS)
    img3 = img3.resize((target_w, int(img3.height * target_w / img3.width)), Image.Resampling.LANCZOS)

    # --- Leeres Bild erstellen ---
    combined_img = Image.new('RGB', (combined_width, combined_height), (255, 255, 255))

    # --- Bilder einfügen ---
    combined_img.paste(img1, (0, 0))
    y_offset_img2 = img1.height + whitespace
    combined_img.paste(img2, (0, y_offset_img2))
    y_offset_img3 = y_offset_img2 + img2.height + whitespace
    combined_img.paste(img3, (0, y_offset_img3))

    # --- Speichern ---
    save_path = os.path.join(output_dir, "results.png")
    combined_img.save(save_path, dpi=(300, 300))


def format_df_for_scatterplot(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    data_zed = {
        f"real": df[f"real_{dimension}"],
        f"error": df[f"abs_{dimension}_diff_zed"],
        f"rel_error": (df[f"rel_{dimension}_diff_zed"] - 1)*100,
        f"measured": df[f"measured_{dimension}_zed"],
        "system": "zed",
        "dimension": dimension,
    }

    data_est = {
        f"real": df[f"real_{dimension}"],
        f"error": df[f"abs_{dimension}_diff_est"],
        f"rel_error": (df[f"rel_{dimension}_diff_est"] - 1)*100,
        f"measured": df[f"measured_{dimension}_est"],
        "system": "mde",
        "dimension": dimension,
    }

    new_df_zed = pd.DataFrame(data_zed)
    new_df_est = pd.DataFrame(data_est)

    final_df = pd.concat([new_df_zed, new_df_est], ignore_index=True)

    return final_df


def create_scatter_plot(df: pd.DataFrame, output_dir: str):
    # Create Dataframes
    df_length = format_df_for_scatterplot(df, "length")
    df_width = format_df_for_scatterplot(df, "width")
    df_height = format_df_for_scatterplot(df, "height")

    final_df = pd.concat([df_length, df_width, df_height], ignore_index=True)

    # Plot-Stil festlegen
    sns.set_theme(style="whitegrid")

    # Farben explizit definieren (z.B. Blau für ZED, Orange für EST)
    colors = {"zed": "#785EF0", "mde": "#FFC20A"}

    # Erstellung des FacetGrid (erlaubt separate Plots für L, B, H nebeneinander)
    g = sns.FacetGrid(
        final_df,
        col="dimension",
        hue="system",
        hue_order=["zed", "mde"],  # Reihenfolge festlegen
        palette=colors,
        height=5,
        aspect=1.2
    )

    # Streudiagramm und Nulllinie hinzufügen
    g.map(sns.scatterplot, "real", "error", alpha=0.7)
    for ax in g.axes.flat:
        ax.axhline(y=0, ls='--', c='red', lw=1.5, alpha=0.5)

    # Achsenbeschriftungen und Legende
    g.set_axis_labels("Reale Dimension (m)", "Messfehler (Δ m)")
    g.set_titles("{col_name}")
    g.add_legend(title="Messsystem")
    for handle in g._legend.legend_handles:
        if hasattr(handle, 'set_sizes'):
            handle.set_sizes([100.0])

    # Speichern des Diagramms
    # 'bbox_inches="tight"' sorgt dafür, dass Legenden oder Achsenbeschriftungen nicht abgeschnitten werden.
    save_path = os.path.join(output_dir, "scatterplot.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    # Save DataFrame
    save_path_df = os.path.join(output_dir, "scatterplot_df.xlsx")
    final_df.to_excel(save_path_df, index=False, engine="openpyxl")


# Erstellt die Gesamtmetriken für den gesamten Output-Ordner
def create_metrics(output_dir: str):
    # --- Excel erstellen ---
    # Alle Pfade zu jsons in output_dir sammeln
    json_files = get_json_files(output_dir=output_dir)

    # Vorbereitungen für DataFrame
    rows = []

    # Iteriere über alle json_files
    for file in json_files:
        with open(file, "r", encoding="utf-8") as f:
            json_data = json.load(f)
        # Erstelle neue Reihe und hänge sie an die bisherigen an
        row = create_df_row(json_data=json_data)
        rows.append(row)

    # DataFrame erstellen & speichern
    df = pd.DataFrame(rows)
    save_path = os.path.join(output_dir, "aggregated_metrics.xlsx")
    df.to_excel(save_path, index=False, engine="openpyxl")

    # --- Excel formatieren ---
    format_excel(path_to_excel=save_path)

    # --- result plots erstellen (.png) ---
    plot1 = create_results_img(df=df)
    df_bias = format_df_for_bias_metrics(df=df)
    plot2 = create_metrics_table_img(df=df_bias, title="Bias (ME)")
    df_mde_metrics = format_df_for_dmap_metrics(df=df)
    plot3 = create_metrics_table_img(df=df_mde_metrics, title="Depth Map Metrics")
    combine_plots(fig1=plot1, fig2=plot2, fig3=plot3, output_dir=output_dir)

    # --- scatter plots erstellen (.png) ---
    create_scatter_plot(df=df, output_dir=output_dir)
