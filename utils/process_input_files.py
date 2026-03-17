import os

# Funktion, um zu prüfen, ob alle Aufnahmen vollständig sind (alle Dateien vorhanden)
def check_recordings(recordings: list, num_recordings: int = 3):
    """
    Check if every item of a list has 5 entries
    """
    total = len(recordings)
    incomplete = []

    # Überprüfe jeden Datensatz auf Vollständigkeit
    for r in recordings:
        if len(r) != num_recordings:  # wir erwarten PNG, NPY, JSON + ggf. NPY (dmap_est)
            incomplete.append(r)

    # Ausgabe je nach Ergebnis
    if incomplete:
        print(f"{len(incomplete)} unvollständige Aufnahmen gefunden von {total}.")
        for r in incomplete[:5]:  # nur ein paar Beispiele zeigen
            print("\nUnvollständig:")
            for f in r:
                print("  ", f)
    elif total == 0:
        print(f"Keine Aufnahmen gefunden! (len(recordings)={len(recordings)})")
    else:
        print(f"Alle {total} Aufnahmen sind vollständig! (num_recordings={num_recordings})")



# Erhalte und matche alle Dateipfade einer Datenaufnahme
def get_files(recordings_dir: str) -> list:
    """
    Durchsucht ein Verzeichnis rekursiv nach bestimmten Datei-Typen
    (PNG, NPY, JSON, PLY), überprüft, ob zu jedem Datensatz alle
    vier Typen vorhanden sind, und gibt eine strukturierte Liste zurück.

    Gesuchte Dateien (input files):
    - RGB-Image (.png)                  >> recordings[0]
    - Depth Map ZED (.npy)              >> recordings[1]
    - Metadata & Camera params (.json)  >> recordings[2]

    """
    # Listen zur Speicherung der gefundenen Dateien
    img_files = []
    dmap_files = []
    json_files = []

    # Durchlaufe alle Unterordner und sammele Dateipfade in entsprechender Liste
    for dirpath, _, filenames in os.walk(recordings_dir):
        for filename in filenames:
            if filename.endswith(".png"):
                img_files.append(os.path.join(dirpath, filename))
            elif filename.endswith(".npy"):
                if not filename.endswith("_est.npy"):
                    dmap_files.append(os.path.join(dirpath, filename))
            elif filename.endswith(".json"):
                json_files.append(os.path.join(dirpath, filename))

    # Überprüfe, ob alle Listen gleich viele Dateien enthalten.
    if len({len(img_files), len(dmap_files), len(json_files)}) != 1:
        print("Gefundene IMG-Dateien:", len(img_files))
        print("Gefundene DMAP-Dateien:", len(dmap_files))
        print("Gefundene JSON-Dateien:", len(json_files))
        raise ValueError("ungleiche Anzahl an Dateien gefunden!")
    else:
        print(f"\nAlle Dateien geladen! ({len(img_files) + len(dmap_files) + len(json_files)})")
        print("Starte Matchen der Pfade!")

    # Hilfsfunktion: entfernt die Dateiendung, um den Basispfad zu erhalten
    def base(p):
        return os.path.splitext(p)[0]

    # Setzen aller Basispfade
    img_bases = set(map(base, img_files))
    dmap_bases = set(map(base, dmap_files))
    json_bases = set(map(base, json_files))

    # Nur Basen, die in allen vier Listen vorkommen
    common_bases = img_bases & dmap_bases & json_bases

    # Erstelle eine Liste von vollständigen Datensatz-Einträgen:
    # [Pfad_zur_PNG, Pfad_zur_NPY, Pfad_zur_JSON, Pfad_zur_PLY]
    recordings = []
    for base_path in sorted(common_bases):
        recordings.append([
            base_path + ".png",
            base_path + ".npy",
            base_path + ".json",
        ])

    # Führe die Vollständigkeitsprüfung durch
    check_recordings(recordings, num_recordings=3)

    return recordings