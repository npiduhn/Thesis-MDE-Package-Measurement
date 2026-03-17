import os
import urllib.request
import sys

# Downloads model weights, if not downloaded yet
def check_for_weights(model_path: str, download_url: str = "https://huggingface.co/Ruicheng/moge-2-vitl/resolve/main/model.pt?download=true"):
    # Shows progress in console
    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        downloaded_mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        percent = downloaded / total_size * 100 if total_size > 0 else 0
        bar_length = 25  # Breite des Ladebalkens
        filled_length = int(bar_length * percent / 100)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)

        sys.stdout.write(
            f"\r\033[91m⬇️ Download: {downloaded_mb:.2f} MB / {total_mb:.2f} MB "
            f"[{bar}] {percent:.2f}%\033[0m"
        )
        sys.stdout.flush()

    if not os.path.exists(model_path):
        print("\033[91mModel nicht vorhanden. Datei wird heruntergeladen...\033[0m")
        download_dir = os.path.dirname(model_path)      # e.g. model_path = "models/checkpoints/model.pt", download_dir = "models/checkpoints/"
        os.makedirs(download_dir, exist_ok=True)
        temp_path = model_path + ".part"
        try:
            urllib.request.urlretrieve(download_url, temp_path, reporthook=progress)
            os.rename(temp_path, model_path)
            print("\nDownload abgeschlossen.")
        except Exception as e:
            print(f"\nDownload fehlgeschlagen: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)


# Funktionsaufruf
if __name__ == "__main__":
    check_for_weights("../weights/moge-2-vit-l.pt")