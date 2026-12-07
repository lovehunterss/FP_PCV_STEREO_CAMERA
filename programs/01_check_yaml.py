import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

YAML_PATH = BASE_DIR / "calibration" / "stereo_calibration.yml"

print("====================================")
print("   PEMERIKSAAN PARAMETER KALIBRASI")
print("====================================")

if not YAML_PATH.exists():
    print("ERROR: File YAML tidak ditemukan!")
    print("Letakkan file di folder calibration.")
    raise SystemExit

fs = cv2.FileStorage(str(YAML_PATH), cv2.FILE_STORAGE_READ)

if not fs.isOpened():
    print("ERROR: File YAML gagal dibuka!")
    raise SystemExit

parameters = [
    "mtx_left",
    "dist_left",
    "mtx_right",
    "dist_right",
    "R",
    "T",
    "R1",
    "R2",
    "P1",
    "P2",
    "Q"
]

print("\nHASIL PEMERIKSAAN:")

for name in parameters:
    value = fs.getNode(name).mat()

    if value is None:
        print(f"[GAGAL] {name} tidak ditemukan")
    else:
        print(f"[OK] {name} berhasil dibaca")
        print("Bentuk data:", value.shape)

image_size = fs.getNode("image_size").mat()

if image_size is not None:
    print("\nUkuran gambar:", image_size.flatten())
else:
    print("\n[PERINGATAN] image_size tidak ditemukan")

T = fs.getNode("T").mat()

if T is not None:
    baseline = np.linalg.norm(T)
    print("\nPanjang baseline:", baseline)
    print("Satuan mengikuti satuan kalibrasi.")

fs.release()

print("\n====================================")
print("Pemeriksaan selesai.")
print("====================================")