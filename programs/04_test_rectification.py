
import cv2
import numpy as np
from pathlib import Path

# Direktori proyek
BASE_DIR = Path(__file__).resolve().parent.parent
YAML_PATH = BASE_DIR / "calibration" / "stereo_calibration.yml"
OUTPUT_DIR = BASE_DIR / "results" / "test_rectification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("===================================")
print("   TEST STEREO RECTIFICATION")
print("===================================")

# Membaca parameter kalibrasi
fs = cv2.FileStorage(str(YAML_PATH), cv2.FILE_STORAGE_READ)

if not fs.isOpened():
    raise FileNotFoundError("File kalibrasi tidak dapat dibuka!")

mtx_left = fs.getNode("mtx_left").mat()
dist_left = fs.getNode("dist_left").mat()
R1 = fs.getNode("R1").mat()
P1 = fs.getNode("P1").mat()
image_size = fs.getNode("image_size").mat()

fs.release()

if any(x is None for x in [mtx_left, dist_left, R1, P1, image_size]):
    raise ValueError("Parameter kalibrasi tidak lengkap!")

width, height = [int(x) for x in image_size.flatten()]

print("[OK] Parameter kalibrasi berhasil dibaca.")
print("Resolusi:", width, "x", height)

# Membuat gambar sintetis
synthetic = np.zeros((height, width, 3), dtype=np.uint8)

cv2.rectangle(synthetic, (150, 100), (350, 300), (255, 255, 255), 3)
cv2.circle(synthetic, (250, 200), 50, (0, 255, 0), 3)
cv2.line(synthetic, (0, 240), (width, 240), (0, 0, 255), 2)

cv2.putText(
    synthetic,
    "STEREO TEST",
    (180, 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

# Membuat peta rectification
map_x, map_y = cv2.initUndistortRectifyMap(
    mtx_left,
    dist_left,
    R1,
    P1,
    (width, height),
    cv2.CV_32FC1
)

print("[OK] Peta rectification berhasil dibuat.")

# Melakukan remapping
rectified = cv2.remap(
    synthetic,
    map_x,
    map_y,
    cv2.INTER_LINEAR
)

print("[OK] Proses remapping berhasil.")

# Menyimpan hasil
cv2.imwrite(str(OUTPUT_DIR / "synthetic_original.jpg"), synthetic)
cv2.imwrite(str(OUTPUT_DIR / "synthetic_rectified.jpg"), rectified)

# Memeriksa hasil
saved_image = cv2.imread(
    str(OUTPUT_DIR / "synthetic_rectified.jpg")
)

if saved_image is None:
    raise RuntimeError("Gambar hasil gagal disimpan!")

print("[OK] Gambar hasil berhasil disimpan.")
print("Resolusi hasil:", saved_image.shape[1], "x", saved_image.shape[0])
print("Lokasi hasil:", OUTPUT_DIR)

print("\nTEST RECTIFICATION BERHASIL!")
