
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "results" / "test_disparity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("===================================")
print("       TEST STEREO DISPARITY")
print("===================================")

width = 640
height = 480

# Membuat gambar sintetis dengan tekstur acak
rng = np.random.default_rng(42)
left = rng.integers(0, 256, (height, width), dtype=np.uint8)

# Membuat gambar kanan dengan pergeseran horizontal
known_disparity = 16
right = np.zeros_like(left)
right[:, :-known_disparity] = left[:, known_disparity:]

# Membuat StereoSGBM
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=64,
    blockSize=5,
    P1=8 * 5**2,
    P2=32 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=5,
    speckleWindowSize=0,
    speckleRange=2
)

# Menghitung disparity
disparity = stereo.compute(left, right).astype(np.float32) / 16.0

# Mengambil nilai disparity valid
valid = disparity > 0

if not np.any(valid):
    raise RuntimeError("Disparity tidak berhasil dihitung!")

median_disparity = np.median(disparity[valid])

# Normalisasi visualisasi
visual = np.zeros_like(left)
visual[valid] = cv2.normalize(
    disparity[valid],
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

# Menyimpan hasil
cv2.imwrite(str(OUTPUT_DIR / "left_synthetic.jpg"), left)
cv2.imwrite(str(OUTPUT_DIR / "right_synthetic.jpg"), right)
cv2.imwrite(str(OUTPUT_DIR / "disparity_result.jpg"), visual)

print("[OK] Gambar kiri berhasil dibuat.")
print("[OK] Gambar kanan berhasil dibuat.")
print("[OK] StereoSGBM berhasil dijalankan.")
print("Disparity yang ditentukan:", known_disparity, "pixel")
print("Median disparity terhitung:", round(float(median_disparity), 2), "pixel")

print("\nTEST DISPARITY BERHASIL!")
print("Hasil:", OUTPUT_DIR)
