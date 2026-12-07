
import cv2
import numpy as np
from pathlib import Path

# =====================================
# DIREKTORI
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

LEFT_DIR = BASE_DIR / "calibration" / "left"
RIGHT_DIR = BASE_DIR / "calibration" / "right"

YAML_PATH = BASE_DIR / "calibration" / "stereo_calibration.yml"

OUTPUT_DIR = BASE_DIR / "results" / "disparity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# MEMBACA PARAMETER KALIBRASI
# =====================================

fs = cv2.FileStorage(str(YAML_PATH), cv2.FILE_STORAGE_READ)

if not fs.isOpened():
    raise FileNotFoundError("File kalibrasi tidak ditemukan!")

P1 = fs.getNode("P1").mat()
P2 = fs.getNode("P2").mat()
image_size = fs.getNode("image_size").mat()

fs.release()

width, height = [int(v) for v in image_size.flatten()]

# Panjang fokus dalam piksel
focal_length = P1[0, 0]

# Baseline dalam cm
baseline = np.linalg.norm(P2[:, 3]) / focal_length

print("Focal length:", focal_length, "pixel")
print("Baseline:", baseline, "cm")

# =====================================
# STEREO MATCHER
# =====================================

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=5,
    P1=8 * 1 * 5**2,
    P2=32 * 1 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# =====================================
# MEMBACA PASANGAN GAMBAR
# =====================================

extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]

left_files = {}
right_files = {}

for ext in extensions:
    for path in LEFT_DIR.glob(ext):
        left_files[path.stem] = path

    for path in RIGHT_DIR.glob(ext):
        right_files[path.stem] = path

common_names = sorted(
    set(left_files.keys()) & set(right_files.keys())
)

if not common_names:
    print("\nBelum ada pasangan gambar kiri dan kanan.")
    print("Masukkan pasangan gambar ke folder calibration/left dan right.")
    raise SystemExit

# =====================================
# PROSES DISPARITY
# =====================================

for name in common_names:

    left = cv2.imread(str(left_files[name]))
    right = cv2.imread(str(right_files[name]))

    if left is None or right is None:
        print("Gagal membaca gambar:", name)
        continue

    if left.shape != right.shape:
        print("Ukuran gambar berbeda:", name)
        continue

    if (left.shape[1], left.shape[0]) != (width, height):
        print("Resolusi tidak sesuai:", name)
        continue

    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(
        gray_left,
        gray_right
    ).astype(np.float32) / 16.0

    valid = disparity > 0

    if not np.any(valid):
        print("Disparity tidak ditemukan:", name)
        continue

    # Visualisasi disparity
    disparity_visual = np.zeros_like(disparity, dtype=np.uint8)

    disparity_visual[valid] = cv2.normalize(
        disparity[valid],
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Menghitung jarak dari disparity
    distance = np.zeros_like(disparity, dtype=np.float32)

    distance[valid] = (
        focal_length * baseline / disparity[valid]
    )

    # Jarak median untuk mengurangi pengaruh noise
    median_disparity = np.median(disparity[valid])
    median_distance = focal_length * baseline / median_disparity

    # Simpan hasil
    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_disparity.jpg"),
        disparity_visual
    )

    np.save(
        str(OUTPUT_DIR / f"{name}_distance.npy"),
        distance
    )

    print("\nGambar:", name)
    print("Median disparity:", round(float(median_disparity), 2), "pixel")
    print("Estimasi jarak:", round(float(median_distance), 2), "cm")

print("\nDISPARITY SELESAI")
print("Hasil disimpan di:", OUTPUT_DIR)
