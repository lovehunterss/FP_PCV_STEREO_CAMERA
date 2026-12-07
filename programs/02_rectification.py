
import cv2
import numpy as np
from pathlib import Path

# ==========================================
# PENGATURAN DIREKTORI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CALIBRATION_DIR = BASE_DIR / "calibration"
LEFT_DIR = CALIBRATION_DIR / "left"
RIGHT_DIR = CALIBRATION_DIR / "right"

OUTPUT_DIR = BASE_DIR / "results" / "rectified"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Gunakan kalibrasi sendiri jika sudah tersedia.
# Jika belum, gunakan kalibrasi Yuke untuk pengujian sementara.
OWN_YAML = CALIBRATION_DIR / "stereo_calibration_own.yml"
REFERENCE_YAML = CALIBRATION_DIR / "stereo_calibration.yml"

if OWN_YAML.exists():
    YAML_PATH = OWN_YAML
else:
    YAML_PATH = REFERENCE_YAML

# ==========================================
# MEMBACA PARAMETER KALIBRASI
# ==========================================

print("===================================")
print("       STEREO RECTIFICATION")
print("===================================")

if not YAML_PATH.exists():
    raise FileNotFoundError(
        f"File kalibrasi tidak ditemukan: {YAML_PATH}"
    )

fs = cv2.FileStorage(str(YAML_PATH), cv2.FILE_STORAGE_READ)

mtx_left = fs.getNode("mtx_left").mat()
dist_left = fs.getNode("dist_left").mat()
mtx_right = fs.getNode("mtx_right").mat()
dist_right = fs.getNode("dist_right").mat()

R1 = fs.getNode("R1").mat()
R2 = fs.getNode("R2").mat()
P1 = fs.getNode("P1").mat()
P2 = fs.getNode("P2").mat()
Q = fs.getNode("Q").mat()

image_size = fs.getNode("image_size").mat()
fs.release()

required_parameters = [
    mtx_left, dist_left, mtx_right, dist_right,
    R1, R2, P1, P2, Q, image_size
]

if any(param is None for param in required_parameters):
    raise ValueError("Parameter kalibrasi tidak lengkap!")

image_size = tuple(
    int(value) for value in image_size.flatten()
)

print("File kalibrasi:", YAML_PATH.name)
print("Resolusi:", image_size)

# ==========================================
# MEMBUAT RECTIFICATION MAP
# ==========================================

map_left_x, map_left_y = cv2.initUndistortRectifyMap(
    mtx_left,
    dist_left,
    R1,
    P1,
    image_size,
    cv2.CV_32FC1
)

map_right_x, map_right_y = cv2.initUndistortRectifyMap(
    mtx_right,
    dist_right,
    R2,
    P2,
    image_size,
    cv2.CV_32FC1
)

# ==========================================
# MEMPROSES PASANGAN GAMBAR
# ==========================================

extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]

left_files = {}

for ext in extensions:
    for path in LEFT_DIR.glob(ext):
        left_files[path.stem] = path

right_files = {}

for ext in extensions:
    for path in RIGHT_DIR.glob(ext):
        right_files[path.stem] = path

common_names = sorted(
    set(left_files.keys()) & set(right_files.keys())
)

if not common_names:
    print("\nBelum ada pasangan gambar yang cocok.")
    print("Masukkan gambar dengan nama yang sama ke:")
    print("calibration/left/")
    print("calibration/right/")
    raise SystemExit

for name in common_names:

    img_left = cv2.imread(str(left_files[name]))
    img_right = cv2.imread(str(right_files[name]))

    if img_left is None or img_right is None:
        print("Gagal membaca:", name)
        continue

    if img_left.shape[:2] != img_right.shape[:2]:
        print("Ukuran gambar kiri dan kanan berbeda:", name)
        continue

    height, width = img_left.shape[:2]

    if (width, height) != image_size:
        print("Resolusi tidak sesuai kalibrasi:", name)
        continue

    rect_left = cv2.remap(
        img_left,
        map_left_x,
        map_left_y,
        cv2.INTER_LINEAR
    )

    rect_right = cv2.remap(
        img_right,
        map_right_x,
        map_right_y,
        cv2.INTER_LINEAR
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_left_rectified.jpg"),
        rect_left
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_right_rectified.jpg"),
        rect_right
    )

    # Gabungkan gambar untuk pemeriksaan garis horizontal
    combined = np.hstack((rect_left, rect_right))

    for y in range(0, height, 40):
        cv2.line(
            combined,
            (0, y),
            (2 * width, y),
            (0, 255, 0),
            1
        )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_comparison.jpg"),
        combined
    )

    print("Berhasil melakukan rectification:", name)

print("\n===================================")
print("RECTIFICATION SELESAI")
print("Jumlah pasangan:", len(common_names))
print("Hasil disimpan di:", OUTPUT_DIR)
print("===================================")
