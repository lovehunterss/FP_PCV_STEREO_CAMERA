
import cv2
import numpy as np
from pathlib import Path

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = BASE_DIR / "videos"
CALIBRATION_FILE = BASE_DIR / "calibration" / "stereo_calibration.yml"

RESULT_DIR = BASE_DIR / "results" / "measurement"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MANUAL_HEIGHT = 160.0
MANUAL_LENGTH = 28.5
MANUAL_WIDTH = 7.6

LEFT_CAMERA = 2
RIGHT_CAMERA = 1

# ==========================================
# 2. MEMBACA KALIBRASI
# ==========================================

fs = cv2.FileStorage(
    str(CALIBRATION_FILE),
    cv2.FILE_STORAGE_READ
)

if not fs.isOpened():
    raise RuntimeError("File kalibrasi gagal dibuka!")

mtx_left = fs.getNode("mtx_left").mat()
dist_left = fs.getNode("dist_left").mat()
mtx_right = fs.getNode("mtx_right").mat()
dist_right = fs.getNode("dist_right").mat()

R1 = fs.getNode("R1").mat()
R2 = fs.getNode("R2").mat()
P1 = fs.getNode("P1").mat()
P2 = fs.getNode("P2").mat()
T = fs.getNode("T").mat()

fs.release()

baseline = float(np.linalg.norm(T))
focal = float(P1[0, 0])

WIDTH = 640
HEIGHT = 480
SIZE = (WIDTH, HEIGHT)

map_lx, map_ly = cv2.initUndistortRectifyMap(
    mtx_left, dist_left, R1, P1,
    SIZE, cv2.CV_32FC1
)

map_rx, map_ry = cv2.initUndistortRectifyMap(
    mtx_right, dist_right, R2, P2,
    SIZE, cv2.CV_32FC1
)

print("Kalibrasi berhasil dibaca.")
print("Baseline:", baseline, "cm")
print("Focal length:", focal, "pixel")

# ==========================================
# 3. MENCARI VIDEO
# ==========================================

left_files = list(VIDEO_DIR.glob("video_left_*.mp4"))
right_files = list(VIDEO_DIR.glob("video_right_*.mp4"))

left_map = {
    p.stem.replace("video_left_", ""): p
    for p in left_files
}

right_map = {
    p.stem.replace("video_right_", ""): p
    for p in right_files
}

common = sorted(set(left_map) & set(right_map))

if not common:
    raise FileNotFoundError(
        "Pasangan video kiri dan kanan tidak ditemukan!"
    )

timestamp = common[-1]

cap_l = cv2.VideoCapture(str(left_map[timestamp]))
cap_r = cv2.VideoCapture(str(right_map[timestamp]))

if not cap_l.isOpened() or not cap_r.isOpened():
    raise RuntimeError("Video gagal dibuka!")

# ==========================================
# 4. STEREO MATCHING
# ==========================================

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# ==========================================
# 5. MENGAMBIL FRAME
# ==========================================

ret_l, frame_l = cap_l.read()
ret_r, frame_r = cap_r.read()

cap_l.release()
cap_r.release()

if not ret_l or not ret_r:
    raise RuntimeError("Frame video gagal dibaca!")

frame_l = cv2.resize(frame_l, SIZE)
frame_r = cv2.resize(frame_r, SIZE)

rect_l = cv2.remap(
    frame_l, map_lx, map_ly, cv2.INTER_LINEAR
)

rect_r = cv2.remap(
    frame_r, map_rx, map_ry, cv2.INTER_LINEAR
)

gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

disparity = stereo.compute(
    gray_l, gray_r
).astype(np.float32) / 16.0

# ==========================================
# 6. MENGHITUNG KEDALAMAN
# ==========================================

valid = disparity > 0

depth = np.zeros_like(disparity)

depth[valid] = (
    focal * baseline / disparity[valid]
)

# ==========================================
# 7. MEMILIH AREA SUBJEK
# ==========================================

print("\nPilih area seluruh tubuh dari kepala sampai kaki.")
print("Tekan ENTER atau SPACE setelah memilih.")

subject_roi = cv2.selectROI(
    "Pilih Seluruh Tubuh", rect_l,
    showCrosshair=True, fromCenter=False
)

cv2.destroyWindow("Pilih Seluruh Tubuh")

# ==========================================
# 8. MENGUKUR TINGGI BADAN
# ==========================================

def median_depth(roi):
    x, y, w, h = map(int, roi)

    area = depth[y:y+h, x:x+w]
    values = area[area > 0]

    if len(values) == 0:
        return None

    return float(np.median(values))


def measure_size(roi):
    x, y, w, h = map(int, roi)

    z = median_depth(roi)

    if z is None:
        return None, None, None

    height_cm = h * z / focal
    width_cm = w * z / focal

    return height_cm, width_cm, z


if subject_roi[2] == 0 or subject_roi[3] == 0:
    raise RuntimeError("Area tubuh belum dipilih!")

height_est, _, subject_distance = measure_size(
    subject_roi
)

# ==========================================
# 9. MEMILIH AREA OBJEK
# ==========================================

print("\nPilih area objek yang dipegang.")

object_roi = cv2.selectROI(
    "Pilih Objek", rect_l,
    showCrosshair=True, fromCenter=False
)

cv2.destroyWindow("Pilih Objek")

if object_roi[2] == 0 or object_roi[3] == 0:
    raise RuntimeError("Area objek belum dipilih!")

object_length, object_width, object_distance = (
    measure_size(object_roi)
)

# ==========================================
# 10. MENGHITUNG ERROR
# ==========================================

def calculate_error(estimated, manual):
    if estimated is None or estimated <= 0:
        return None

    return abs(estimated - manual) / manual * 100


height_error = calculate_error(
    height_est, MANUAL_HEIGHT
)

length_error = calculate_error(
    object_length, MANUAL_LENGTH
)

width_error = calculate_error(
    object_width, MANUAL_WIDTH
)

# ==========================================
# 11. MENAMPILKAN HASIL
# ==========================================

result = rect_l.copy()

x, y, w, h = map(int, subject_roi)
cv2.rectangle(
    result, (x, y), (x+w, y+h),
    (0, 255, 0), 2
)

x, y, w, h = map(int, object_roi)
cv2.rectangle(
    result, (x, y), (x+w, y+h),
    (255, 0, 0), 2
)

print("\n====================================")
print("       HASIL PENGUKURAN STEREO")
print("====================================")

print(f"Tinggi manual : {MANUAL_HEIGHT:.2f} cm")
print(f"Tinggi stereo : {height_est:.2f} cm")
print(f"Error tinggi  : {height_error:.2f}%")

print("\nJarak kamera ke subjek:")
print(f"Estimasi stereo: {subject_distance:.2f} cm")
print("Catatan manual: sekitar 6 langkah")

print("\nPanjang objek:")
print(f"Manual : {MANUAL_LENGTH:.2f} cm")
print(f"Stereo : {object_length:.2f} cm")
print(f"Error  : {length_error:.2f}%")

print("\nLebar objek:")
print(f"Manual : {MANUAL_WIDTH:.2f} cm")
print(f"Stereo : {object_width:.2f} cm")
print(f"Error  : {width_error:.2f}%")

# ==========================================
# 12. MENYIMPAN HASIL
# ==========================================

cv2.imwrite(
    str(RESULT_DIR / "measurement_result.jpg"),
    result
)

cv2.imwrite(
    str(RESULT_DIR / "disparity_result.jpg"),
    cv2.applyColorMap(
        cv2.normalize(
            disparity, None, 0, 255,
            cv2.NORM_MINMAX
        ).astype(np.uint8),
        cv2.COLORMAP_JET
    )
)

print("\nGambar hasil disimpan di:")
print(RESULT_DIR)

cv2.imshow("Hasil Pengukuran", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
