
import cv2
import numpy as np
from pathlib import Path
from time import perf_counter

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = BASE_DIR / "videos"
CALIBRATION_FILE = BASE_DIR / "calibration" / "stereo_calibration.yml"

RESULT_DIR = BASE_DIR / "results" / "stereo_video"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

WIDTH = 640
HEIGHT = 480

# ==========================================
# 2. MENCARI PASANGAN VIDEO TERBARU
# ==========================================

left_files = list(VIDEO_DIR.glob("video_left_*.mp4"))
right_files = list(VIDEO_DIR.glob("video_right_*.mp4"))

if not left_files or not right_files:
    raise FileNotFoundError(
        "Video kiri atau kanan tidak ditemukan di folder videos!"
    )

left_by_time = {
    p.stem.replace("video_left_", ""): p for p in left_files
}
right_by_time = {
    p.stem.replace("video_right_", ""): p for p in right_files
}

common_times = sorted(set(left_by_time) & set(right_by_time))

if not common_times:
    raise FileNotFoundError(
        "Tidak ditemukan pasangan video dengan timestamp yang sama!"
    )

timestamp = common_times[-1]
left_path = left_by_time[timestamp]
right_path = right_by_time[timestamp]

print("Video kiri :", left_path.name)
print("Video kanan:", right_path.name)

# ==========================================
# 3. MEMBACA PARAMETER KALIBRASI
# ==========================================

fs = cv2.FileStorage(
    str(CALIBRATION_FILE), cv2.FILE_STORAGE_READ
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

if any(x is None for x in [
    mtx_left, dist_left, mtx_right, dist_right,
    R1, R2, P1, P2, T
]):
    raise RuntimeError("Parameter kalibrasi tidak lengkap!")

baseline = float(np.linalg.norm(T))
focal_length = float(P1[0, 0])

print("\nKalibrasi berhasil dibaca.")
print("Focal length:", focal_length, "pixel")
print("Baseline:", baseline, "cm")

# ==========================================
# 4. MEMBUAT PETA RECTIFICATION
# ==========================================

size = (WIDTH, HEIGHT)

map_left_x, map_left_y = cv2.initUndistortRectifyMap(
    mtx_left, dist_left, R1, P1,
    size, cv2.CV_32FC1
)

map_right_x, map_right_y = cv2.initUndistortRectifyMap(
    mtx_right, dist_right, R2, P2,
    size, cv2.CV_32FC1
)

# ==========================================
# 5. MEMBUKA VIDEO
# ==========================================

cap_left = cv2.VideoCapture(str(left_path))
cap_right = cv2.VideoCapture(str(right_path))

if not cap_left.isOpened() or not cap_right.isOpened():
    raise RuntimeError("Video kiri atau kanan gagal dibuka!")

# ==========================================
# 6. KONFIGURASI STEREO MATCHING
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
# 7. MENYIAPKAN VIDEO HASIL
# ==========================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

output_path = RESULT_DIR / "stereo_processed.mp4"
disparity_path = RESULT_DIR / "disparity_map.mp4"

writer = cv2.VideoWriter(
    str(output_path), fourcc, 30, (WIDTH * 3, HEIGHT)
)

disparity_writer = cv2.VideoWriter(
    str(disparity_path), fourcc, 30, (WIDTH, HEIGHT)
)

if not writer.isOpened() or not disparity_writer.isOpened():
    raise RuntimeError("Gagal membuat file video hasil!")

# ==========================================
# 8. PEMROSESAN VIDEO
# ==========================================

frame_count = 0
fps_values = []

print("\nPemrosesan video dimulai...")
print("Tekan Q pada jendela video untuk menghentikan.")

try:
    while True:
        start_time = perf_counter()

        ret_l, frame_l = cap_left.read()
        ret_r, frame_r = cap_right.read()

        if not ret_l or not ret_r:
            break

        frame_l = cv2.resize(frame_l, size)
        frame_r = cv2.resize(frame_r, size)

        # Rectification
        rect_l = cv2.remap(
            frame_l, map_left_x, map_left_y,
            cv2.INTER_LINEAR
        )

        rect_r = cv2.remap(
            frame_r, map_right_x, map_right_y,
            cv2.INTER_LINEAR
        )

        # Grayscale
        gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

        # Disparity
        disparity = stereo.compute(gray_l, gray_r).astype(
            np.float32
        ) / 16.0

        valid = disparity > 0

        # Estimasi kedalaman dalam cm
        depth = np.zeros_like(disparity)

        depth[valid] = (
            focal_length * baseline / disparity[valid]
        )

        if np.any(valid):
            median_depth = float(np.median(depth[valid]))
            depth_text = f"Median depth: {median_depth:.2f} cm"
        else:
            depth_text = "Depth: unavailable"

        # Visualisasi disparity
        disparity_display = np.zeros(
            (HEIGHT, WIDTH), dtype=np.uint8
        )

        if np.any(valid):
            values = disparity[valid]
            low = np.percentile(values, 5)
            high = np.percentile(values, 95)

            if high > low:
                disparity_display[valid] = np.clip(
                    (disparity[valid] - low)
                    * 255 / (high - low),
                    0, 255
                ).astype(np.uint8)

        disparity_color = cv2.applyColorMap(
            disparity_display, cv2.COLORMAP_JET
        )

        # FPS
        elapsed = perf_counter() - start_time
        current_fps = 1.0 / elapsed if elapsed > 0 else 0
        fps_values.append(current_fps)

        cv2.putText(
            rect_l, f"FPS: {current_fps:.2f}",
            (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.putText(
            rect_r, depth_text,
            (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 255, 0), 2
        )

        # Garis horizontal untuk pemeriksaan rectification
        for y in range(0, HEIGHT, 60):
            cv2.line(rect_l, (0, y), (WIDTH, y), (0, 255, 0), 1)
            cv2.line(rect_r, (0, y), (WIDTH, y), (0, 255, 0), 1)

        # Gabungkan tiga tampilan
        combined = cv2.hconcat([
            rect_l, rect_r, disparity_color
        ])

        writer.write(combined)
        disparity_writer.write(disparity_color)

        cv2.imshow("Stereo Video Processing", combined)

        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap_left.release()
    cap_right.release()
    writer.release()
    disparity_writer.release()
    cv2.destroyAllWindows()

# ==========================================
# 9. HASIL PEMROSESAN
# ==========================================

print("\n===================================")
print("       PEMROSESAN SELESAI")
print("===================================")
print("Jumlah frame:", frame_count)

if fps_values:
    print("Rata-rata FPS:", round(float(np.mean(fps_values)), 2))

print("Video hasil:", output_path)
print("Disparity:", disparity_path)
print("Folder hasil:", RESULT_DIR)
