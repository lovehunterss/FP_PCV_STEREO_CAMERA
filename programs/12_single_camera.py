
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = BASE_DIR / "videos"
RESULT_DIR = BASE_DIR / "results" / "single_camera"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CAMERA_INDEX = 0

MANUAL_HEIGHT = 160.0
MANUAL_LENGTH = 28.5
MANUAL_WIDTH = 7.6

REFERENCE_LENGTH = 28.5

WIDTH = 640
HEIGHT = 480

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
video_path = VIDEO_DIR / f"single_camera_{timestamp}.mp4"

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Kamera depan gagal dibuka!")

print("Kamera tunggal berhasil dibuka.")
print("Tekan R untuk mulai merekam.")
print("Tekan S untuk menghentikan rekaman.")
print("Tekan Q untuk keluar.")

recording = False
writer = None

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca kamera.")
        break

    frame = cv2.resize(frame, (WIDTH, HEIGHT))
    display = frame.copy()

    status = "RECORDING" if recording else "READY"
    color = (0, 0, 255) if recording else (0, 255, 0)

    cv2.putText(
        display, status, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
    )

    cv2.imshow("Single Camera", display)

    if recording:
        writer.write(frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r") and not recording:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(video_path), fourcc, 30, (WIDTH, HEIGHT)
        )

        if not writer.isOpened():
            raise RuntimeError("Gagal membuat video!")

        recording = True
        print("Perekaman dimulai.")

    elif key == ord("s") and recording:
        recording = False
        writer.release()
        writer = None
        print("Perekaman dihentikan.")

    elif key == ord("q"):
        break

if writer is not None:
    writer.release()

cap.release()
cv2.destroyAllWindows()

if not video_path.exists():
    raise RuntimeError("Video belum berhasil direkam!")

print("\nVideo berhasil disimpan:")
print(video_path)

video = cv2.VideoCapture(str(video_path))

if not video.isOpened():
    raise RuntimeError("Video gagal dibuka!")

total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
fps = video.get(cv2.CAP_PROP_FPS)

if total_frames == 0:
    video.release()
    raise RuntimeError("Video tidak memiliki frame!")

if fps <= 0:
    fps = 30

delay = max(1, int(1000 / fps))

print("\nPilih frame terbaik dari video.")
print("SPACE : Pause / Play")
print("LEFT  : Mundur satu frame")
print("RIGHT : Maju satu frame")
print("ENTER : Pilih frame")
print("Q     : Keluar")

frame_index = 0
measurement_frame = None
paused = False

while True:
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = video.read()

    if not ret:
        frame_index = 0
        continue

    display = frame.copy()

    status = "PAUSED" if paused else "PLAYING"

    cv2.putText(
        display,
        f"Frame: {frame_index + 1}/{total_frames}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.putText(
        display,
        status,
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 0, 255), 2
    )

    cv2.putText(
        display,
        "SPACE: Pause/Play | ENTER: Select | Q: Cancel",
        (15, 460),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (0, 255, 255), 1
    )

    cv2.imshow("Choose Measurement Frame", display)

    key = cv2.waitKey(0 if paused else delay) & 0xFF

    if key == ord(" "):
        paused = not paused

    elif key == 81 or key == 2:
        paused = True
        frame_index = max(0, frame_index - 1)

    elif key == 83 or key == 3:
        paused = True
        frame_index = min(total_frames - 1, frame_index + 1)

    elif key == 13:
        measurement_frame = frame.copy()
        break

    elif key == ord("q"):
        break

    if not paused:
        frame_index += 1

        if frame_index >= total_frames:
            frame_index = 0

video.release()
cv2.destroyAllWindows()

if measurement_frame is None:
    raise RuntimeError("Frame pengukuran belum dipilih!")

print("\nPilih objek referensi dengan panjang 28,5 cm.")

reference_roi = cv2.selectROI(
    "Pilih Objek Referensi",
    measurement_frame,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyWindow("Pilih Objek Referensi")

rx, ry, rw, rh = map(int, reference_roi)

if rw == 0 or rh == 0:
    raise RuntimeError("Objek referensi belum dipilih!")

reference_pixels = max(rw, rh)
scale = REFERENCE_LENGTH / reference_pixels

print("\nPilih seluruh tubuh dari kepala sampai kaki.")

body_roi = cv2.selectROI(
    "Pilih Tubuh",
    measurement_frame,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyWindow("Pilih Tubuh")

bx, by, bw, bh = map(int, body_roi)

if bw == 0 or bh == 0:
    raise RuntimeError("Area tubuh belum dipilih!")

estimated_height = bh * scale

print("\nPilih objek yang akan diukur.")

object_roi = cv2.selectROI(
    "Pilih Objek",
    measurement_frame,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyWindow("Pilih Objek")

ox, oy, ow, oh = map(int, object_roi)

if ow == 0 or oh == 0:
    raise RuntimeError("Area objek belum dipilih!")

estimated_length = max(ow, oh) * scale
estimated_width = min(ow, oh) * scale


def error_percentage(estimated, actual):
    return abs(estimated - actual) / actual * 100


height_error = error_percentage(
    estimated_height, MANUAL_HEIGHT
)

length_error = error_percentage(
    estimated_length, MANUAL_LENGTH
)

width_error = error_percentage(
    estimated_width, MANUAL_WIDTH
)

result = measurement_frame.copy()

cv2.rectangle(
    result, (rx, ry), (rx + rw, ry + rh),
    (255, 255, 0), 2
)

cv2.rectangle(
    result, (bx, by), (bx + bw, by + bh),
    (0, 255, 0), 2
)

cv2.rectangle(
    result, (ox, oy), (ox + ow, oy + oh),
    (255, 0, 0), 2
)

print("\n===================================")
print("       HASIL SINGLE CAMERA")
print("===================================")

print(f"Tinggi manual : {MANUAL_HEIGHT:.2f} cm")
print(f"Tinggi kamera : {estimated_height:.2f} cm")
print(f"Error tinggi  : {height_error:.2f}%")

print(f"\nPanjang manual: {MANUAL_LENGTH:.2f} cm")
print(f"Panjang kamera: {estimated_length:.2f} cm")
print(f"Error panjang : {length_error:.2f}%")

print(f"\nLebar manual  : {MANUAL_WIDTH:.2f} cm")
print(f"Lebar kamera  : {estimated_width:.2f} cm")
print(f"Error lebar   : {width_error:.2f}%")

output_image = RESULT_DIR / "single_measurement.jpg"

cv2.imwrite(str(output_image), result)

print("\nGambar hasil disimpan:")
print(output_image)

cv2.imshow("Single Camera Measurement", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
