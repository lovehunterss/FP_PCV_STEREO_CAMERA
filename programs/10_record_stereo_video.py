
import cv2
from pathlib import Path
from datetime import datetime

# =====================================
# KONFIGURASI FOLDER DAN KAMERA
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = BASE_DIR / "videos"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

LEFT_CAMERA = 2
RIGHT_CAMERA = 1

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# =====================================
# MEMBUKA KAMERA
# =====================================

left_cap = cv2.VideoCapture(LEFT_CAMERA, cv2.CAP_DSHOW)
right_cap = cv2.VideoCapture(RIGHT_CAMERA, cv2.CAP_DSHOW)

for cap in (left_cap, right_cap):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

if not left_cap.isOpened() or not right_cap.isOpened():
    left_cap.release()
    right_cap.release()
    raise RuntimeError("Kamera kiri atau kanan gagal dibuka!")

# =====================================
# NAMA FILE VIDEO
# =====================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

left_path = VIDEO_DIR / f"video_left_{timestamp}.mp4"
right_path = VIDEO_DIR / f"video_right_{timestamp}.mp4"

writer_left = None
writer_right = None
recording = False

print("===================================")
print("       STEREO VIDEO RECORDING")
print("===================================")
print("Kamera kiri  :", LEFT_CAMERA)
print("Kamera kanan :", RIGHT_CAMERA)
print("Resolusi     :", FRAME_WIDTH, "x", FRAME_HEIGHT)
print("FPS          :", FPS)
print("-----------------------------------")
print("R = Mulai merekam")
print("S = Berhenti merekam")
print("Q = Keluar")
print("-----------------------------------")

# =====================================
# PROSES PEREKAMAN
# =====================================

try:
    while True:

        ret_l, frame_l = left_cap.read()
        ret_r, frame_r = right_cap.read()

        if not ret_l or not ret_r:
            print("Gagal membaca frame kamera!")
            break

        # Menampilkan status perekaman
        left_show = frame_l.copy()
        right_show = frame_r.copy()

        if recording:
            writer_left.write(frame_l)
            writer_right.write(frame_r)

            status = "RECORDING"
            color = (0, 0, 255)
        else:
            status = "READY"
            color = (0, 255, 0)

        cv2.putText(
            left_show, "LEFT - " + status,
            (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2
        )

        cv2.putText(
            right_show, "RIGHT - " + status,
            (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2
        )

        # Menggabungkan tampilan kamera
        combined = cv2.hconcat([left_show, right_show])

        cv2.imshow("Stereo Camera Recording", combined)

        key = cv2.waitKey(1) & 0xFF

        # MULAI MEREKAM
        if key == ord("r") and not recording:

            height, width = frame_l.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer_left = cv2.VideoWriter(
                str(left_path), fourcc, FPS, (width, height)
            )

            writer_right = cv2.VideoWriter(
                str(right_path), fourcc, FPS, (width, height)
            )

            if not writer_left.isOpened() or not writer_right.isOpened():
                print("Gagal membuat file video!")
                break

            recording = True
            print("\nPerekaman dimulai!")

        # BERHENTI MEREKAM
        elif key == ord("s") and recording:

            recording = False

            writer_left.release()
            writer_right.release()

            writer_left = None
            writer_right = None

            print("\nPerekaman selesai!")
            print("Video kiri :", left_path)
            print("Video kanan:", right_path)

        # KELUAR
        elif key == ord("q"):
            print("\nProgram dihentikan.")
            break

finally:
    if writer_left is not None:
        writer_left.release()

    if writer_right is not None:
        writer_right.release()

    left_cap.release()
    right_cap.release()

    cv2.destroyAllWindows()

    print("Kamera telah ditutup.")
