
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

LEFT_DIR = BASE_DIR / "calibration" / "left"
RIGHT_DIR = BASE_DIR / "calibration" / "right"

LEFT_DIR.mkdir(parents=True, exist_ok=True)
RIGHT_DIR.mkdir(parents=True, exist_ok=True)

LEFT_CAMERA = 2
RIGHT_CAMERA = 1

left_cap = cv2.VideoCapture(LEFT_CAMERA, cv2.CAP_DSHOW)
right_cap = cv2.VideoCapture(RIGHT_CAMERA, cv2.CAP_DSHOW)

for cap in [left_cap, right_cap]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not left_cap.isOpened() or not right_cap.isOpened():
    raise RuntimeError("Kamera kiri atau kanan gagal dibuka!")

count = len(list(LEFT_DIR.glob("*.jpg"))) + 1

print("Kamera kiri  : 2")
print("Kamera kanan : 1")
print("Tekan S untuk menyimpan pasangan foto.")
print("Tekan Q untuk keluar.")

while True:
    ret_l, frame_l = left_cap.read()
    ret_r, frame_r = right_cap.read()

    if not ret_l or not ret_r:
        print("Gagal membaca gambar kamera!")
        break

    combined = cv2.hconcat([frame_l, frame_r])

    cv2.putText(
        combined,
        "LEFT CAMERA",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 255, 0), 2
    )

    cv2.putText(
        combined,
        "RIGHT CAMERA",
        (650, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 255, 0), 2
    )

    cv2.imshow("Stereo Camera - Calibration", combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        filename = f"{count:02d}.jpg"

        cv2.imwrite(str(LEFT_DIR / filename), frame_l)
        cv2.imwrite(str(RIGHT_DIR / filename), frame_r)

        print("Pasangan tersimpan:", filename)
        count += 1

    elif key == ord("q"):
        break

left_cap.release()
right_cap.release()
cv2.destroyAllWindows()

print("Pengambilan foto selesai.")
