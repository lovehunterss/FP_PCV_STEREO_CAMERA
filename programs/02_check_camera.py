
import cv2

print("================================")
print("   PEMERIKSAAN KAMERA STEREO")
print("================================")

for camera_id in range(6):
    print(f"\nMemeriksa kamera {camera_id}...")

    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"[TIDAK TERDETEKSI] Kamera {camera_id}")
        cap.release()
        continue

    ret, frame = cap.read()

    if ret:
        height, width = frame.shape[:2]

        print(f"[TERDETEKSI] Kamera {camera_id}")
        print(f"Resolusi: {width} x {height}")

        cv2.imshow(f"Kamera {camera_id}", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"[GAGAL MEMBACA] Kamera {camera_id}")

    cap.release()

print("\nPemeriksaan kamera selesai.")
