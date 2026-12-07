
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

LEFT_DIR = BASE_DIR / "calibration" / "left"
RIGHT_DIR = BASE_DIR / "calibration" / "right"
OUTPUT_FILE = BASE_DIR / "calibration" / "stereo_calibration_own.yml"

# Jumlah sudut bagian dalam chessboard: 9 kolom x 6 baris
CHESSBOARD_SIZE = (9, 6)

# Ukuran satu kotak chessboard: 2,5 cm
SQUARE_SIZE = 2.5

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

objp = np.zeros(
    (CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHESSBOARD_SIZE[0],
    0:CHESSBOARD_SIZE[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE

objpoints = []
imgpoints_left = []
imgpoints_right = []

left_images = sorted(LEFT_DIR.glob("*"))
right_images = sorted(RIGHT_DIR.glob("*"))

if len(left_images) != len(right_images):
    raise ValueError("Jumlah foto kiri dan kanan tidak sama!")

if len(left_images) < 10:
    raise ValueError("Minimal diperlukan 10 pasang foto kalibrasi.")

image_size = None

for left_path, right_path in zip(left_images, right_images):

    img_left = cv2.imread(str(left_path))
    img_right = cv2.imread(str(right_path))

    if img_left is None or img_right is None:
        print("Foto gagal dibaca:", left_path.name)
        continue

    if img_left.shape != img_right.shape:
        print("Ukuran foto tidak sama:", left_path.name)
        continue

    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    ret_left, corners_left = cv2.findChessboardCorners(
        gray_left, CHESSBOARD_SIZE, None
    )

    ret_right, corners_right = cv2.findChessboardCorners(
        gray_right, CHESSBOARD_SIZE, None
    )

    if ret_left and ret_right:

        corners_left = cv2.cornerSubPix(
            gray_left, corners_left, (11, 11), (-1, -1), criteria
        )

        corners_right = cv2.cornerSubPix(
            gray_right, corners_right, (11, 11), (-1, -1), criteria
        )

        objpoints.append(objp)
        imgpoints_left.append(corners_left)
        imgpoints_right.append(corners_right)

        image_size = gray_left.shape[::-1]

        print("Berhasil:", left_path.name)

    else:
        print("Chessboard tidak terdeteksi:", left_path.name)

if len(objpoints) < 10:
    raise ValueError("Pasangan foto valid kurang dari 10.")

# Kalibrasi kamera kiri dan kanan
ret_l, mtx_l, dist_l, _, _ = cv2.calibrateCamera(
    objpoints, imgpoints_left, image_size, None, None
)

ret_r, mtx_r, dist_r, _, _ = cv2.calibrateCamera(
    objpoints, imgpoints_right, image_size, None, None
)

# Kalibrasi stereo
flags = cv2.CALIB_FIX_INTRINSIC

ret, mtx_l, dist_l, mtx_r, dist_r, R, T, E, F = (
    cv2.stereoCalibrate(
        objpoints,
        imgpoints_left,
        imgpoints_right,
        mtx_l,
        dist_l,
        mtx_r,
        dist_r,
        image_size,
        criteria=criteria,
        flags=flags
    )
)

# Stereo rectification
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    mtx_l,
    dist_l,
    mtx_r,
    dist_r,
    image_size,
    R,
    T,
    alpha=0
)

# Simpan hasil kalibrasi
fs = cv2.FileStorage(str(OUTPUT_FILE), cv2.FILE_STORAGE_WRITE)

fs.write("mtx_left", mtx_l)
fs.write("dist_left", dist_l)
fs.write("mtx_right", mtx_r)
fs.write("dist_right", dist_r)
fs.write("R", R)
fs.write("T", T)
fs.write("R1", R1)
fs.write("R2", R2)
fs.write("P1", P1)
fs.write("P2", P2)
fs.write("Q", Q)
fs.write("image_size", np.array(image_size))

fs.release()

print("\n================================")
print("KALIBRASI STEREO BERHASIL")
print("================================")
print("Jumlah pasangan foto:", len(objpoints))
print("Resolusi:", image_size)
print("RMS Stereo:", ret)
print("Baseline:", np.linalg.norm(T), "cm")
print("File tersimpan:", OUTPUT_FILE)
