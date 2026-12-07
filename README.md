
# Pengukuran Subjek dan Objek Menggunakan Stereo Camera

## Deskripsi Proyek

Proyek ini bertujuan untuk mengukur dimensi subjek dan objek menggunakan metode Stereo Camera serta membandingkan hasilnya dengan Single Camera.

Pengukuran yang dilakukan meliputi:
- Jarak kamera ke subjek.
- Tinggi subjek.
- Panjang objek.
- Lebar objek.
- Performa pemrosesan video berdasarkan FPS.


## Struktur Repository

```text
FP_PCV_STEREO_CAMERA/
├── calibration/
├── programs/
├── videos/
├── results/
├── README.md
└── requirements.txt
```

## Metodologi

### 1. Kalibrasi Stereo Camera
Kalibrasi dilakukan menggunakan pola chessboard untuk memperoleh parameter intrinsik dan ekstrinsik kamera.

### 2. Perekaman Video
Video direkam menggunakan dua kamera stereo, yaitu kamera kiri dan kanan.

### 3. Pemrosesan Stereo
Pemrosesan dilakukan melalui rectification dan disparity map untuk memperkirakan kedalaman objek.

### 4. Pengukuran Single Camera
Pengukuran dilakukan menggunakan objek referensi dengan panjang 28,5 cm sebagai dasar estimasi skala.

### 5. Perbandingan
Hasil pengukuran kedua metode dibandingkan dengan pengukuran manual.

## Hasil Pengukuran

Pengukuran manual:
- Tinggi badan: 160 cm
- Panjang objek: 28,5 cm
- Lebar objek: 7,6 cm
- Jarak kamera: sekitar 6 langkah

| Parameter | Manual | Stereo Camera | Single Camera |
|---|---:|---:|---:|
| Tinggi badan (cm) | 160 | 94,49 | 129,67 |
| Error tinggi (%) | - | 40,95 | 18,95 |
| Panjang objek (cm) | 28,50 | 24,10 | 29,92 |
| Error panjang (%) | - | 15,43 | 5,00 |
| Lebar objek (cm) | 7,60 | 18,02 | 13,30 |
| Error lebar (%) | - | 137,08 | 75,00 |
| FPS | - | 22,57 | Tidak diukur |

Estimasi jarak stereo camera adalah 129,52 cm. Nilai ini belum dapat dibandingkan secara numerik dengan pengukuran manual karena jarak manual hanya dicatat sekitar 6 langkah.

## Analisis

Berdasarkan hasil pengujian, Single Camera menghasilkan error lebih kecil dibandingkan Stereo Camera pada ketiga parameter dimensi yang diukur.

Stereo Camera memperoleh rata-rata FPS pemrosesan sebesar 22,57 FPS dengan jumlah 521 frame.

Perbedaan hasil pengukuran dapat dipengaruhi oleh perspektif kamera, pemilihan area pengukuran (ROI), kalibrasi, serta metode estimasi skala dan kedalaman.

## Kesimpulan

Pengujian berhasil dilakukan menggunakan Stereo Camera dan Single Camera. Kedua metode menghasilkan estimasi dimensi subjek dan objek dengan tingkat kesalahan yang berbeda. Pada pengujian ini, Single Camera menghasilkan nilai yang lebih mendekati pengukuran manual untuk tinggi badan, panjang objek, dan lebar objek.

## Cara Menjalankan Program

Instal dependensi:

```bash
pip install -r requirements.txt
```

Jalankan program sesuai kebutuhan:

```bash
python programs/03_calibrate_stereo.py
python programs/11_process_stereo_video.py
python programs/08_measurement.py
python programs/12_single_camera.py
```
