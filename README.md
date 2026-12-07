# Project-2-PCV
PROYEK 2 - PENGUKURAN SUBJEK DAN OBJEK DENGAN STEREO CAMERA
Pengolahan Citra dan Video

Buatlah program yang mengukur ukuran sebenarnya dari subjek (orang di dalam video) dan objek yang dipegangnya, menggunakan video dari stereo camera yang sudah Anda kalibrasi sendiri.

KETENTUAN
1. Kamera: stereo camera yang disediakan di lab.
2. Kalibrasi dilakukan sendiri menggunakan chessboard. 
3. Video direkam sendiri: Anda berdiri di depan kamera sambil memegang satu objek pilihan Anda (bebas, asalkan ukuran aslinya bisa Anda ukur).
4. Program hanya menggunakan OpenCV (dan NumPy).
5. Input program berupa video, bukan foto.

YANG DIKERJAKAN
1. Kalibrasi
   Ambil gambar chessboard dari berbagai posisi dan sudut, lalu lakukan kalibrasi tiap kamera dan kalibrasi stereo.
2. Rectification
   Sejajarkan gambar kiri dan kanan memakai hasil kalibrasi. Tunjukkan bahwa titik yang sama berada pada baris yang sama di kedua gambar.
3. Disparity dan jarak
   Hitung disparity antara gambar kiri dan kanan, lalu ubah menjadi jarak subjek dan objek dari kamera.
4. Pengukuran
   Ukur dalam satuan sentimeter:
   - subjek: tinggi orang di video,
   - objek yang dipegang: panjang/lebar/dan tinggi (sejauh yang terlihat kamera).
5. Evaluasi
   Bandingkan hasil program dengan ukuran asli yang Anda ukur secara manual.

YANG DIKUMPULKAN
- Laporan dengan video rekaman README.md di repository github.
- Bentuk pengerjaan: individu
- Deadline pengumpulan link repo (dikumpulkan di ceits): 07 Desember 2026, 20:00 WIB

PERSIAPAN EAS
Materi EAS yang terkait proyek ini mencakup seluruh alurnya, dari kalibrasi sampai pengukuran:
1. Model kamera dan parameter intrinsik, ekstrinsik, serta distorsi lensa
2. Kalibrasi kamera dengan chessboard
3. Kalibrasi stereo dan baseline
4. Rectification
5. Disparity dan stereo matching
6. Hubungan disparity dengan jarak: Z = f x B / d
7. Mengubah ukuran dalam piksel menjadi ukuran sebenarnya
