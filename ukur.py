import cv2
import numpy as np
import os
import csv
from datetime import datetime

# ============================================================
# STEREO CAMERA MEASUREMENT
# RAW CAMERA + RECTIFICATION + DISPARITY + MEASUREMENT
# Layout: Kamera di atas, Colorized Depth Map di bawah (2 Frame)
# ============================================================

# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LEFT_CAM_ID = 1
RIGHT_CAM_ID = 2

CALIBRATION_FILE = os.path.join(BASE_DIR, "stereo_calibration.npz")

OUTPUT_DIR = os.path.join(BASE_DIR, "hasil_pengukuran")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FPS = 20

# Hanya gunakan mm jika calibration.py menggunakan
# ukuran kotak chessboard dalam milimeter.
CALIBRATION_UNIT = "mm"

# Skala tampilan jendela saja (video tetap resolusi penuh)
DISPLAY_SCALE = 0.65

# ============================================================
# 2. LOAD CALIBRATION
# ============================================================

print("\n======================================")
print("STEREO CAMERA MEASUREMENT")
print("======================================")

if not os.path.isfile(CALIBRATION_FILE):
    raise FileNotFoundError(
        "File stereo_calibration.npz tidak ditemukan:\n" + CALIBRATION_FILE
    )

calib = np.load(CALIBRATION_FILE)

print("\nParameter kalibrasi:")
print(calib.files)

required = ["mapLx", "mapLy", "mapRx", "mapRy", "P1", "P2", "T"]

for key in required:
    if key not in calib:
        raise KeyError(f"Parameter {key} tidak tersedia dalam file kalibrasi.")

mapLx = calib["mapLx"]
mapLy = calib["mapLy"]
mapRx = calib["mapRx"]
mapRy = calib["mapRy"]

P1 = calib["P1"]
P2 = calib["P2"]
T = calib["T"]

fx = float(P1[0, 0])
baseline = float(np.linalg.norm(T))

if fx <= 0 or baseline <= 0:
    raise ValueError("Parameter kalibrasi tidak valid.")

FRAME_HEIGHT, FRAME_WIDTH = mapLx.shape[:2]

print("\nResolusi kalibrasi:")
print(FRAME_WIDTH, "x", FRAME_HEIGHT)
print("Focal length:", fx)
print("Baseline:", baseline, CALIBRATION_UNIT)

# ============================================================
# 3. FUNGSI MEMBUKA KAMERA
# ============================================================


def open_camera(camera_id):
    print(f"\nMembuka kamera ID {camera_id}...")

    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Kamera ID {camera_id} gagal dibuka.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    for _ in range(15):
        cap.grab()

    print("Kamera", camera_id, "berhasil dibuka.")
    return cap


cap_left = open_camera(LEFT_CAM_ID)

try:
    cap_right = open_camera(RIGHT_CAM_ID)
except Exception:
    cap_left.release()
    raise

# ============================================================
# 4. MEMBACA FRAME KAMERA
# ============================================================


def read_camera(cap, camera_name):
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Gagal membaca:", camera_name)
        return None

    if frame.ndim != 3:
        print("Format frame tidak sesuai:", camera_name)
        return None

    return frame


# ============================================================
# 5. CEK KUALITAS GAMBAR
# ============================================================


def image_is_valid(image):
    if image is None or image.size == 0:
        return False

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) > 1.0


# ============================================================
# 6. RECTIFICATION
# ============================================================


def rectify(left, right):
    if left.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
        raise ValueError(
            "Resolusi kamera kiri tidak sesuai kalibrasi. "
            f"Frame: {left.shape[1]}x{left.shape[0]}, "
            f"kalibrasi: {FRAME_WIDTH}x{FRAME_HEIGHT}."
        )

    if right.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
        raise ValueError(
            "Resolusi kamera kanan tidak sesuai kalibrasi. "
            f"Frame: {right.shape[1]}x{right.shape[0]}, "
            f"kalibrasi: {FRAME_WIDTH}x{FRAME_HEIGHT}."
        )

    left_rect = cv2.remap(
        left, mapLx, mapLy, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )

    right_rect = cv2.remap(
        right, mapRx, mapRy, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )

    return left_rect, right_rect


def draw_epipolar_lines(left_rect, right_rect, step=40):
    pair = np.hstack([left_rect.copy(), right_rect.copy()])
    h = pair.shape[0]
    for y in range(step, h, step):
        cv2.line(pair, (0, y), (pair.shape[1], y), (0, 255, 255), 1)
    return pair


# ============================================================
# 7. STEREO DISPARITY + COLORIZED DEPTH MAP
# ============================================================

stereo = cv2.StereoBM_create(numDisparities=128, blockSize=15)

stereo.setPreFilterType(cv2.STEREO_BM_PREFILTER_XSOBEL)
stereo.setPreFilterSize(9)
stereo.setPreFilterCap(31)
stereo.setTextureThreshold(10)
stereo.setUniquenessRatio(10)
stereo.setSpeckleWindowSize(100)
stereo.setSpeckleRange(16)


def calculate_disparity(left, right):
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    raw = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0

    valid = np.isfinite(raw) & (raw > 1)

    display = np.zeros(raw.shape, dtype=np.uint8)

    if np.any(valid):
        values = raw[valid]
        low = np.percentile(values, 5)
        high = np.percentile(values, 95)

        if high > low:
            normalized = np.clip((raw - low) / (high - low), 0, 1)
            display[valid] = (normalized[valid] * 255).astype(np.uint8)

    # Dekat = merah, jauh = biru
    color = cv2.applyColorMap(display, cv2.COLORMAP_JET)

    # Area tidak valid: gambar asli digelapkan + nuansa ungu
    dark = (left.astype(np.float32) * 0.35).astype(np.uint8)
    dark[:, :, 0] = np.clip(dark[:, :, 0] + 60, 0, 255)  # B
    dark[:, :, 2] = np.clip(dark[:, :, 2] + 25, 0, 255)  # R

    color[~valid] = dark[~valid]

    return raw, color


# ============================================================
# 8. ROI SELECTION (KOORDINAT DI FRAME ATAS / KAMERA)
# ============================================================

person_roi = None
object_roi = None

drawing = False
start_point = None
current_point = None

selection_mode = "person"


def mouse_callback(event, x, y, flags, param):
    global drawing, start_point, current_point
    global person_roi, object_roi

    y_clamped = min(max(0, y), FRAME_HEIGHT - 1)
    x_clamped = min(max(0, x), FRAME_WIDTH - 1)

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x_clamped, y_clamped)
        current_point = (x_clamped, y_clamped)

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        current_point = (x_clamped, y_clamped)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        current_point = (x_clamped, y_clamped)

        x1 = min(start_point[0], x_clamped)
        y1 = min(start_point[1], y_clamped)
        x2 = max(start_point[0], x_clamped)
        y2 = max(start_point[1], y_clamped)

        if x2 - x1 > 10 and y2 - y1 > 10:
            roi = (x1, y1, x2 - x1, y2 - y1)
            if selection_mode == "person":
                person_roi = roi
            else:
                object_roi = roi


# ============================================================
# 9. PENGUKURAN
# ============================================================


def measure(disparity, roi):
    if roi is None:
        return None

    x, y, w, h = roi

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(disparity.shape[1], x + w)
    y2 = min(disparity.shape[0], y + h)

    area = disparity[y1:y2, x1:x2]

    if area.size == 0:
        return None

    valid = area[np.isfinite(area) & (area > 1)]

    if len(valid) < 20:
        return None

    median_disp = float(np.median(valid))

    distance = (fx * baseline) / median_disp
    width = (w * distance) / fx
    height = (h * distance) / fx

    return {
        "width": width,
        "height": height,
        "distance": distance,
        "disparity": median_disp
    }


# ============================================================
# 10. KONVERSI SATUAN
# ============================================================


def convert_cm(value):
    if CALIBRATION_UNIT.lower() == "mm":
        return value / 10.0
    return value


# ============================================================
# 11. DRAW MEASUREMENT
# ============================================================


def draw_result(frame, roi, result, label, color):
    if roi is None:
        return

    x, y, w, h = roi

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    cv2.putText(
        frame, label, (x, max(20, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
    )

    if result is None:
        cv2.putText(
            frame, "Disparity tidak valid",
            (x, min(FRAME_HEIGHT - 10, y + h + 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
        )
        return

    width_cm = convert_cm(result["width"])
    height_cm = convert_cm(result["height"])
    distance_cm = convert_cm(result["distance"])

    texts = [
        f"Lebar: {width_cm:.1f} cm",
        f"Tinggi: {height_cm:.1f} cm",
        f"Jarak: {distance_cm:.1f} cm"
    ]

    base_y = min(FRAME_HEIGHT - 55, y + h + 20)

    for i, text in enumerate(texts):
        cv2.putText(
            frame, text, (x, base_y + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )


# ============================================================
# 11b. HEADER PANEL DEPTH MAP, 2-FRAME LAYOUT & RECORDING HELPERS
# ============================================================


def make_header(width, text="Colorized Depth Map", height=24):
    header = np.full((height, width, 3), (45, 45, 45), dtype=np.uint8)

    cv2.putText(
        header, text, (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        (255, 255, 255), 1, cv2.LINE_AA
    )

    return header


def build_two_frame_view(top_frame, bottom_frame):
    """Menggabungkan 2 frame secara vertikal: atas (kamera) & bawah (depth map)."""
    if top_frame.shape[1] != bottom_frame.shape[1]:
        bottom_frame = cv2.resize(
            bottom_frame, (top_frame.shape[1], top_frame.shape[0])
        )
    header = make_header(top_frame.shape[1], "Colorized Depth Map")
    return np.vstack([top_frame, header, bottom_frame])


def draw_rec_badge(frame):
    """Menggambar indikator REC yang jelas di pojok kanan atas."""
    h, w = frame.shape[:2]
    box_w = 150
    box_h = 44
    x1 = max(10, w - box_w - 12)
    y1 = 12
    x2 = min(w - 12, x1 + box_w)
    y2 = min(h - 12, y1 + box_h)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.circle(frame, (x2 - 24, y1 + box_h // 2), 10, (0, 0, 255), -1)
    cv2.putText(
        frame, "REC", (x1 + 16, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2, cv2.LINE_AA
    )


def create_video_writer(base_dir_path, timestamp_str, fps, frame_size):
    """Mencoba membuat VideoWriter dengan beberapa opsi codec/ekstensi."""
    candidates = [
        ("mp4v", ".mp4"),
        ("XVID", ".avi"),
        ("MJPG", ".avi"),
    ]
    w, h = int(frame_size[0]), int(frame_size[1])

    for codec, ext in candidates:
        out_path = os.path.join(base_dir_path, f"stereo_video_{timestamp_str}{ext}")
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(out_path, fourcc, float(fps), (w, h))
        if writer.isOpened():
            print(f"VideoWriter aktif ({codec}): {out_path}")
            return writer, out_path
        writer.release()

    return None, None


# ============================================================
# 12. TES KAMERA DAN RECTIFICATION
# ============================================================

print("\nMenguji tampilan kamera dan rectification...")
print("Tekan ENTER atau SPASI untuk lanjut ke pemilihan ROI, atau Q untuk keluar.")

rect_win = "RAW + RECTIFICATION TEST"
cv2.namedWindow(rect_win)

rectification_ok = False

while True:
    left = read_camera(cap_left, "Kamera kiri")
    right = read_camera(cap_right, "Kamera kanan")

    if left is None or right is None:
        if (cv2.waitKey(10) & 0xFF) == ord("q"):
            break
        continue

    if (
        left.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH)
        or right.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH)
    ):
        print(
            f"RESOLUSI SALAH - "
            f"L: {left.shape[1]}x{left.shape[0]}, "
            f"R: {right.shape[1]}x{right.shape[0]}"
        )
        if (cv2.waitKey(10) & 0xFF) == ord("q"):
            break
        continue

    raw_pair = np.hstack([left, right])
    cv2.putText(
        raw_pair, "RAW LEFT | RAW RIGHT", (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )

    left_rect, right_rect = rectify(left, right)
    valid_rect = image_is_valid(left_rect) and image_is_valid(right_rect)
    rect_pair = draw_epipolar_lines(left_rect, right_rect)

    status_text = (
        "RECTIFICATION AKTIF (ENTER/SPASI = Lanjut)"
        if valid_rect
        else "RECTIFICATION PERLU DIPERIKSA"
    )
    status_color = (0, 255, 0) if valid_rect else (0, 0, 255)

    cv2.putText(
        rect_pair, status_text, (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2
    )

    test_combined = np.vstack([
        raw_pair,
        make_header(raw_pair.shape[1], "RECTIFIED LEFT | RECTIFIED RIGHT"),
        rect_pair
    ])

    cv2.imshow(
        rect_win,
        cv2.resize(test_combined, None, fx=DISPLAY_SCALE * 0.8, fy=DISPLAY_SCALE * 0.8)
    )

    key = cv2.waitKey(1) & 0xFF

    if key in (10, 13, 32) and valid_rect:
        rectification_ok = True
        break

    if key == ord("q"):
        break

cv2.destroyAllWindows()

if not rectification_ok:
    cap_left.release()
    cap_right.release()
    raise RuntimeError(
        "Rectification belum menghasilkan gambar yang valid atau proses dihentikan. "
        "Periksa resolusi kamera dan file stereo_calibration.npz."
    )

print("Kamera dan rectification berhasil.")

# ============================================================
# 13. PILIH AREA ORANG DAN OBJEK (TAMPILAN 2 FRAME)
# ============================================================

selection_window = "PILIH AREA PENGUKURAN"

cv2.namedWindow(selection_window)
cv2.setMouseCallback(selection_window, mouse_callback)

print("\nPETUNJUK:")
print("Drag area orang pada frame kamera atas lalu tekan ENTER.")
print("Drag area objek pada frame kamera atas lalu tekan ENTER.")
print("Q untuk keluar.")

try:
    while True:
        retL, frameL = cap_left.read()
        retR, frameR = cap_right.read()

        if not retL or not retR:
            raise RuntimeError("Kamera gagal membaca frame.")

        rectL, rectR = rectify(frameL, frameR)
        _, disp_color_preview = calculate_disparity(rectL, rectR)

        top_preview = rectL.copy()

        if person_roi is not None:
            x, y, w, h = person_roi
            cv2.rectangle(top_preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                top_preview, "ORANG", (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

        if object_roi is not None:
            x, y, w, h = object_roi
            cv2.rectangle(top_preview, (x, y), (x + w, y + h), (255, 150, 0), 2)
            cv2.putText(
                top_preview, "OBJEK", (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 150, 0), 2
            )

        if drawing and start_point and current_point:
            cv2.rectangle(
                top_preview, start_point, current_point, (0, 255, 255), 2
            )

        instruction = (
            "PILIH AREA ORANG (Tekan ENTER)"
            if selection_mode == "person"
            else "PILIH AREA OBJEK (Tekan ENTER)"
        )

        cv2.putText(
            top_preview, instruction, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )

        two_frame_selection = build_two_frame_view(top_preview, disp_color_preview)

        cv2.imshow(
            selection_window,
            cv2.resize(two_frame_selection, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        )

        key = cv2.waitKey(1) & 0xFF

        if key in (10, 13):
            if selection_mode == "person" and person_roi is not None:
                selection_mode = "object"
                print("Area orang tersimpan.")
            elif selection_mode == "object" and object_roi is not None:
                print("Area objek tersimpan.")
                break

        elif key == ord("q"):
            raise RuntimeError("Pemilihan area dibatalkan.")

finally:
    cv2.destroyAllWindows()

# ============================================================
# 14. RECORDING SETUP
# ============================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_path = os.path.join(OUTPUT_DIR, f"stereo_data_{timestamp}.csv")
video_path = None

recording = False

video_writer = None
csv_file = None
csv_writer = None

# ============================================================
# 15. MAIN LOOP (2 FRAME: KAMERA ATAS + DEPTH MAP BAWAH)
# ============================================================

window_name = "STEREO MEASUREMENT + DEPTH MAP"

print("\nPROGRAM SIAP (Klik jendela kamera lalu tekan tombol)")
print("R = RECORD")
print("T = STOP RECORD")
print("Q = EXIT")

try:
    while True:
        retL, frameL = cap_left.read()
        retR, frameR = cap_right.read()

        if not retL or not retR:
            print("Frame kamera gagal dibaca.")
            break

        # RECTIFICATION
        rectL, rectR = rectify(frameL, frameR)

        # DISPARITY + COLORIZED DEPTH MAP
        disparity, disparity_color = calculate_disparity(rectL, rectR)

        # MEASUREMENT
        person_result = measure(disparity, person_roi)
        object_result = measure(disparity, object_roi)

        # FRAME 1 (ATAS): kamera hasil rectification + hasil pengukuran
        display_top = rectL.copy()

        draw_result(
            display_top, person_roi, person_result,
            "ORANG", (0, 255, 0)
        )

        draw_result(
            display_top, object_roi, object_result,
            "OBJEK", (255, 150, 0)
        )

        # FRAME 2 (BAWAH): colorized depth map + SUSUN 2 FRAME VERTIKAL
        combined = build_two_frame_view(display_top, disparity_color)

        # RECORDING STATUS
        if recording:
            draw_rec_badge(combined)

        # TAMPILAN
        cv2.imshow(
            window_name,
            cv2.resize(combined, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        )

        # SAVE VIDEO AND CSV
        if recording:
            if video_writer is not None:
                video_writer.write(combined)

            if csv_writer is not None:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
                csv_writer.writerow([
                    now,
                    person_result["width"] if person_result else "",
                    person_result["height"] if person_result else "",
                    person_result["distance"] if person_result else "",
                    object_result["width"] if object_result else "",
                    object_result["height"] if object_result else "",
                    object_result["distance"] if object_result else "",
                    object_result["disparity"] if object_result else ""
                ])

        key = cv2.waitKey(1) & 0xFF

        # START RECORD (r atau R)
        if key in (ord("r"), ord("R")) and not recording:
            video_writer, video_path = create_video_writer(
                OUTPUT_DIR, timestamp, FPS, (combined.shape[1], combined.shape[0])
            )

            if video_writer is None:
                print("Gagal membuat video (semua codec gagal).")
                continue

            csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)

            csv_writer.writerow([
                "Waktu",
                "Lebar Orang",
                "Tinggi Orang",
                "Jarak Orang",
                "Lebar Objek",
                "Tinggi Objek",
                "Jarak Objek",
                "Disparity Objek"
            ])

            recording = True
            print("\nRECORDING DIMULAI")

        # STOP RECORD (t atau T)
        elif key in (ord("t"), ord("T")) and recording:
            recording = False

            if video_writer is not None:
                video_writer.release()
                video_writer = None

            if csv_file is not None:
                csv_file.close()
                csv_file = None
                csv_writer = None

            print("\nRECORDING SELESAI")
            print("Video:", video_path)
            print("CSV:", csv_path)

        # EXIT (q atau Q)
        elif key in (ord("q"), ord("Q")):
            break

finally:
    if video_writer is not None:
        video_writer.release()

    if csv_file is not None:
        csv_file.close()

    cap_left.release()
    cap_right.release()

    cv2.destroyAllWindows()

print("\nPROGRAM SELESAI")