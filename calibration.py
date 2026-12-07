
import cv2
import numpy as np
import os
import time

# ============================================================
# AUTO STEREO CALIBRATION + VIDEO RECORDING
# ============================================================

LEFT_CAMERA_ID = 1
RIGHT_CAMERA_ID = 2

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

CHECKERBOARD = (8, 6)
SQUARE_SIZE_MM = 25.0

TARGET_PAIRS = 15
CAPTURE_INTERVAL = 1.5
MIN_CORNER_CHANGE = 18.0

FPS = 20.0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CALIBRATION_FILE = os.path.join(
    BASE_DIR, "stereo_calibration.npz"
)

LEFT_VIDEO = os.path.join(
    BASE_DIR, "stereo_capture_left.mp4"
)

RIGHT_VIDEO = os.path.join(
    BASE_DIR, "stereo_capture_right.mp4"
)

RECTIFIED_VIDEO = os.path.join(
    BASE_DIR, "stereo_rectified.mp4"
)

SUBPIX_CRITERIA = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

FLAGS = (
    cv2.CALIB_CB_ADAPTIVE_THRESH +
    cv2.CALIB_CB_NORMALIZE_IMAGE
)


# ============================================================
# CAMERA
# ============================================================

def open_camera(camera_id):

    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera {camera_id} tidak dapat dibuka."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    for _ in range(8):
        cap.read()

    return cap


# ============================================================
# VIDEO WRITER
# ============================================================

def create_video_writer(filename, image_size):

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        filename,
        fourcc,
        FPS,
        image_size
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Gagal membuat video: {filename}"
        )

    return writer


# ============================================================
# CHESSBOARD DETECTION
# ============================================================

def find_chessboard(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    found, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        FLAGS
    )

    if found:

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            SUBPIX_CRITERIA
        )

    return found, corners


# ============================================================
# OBJECT POINTS
# ============================================================

def make_object_points():

    objp = np.zeros(
        (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
        np.float32
    )

    objp[:, :2] = np.mgrid[
        0:CHECKERBOARD[0],
        0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)

    objp *= SQUARE_SIZE_MM

    return objp


# ============================================================
# CHECK POSE CHANGE
# ============================================================

def check_pose_change(
    current_l,
    current_r,
    previous_l,
    previous_r
):

    if previous_l is None or previous_r is None:
        return True

    diff_l = np.mean(
        np.linalg.norm(
            current_l.reshape(-1, 2) -
            previous_l.reshape(-1, 2),
            axis=1
        )
    )

    diff_r = np.mean(
        np.linalg.norm(
            current_r.reshape(-1, 2) -
            previous_r.reshape(-1, 2),
            axis=1
        )
    )

    return (
        (diff_l + diff_r) / 2.0
        >= MIN_CORNER_CHANGE
    )


# ============================================================
# STEREO CALIBRATION
# ============================================================

def calibrate_stereo(
    object_points,
    image_points_left,
    image_points_right,
    image_size
):

    print("\nMemulai kalibrasi kamera kiri...")

    rms_left, K1, D1, _, _ = cv2.calibrateCamera(
        object_points,
        image_points_left,
        image_size,
        None,
        None
    )

    print("Memulai kalibrasi kamera kanan...")

    rms_right, K2, D2, _, _ = cv2.calibrateCamera(
        object_points,
        image_points_right,
        image_size,
        None,
        None
    )

    print("Memulai stereo calibration...")

    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-5
    )

    (
        rms_stereo,
        K1,
        D1,
        K2,
        D2,
        R,
        T,
        E,
        F
    ) = cv2.stereoCalibrate(
        object_points,
        image_points_left,
        image_points_right,
        K1,
        D1,
        K2,
        D2,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC
    )

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1,
        D1,
        K2,
        D2,
        image_size,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0
    )

    mapLx, mapLy = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1,
        image_size,
        cv2.CV_32FC1
    )

    mapRx, mapRy = cv2.initUndistortRectifyMap(
        K2, D2, R2, P2,
        image_size,
        cv2.CV_32FC1
    )

    baseline_mm = float(np.linalg.norm(T))

    np.savez(
        CALIBRATION_FILE,
        mapLx=mapLx,
        mapLy=mapLy,
        mapRx=mapRx,
        mapRy=mapRy,
        P1=P1,
        P2=P2,
        T=T,
        R=R,
        E=E,
        F=F,
        Q=Q,
        R1=R1,
        R2=R2,
        camera_matrix_left=K1,
        dist_left=D1,
        camera_matrix_right=K2,
        dist_right=D2,
        image_size=np.array(image_size),
        square_size_mm=np.array(SQUARE_SIZE_MM),
        baseline_mm=np.array(baseline_mm),
        rms_left=np.array(rms_left),
        rms_right=np.array(rms_right),
        rms_stereo=np.array(rms_stereo)
    )

    print("\n========== HASIL KALIBRASI ==========")
    print(f"RMS kiri   : {rms_left:.4f}")
    print(f"RMS kanan  : {rms_right:.4f}")
    print(f"RMS stereo : {rms_stereo:.4f}")
    print(f"Baseline   : {baseline_mm:.2f} mm")
    print(f"File       : {CALIBRATION_FILE}")

    return mapLx, mapLy, mapRx, mapRy, image_size


# ============================================================
# AUTO CAPTURE + RECORDING
# ============================================================

def main():

    cap_l = None
    cap_r = None

    writer_l = None
    writer_r = None

    object_points = []
    image_points_left = []
    image_points_right = []

    previous_l = None
    previous_r = None

    last_capture = 0

    paused = False
    recording = True

    try:

        cap_l = open_camera(LEFT_CAMERA_ID)
        cap_r = open_camera(RIGHT_CAMERA_ID)

        image_size = (
            CAMERA_WIDTH,
            CAMERA_HEIGHT
        )

        writer_l = create_video_writer(
            LEFT_VIDEO,
            image_size
        )

        writer_r = create_video_writer(
            RIGHT_VIDEO,
            image_size
        )

        print("\n================================")
        print("AUTO STEREO CALIBRATION")
        print("================================")
        print("P = Pause / Resume")
        print("R = Reset capture")
        print("Q = Selesai dan keluar")
        print("================================")

        while len(object_points) < TARGET_PAIRS:

            ok_l, frame_l = cap_l.read()
            ok_r, frame_r = cap_r.read()

            if not ok_l or not ok_r:
                print("Gagal membaca kamera.")
                break

            frame_l = cv2.resize(
                frame_l, image_size
            )

            frame_r = cv2.resize(
                frame_r, image_size
            )

            # Rekam video asli secara terus-menerus
            if recording:
                writer_l.write(frame_l)
                writer_r.write(frame_r)

            found_l, corners_l = find_chessboard(frame_l)
            found_r, corners_r = find_chessboard(frame_r)

            display_l = frame_l.copy()
            display_r = frame_r.copy()

            if found_l:
                cv2.drawChessboardCorners(
                    display_l,
                    CHECKERBOARD,
                    corners_l,
                    True
                )

            if found_r:
                cv2.drawChessboardCorners(
                    display_r,
                    CHECKERBOARD,
                    corners_r,
                    True
                )

            status = "SEARCHING CHESSBOARD"

            if paused:

                status = "PAUSED"

            elif found_l and found_r:

                now = time.time()

                interval_ok = (
                    now - last_capture
                    >= CAPTURE_INTERVAL
                )

                pose_ok = check_pose_change(
                    corners_l,
                    corners_r,
                    previous_l,
                    previous_r
                )

                if interval_ok and pose_ok:

                    object_points.append(
                        make_object_points()
                    )

                    image_points_left.append(
                        corners_l.copy()
                    )

                    image_points_right.append(
                        corners_r.copy()
                    )

                    previous_l = corners_l.copy()
                    previous_r = corners_r.copy()

                    last_capture = now

                    status = "PAIR CAPTURED"

                    print(
                        f"Capture: "
                        f"{len(object_points)}/{TARGET_PAIRS}"
                    )

                elif not interval_ok:

                    status = "WAITING INTERVAL"

                else:

                    status = "MOVE CHESSBOARD"

            elif found_l:

                status = "CHESSBOARD RIGHT NOT FOUND"

            elif found_r:

                status = "CHESSBOARD LEFT NOT FOUND"

            count = len(object_points)

            cv2.putText(
                display_l,
                f"LEFT | {count}/{TARGET_PAIRS}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_r,
                f"RIGHT | {count}/{TARGET_PAIRS}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_l,
                status,
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            combined = np.hstack(
                (display_l, display_r)
            )

            cv2.imshow(
                "STEREO AUTO CAPTURE",
                cv2.resize(combined, (1280, 360))
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('p'):
                paused = not paused

            elif key == ord('r'):

                object_points.clear()
                image_points_left.clear()
                image_points_right.clear()

                previous_l = None
                previous_r = None

                last_capture = 0

                print("Capture di-reset.")

        # Tutup dan simpan video
        writer_l.release()
        writer_r.release()

        writer_l = None
        writer_r = None

        cap_l.release()
        cap_r.release()

        cap_l = None
        cap_r = None

        cv2.destroyAllWindows()

        print("\nVideo capture tersimpan:")
        print(LEFT_VIDEO)
        print(RIGHT_VIDEO)

        if len(object_points) < TARGET_PAIRS:

            print(
                f"Capture belum cukup: "
                f"{len(object_points)}/{TARGET_PAIRS}"
            )

            return

        # Kalibrasi setelah capture selesai
        maps = calibrate_stereo(
            object_points,
            image_points_left,
            image_points_right,
            image_size
        )

        # Rekam video hasil rectification
        record_rectified_video(*maps)

    finally:

        if writer_l is not None:
            writer_l.release()

        if writer_r is not None:
            writer_r.release()

        if cap_l is not None:
            cap_l.release()

        if cap_r is not None:
            cap_r.release()

        cv2.destroyAllWindows()


# ============================================================
# RECTIFICATION VIDEO
# ============================================================

def record_rectified_video(
    mapLx,
    mapLy,
    mapRx,
    mapRy,
    image_size
):

    cap_l = None
    cap_r = None
    writer = None

    try:

        cap_l = open_camera(LEFT_CAMERA_ID)
        cap_r = open_camera(RIGHT_CAMERA_ID)

        writer = create_video_writer(
            RECTIFIED_VIDEO,
            (image_size[0] * 2, image_size[1])
        )

        print("\nMerekam video rectification...")
        print("Tekan Q untuk menghentikan rekaman.")

        while True:

            ok_l, frame_l = cap_l.read()
            ok_r, frame_r = cap_r.read()

            if not ok_l or not ok_r:
                break

            frame_l = cv2.resize(
                frame_l, image_size
            )

            frame_r = cv2.resize(
                frame_r, image_size
            )

            rect_l = cv2.remap(
                frame_l,
                mapLx,
                mapLy,
                cv2.INTER_LINEAR
            )

            rect_r = cv2.remap(
                frame_r,
                mapRx,
                mapRy,
                cv2.INTER_LINEAR
            )

            # Garis horizontal untuk pemeriksaan
            for y in range(0, image_size[1], 80):

                cv2.line(
                    rect_l,
                    (0, y),
                    (image_size[0], y),
                    (0, 255, 0),
                    1
                )

                cv2.line(
                    rect_r,
                    (0, y),
                    (image_size[0], y),
                    (0, 255, 0),
                    1
                )

            cv2.putText(
                rect_l,
                "RECTIFIED LEFT",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                rect_r,
                "RECTIFIED RIGHT",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            combined = np.hstack(
                (rect_l, rect_r)
            )

            writer.write(combined)

            cv2.imshow(
                "RECTIFIED VIDEO",
                cv2.resize(combined, (1280, 360))
            )

            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break

        print("Video rectification tersimpan:")
        print(RECTIFIED_VIDEO)

    finally:

        if writer is not None:
            writer.release()

        if cap_l is not None:
            cap_l.release()

        if cap_r is not None:
            cap_r.release()

        cv2.destroyAllWindows()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as e:
        print("\nERROR:", e)
