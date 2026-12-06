
import cv2
import numpy as np
import os
import glob
from datetime import datetime

# =========================================================
# 1. CONFIGURATION
# =========================================================

LEFT_CAMERA_ID = 1
RIGHT_CAMERA_ID = 2

# 9 x 7 kotak = 8 x 6 inner corners
CHECKERBOARD = (8, 6)

# GANTI dengan ukuran SATU SISI kotak hasil cetakmu.
# Contoh: jika satu kotak berukuran 25 mm, isi 25.0.
SQUARE_SIZE_MM = 25.0

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 360

MIN_VALID_PAIRS = 10

OUTPUT_DIR = "stereo_calibration_data"
LEFT_DIR = os.path.join(OUTPUT_DIR, "left")
RIGHT_DIR = os.path.join(OUTPUT_DIR, "right")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")

for folder in [LEFT_DIR, RIGHT_DIR, VIDEO_DIR]:
    os.makedirs(folder, exist_ok=True)


# =========================================================
# 2. OPEN CAMERAS
# =========================================================

def open_camera(camera_id, camera_name):

    print(f"Opening {camera_name} - Device {camera_id}")

    cap = cv2.VideoCapture(
        camera_id,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"{camera_name} gagal dibuka!"
        )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    # Buang beberapa frame awal
    for _ in range(5):
        cap.read()

    return cap


# =========================================================
# 3. CHESSBOARD DETECTION
# =========================================================

def detect_chessboard(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Coba beberapa versi gambar
    images = [
        ("GRAY", gray),
        ("CLAHE", enhanced)
    ]

    # ---------------------------------------------
    # METHOD 1: SB DETECTOR
    # ---------------------------------------------

    sb_flags = [
        cv2.CALIB_CB_NORMALIZE_IMAGE,
        cv2.CALIB_CB_NORMALIZE_IMAGE |
        cv2.CALIB_CB_EXHAUSTIVE
    ]

    for image_name, image in images:

        for flags in sb_flags:

            try:

                found, corners = cv2.findChessboardCornersSB(
                    image,
                    CHECKERBOARD,
                    flags=flags
                )

                if found:
                    return True, corners, image_name + " SB"

            except cv2.error:
                continue

    # ---------------------------------------------
    # METHOD 2: CLASSIC DETECTOR
    # ---------------------------------------------

    classic_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH |
        cv2.CALIB_CB_NORMALIZE_IMAGE |
        cv2.CALIB_CB_FILTER_QUADS
    )

    for image_name, image in images:

        found, corners = cv2.findChessboardCorners(
            image,
            CHECKERBOARD,
            classic_flags
        )

        if found:

            criteria = (
                cv2.TERM_CRITERIA_EPS +
                cv2.TERM_CRITERIA_MAX_ITER,
                50,
                0.001
            )

            corners = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )

            return True, corners, image_name + " CLASSIC"

    return False, None, "NOT DETECTED"


# =========================================================
# 4. DRAW CAMERA STATUS
# =========================================================

def draw_camera_status(
    frame,
    camera_name,
    found,
    corners,
    method
):

    display = frame.copy()

    if found:

        cv2.drawChessboardCorners(
            display,
            CHECKERBOARD,
            corners,
            True
        )

        status = "DETECTED"
        color = (0, 255, 0)

    else:

        status = "NOT DETECTED"
        color = (0, 0, 255)

    cv2.putText(
        display,
        camera_name,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        display,
        status,
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.putText(
        display,
        method,
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1
    )

    return display


# =========================================================
# 5. VIDEO RECORDING
# =========================================================

recording = False
writerL = None
writerR = None
video_number = 0


def start_recording(frame_size, fps):

    global recording
    global writerL, writerR
    global video_number

    if recording:
        return

    video_number += 1

    pathL = os.path.join(
        VIDEO_DIR,
        f"left_video_{video_number:02d}.mp4"
    )

    pathR = os.path.join(
        VIDEO_DIR,
        f"right_video_{video_number:02d}.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    newL = cv2.VideoWriter(
        pathL,
        fourcc,
        fps,
        frame_size
    )

    newR = cv2.VideoWriter(
        pathR,
        fourcc,
        fps,
        frame_size
    )

    if not newL.isOpened() or not newR.isOpened():

        newL.release()
        newR.release()

        print("Gagal membuat file video!")
        return

    writerL = newL
    writerR = newR

    recording = True

    print("\nVIDEO RECORDING STARTED")
    print("LEFT :", pathL)
    print("RIGHT:", pathR)


def stop_recording():

    global recording
    global writerL, writerR

    if recording:

        writerL.release()
        writerR.release()

        writerL = None
        writerR = None

        recording = False

        print("\nVIDEO RECORDING STOPPED")


# =========================================================
# 6. CAPTURE AND CAMERA LOOP
# =========================================================

def run_camera_program():

    global recording

    capL = None
    capR = None

    image_count = 0

    try:

        capL = open_camera(
            LEFT_CAMERA_ID,
            "EMEET LEFT"
        )

        capR = open_camera(
            RIGHT_CAMERA_ID,
            "EMEET RIGHT"
        )

        retL, testL = capL.read()
        retR, testR = capR.read()

        if not retL or not retR:
            raise RuntimeError(
                "Tidak dapat membaca frame kamera!"
            )

        if testL.shape != testR.shape:
            raise RuntimeError(
                "Resolusi kedua kamera berbeda. "
                "Samakan resolusi terlebih dahulu."
            )

        height, width = testL.shape[:2]
        frame_size = (width, height)

        fps = capL.get(cv2.CAP_PROP_FPS)

        if fps <= 0 or fps > 120:
            fps = 30.0

        print("\n==========================================")
        print("       EMEET STEREO CALIBRATION")
        print("==========================================")
        print("S = Capture stereo image pair")
        print("R = Start video recording")
        print("T = Stop video recording")
        print("Q = Exit and calculate calibration")
        print("==========================================")

        print("\nResolution:", frame_size)
        print("Chessboard:", CHECKERBOARD)
        print("Square size:", SQUARE_SIZE_MM, "mm")

        while True:

            retL, frameL = capL.read()
            retR, frameR = capR.read()

            if not retL or not retR:
                print("Camera frame error!")
                break

            # Detect chessboard
            foundL, cornersL, methodL = detect_chessboard(
                frameL
            )

            foundR, cornersR, methodR = detect_chessboard(
                frameR
            )

            # Recording
            if recording:

                writerL.write(frameL)
                writerR.write(frameR)

            # Draw status
            displayL = draw_camera_status(
                frameL,
                "EMEET LEFT",
                foundL,
                cornersL,
                methodL
            )

            displayR = draw_camera_status(
                frameR,
                "EMEET RIGHT",
                foundR,
                cornersR,
                methodR
            )

            # Resize for display only
            displayL = cv2.resize(
                displayL,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

            displayR = cv2.resize(
                displayR,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

            combined = cv2.hconcat([
                displayL,
                displayR
            ])

            # Overall status
            if foundL and foundR:

                status = "BOTH CAMERAS DETECTED"
                color = (0, 255, 0)

            else:

                status = "WAITING FOR BOTH CAMERAS"
                color = (0, 0, 255)

            cv2.putText(
                combined,
                status,
                (20, 345),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            rec_status = (
                "REC" if recording else "READY"
            )

            cv2.putText(
                combined,
                rec_status,
                (combined.shape[1] - 120, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255) if recording else (0, 255, 0),
                2
            )

            cv2.putText(
                combined,
                f"CAPTURED PAIRS: {image_count}",
                (20, 320),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.imshow(
                "EMEET STEREO CALIBRATION",
                combined
            )

            key = cv2.waitKey(1) & 0xFF

            # -------------------------------------
            # S: CAPTURE IMAGE PAIR
            # -------------------------------------

            if key == ord("s"):

                if foundL and foundR:

                    image_count += 1

                    filename = f"{image_count:03d}.jpg"

                    pathL = os.path.join(
                        LEFT_DIR,
                        filename
                    )

                    pathR = os.path.join(
                        RIGHT_DIR,
                        filename
                    )

                    cv2.imwrite(pathL, frameL)
                    cv2.imwrite(pathR, frameR)

                    print(
                        f"Pair {image_count} saved successfully!"
                    )

                else:

                    print(
                        "Capture rejected: chessboard must be "
                        "detected by BOTH cameras."
                    )

            # -------------------------------------
            # R: START RECORDING
            # -------------------------------------

            elif key == ord("r"):

                start_recording(
                    frame_size,
                    fps
                )

            # -------------------------------------
            # T: STOP RECORDING
            # -------------------------------------

            elif key == ord("t"):

                stop_recording()

            # -------------------------------------
            # Q: EXIT
            # -------------------------------------

            elif key == ord("q"):

                print("\nExiting camera program...")
                break

    finally:

        stop_recording()

        if capL is not None:
            capL.release()

        if capR is not None:
            capR.release()

        cv2.destroyAllWindows()

    return image_count


# =========================================================
# 7. LOAD AND VALIDATE IMAGE PAIRS
# =========================================================

def load_calibration_images():

    print("\n==========================================")
    print("LOADING CALIBRATION IMAGE PAIRS")
    print("==========================================")

    left_images = sorted(
        glob.glob(
            os.path.join(LEFT_DIR, "*.jpg")
        )
    )

    right_images = sorted(
        glob.glob(
            os.path.join(RIGHT_DIR, "*.jpg")
        )
    )

    right_lookup = {
        os.path.basename(path): path
        for path in right_images
    }

    objpoints = []
    imgpointsL = []
    imgpointsR = []

    objp = np.zeros(
        (
            CHECKERBOARD[0] * CHECKERBOARD[1],
            3
        ),
        np.float32
    )

    objp[:, :2] = np.mgrid[
        0:CHECKERBOARD[0],
        0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)

    objp *= SQUARE_SIZE_MM

    image_size = None

    for pathL in left_images:

        filename = os.path.basename(pathL)

        if filename not in right_lookup:
            continue

        pathR = right_lookup[filename]

        imgL = cv2.imread(pathL)
        imgR = cv2.imread(pathR)

        if imgL is None or imgR is None:
            continue

        if imgL.shape != imgR.shape:
            print("Different image dimensions:", filename)
            continue

        current_size = (
            imgL.shape[1],
            imgL.shape[0]
        )

        if image_size is None:
            image_size = current_size

        if current_size != image_size:
            print("Inconsistent image size:", filename)
            continue

        foundL, cornersL, _ = detect_chessboard(imgL)
        foundR, cornersR, _ = detect_chessboard(imgR)

        if foundL and foundR:

            objpoints.append(objp.copy())
            imgpointsL.append(cornersL)
            imgpointsR.append(cornersR)

            print("VALID:", filename)

        else:

            print("INVALID:", filename)

    print("\nValid image pairs:", len(objpoints))

    return (
        objpoints,
        imgpointsL,
        imgpointsR,
        image_size
    )


# =========================================================
# 8. STEREO CALIBRATION
# =========================================================

def perform_calibration():

    objpoints, imgpointsL, imgpointsR, image_size = (
        load_calibration_images()
    )

    valid_count = len(objpoints)

    if valid_count < MIN_VALID_PAIRS:

        print("\nCALIBRATION CANCELLED")
        print(
            f"Need at least {MIN_VALID_PAIRS} valid image pairs."
        )
        print("Current valid pairs:", valid_count)

        return

    print("\n==========================================")
    print("LEFT CAMERA CALIBRATION")
    print("==========================================")

    rmsL, cameraMatrixL, distCoeffsL, _, _ = (
        cv2.calibrateCamera(
            objpoints,
            imgpointsL,
            image_size,
            None,
            None
        )
    )

    print("LEFT RMS:", rmsL)

    print("\n==========================================")
    print("RIGHT CAMERA CALIBRATION")
    print("==========================================")

    rmsR, cameraMatrixR, distCoeffsR, _, _ = (
        cv2.calibrateCamera(
            objpoints,
            imgpointsR,
            image_size,
            None,
            None
        )
    )

    print("RIGHT RMS:", rmsR)

    # -----------------------------------------
    # STEREO CALIBRATION
    # -----------------------------------------

    print("\n==========================================")
    print("STEREO CALIBRATION")
    print("==========================================")

    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-5
    )

    (
        stereo_rms,
        cameraMatrixL,
        distCoeffsL,
        cameraMatrixR,
        distCoeffsR,
        R,
        T,
        E,
        F
    ) = cv2.stereoCalibrate(
        objpoints,
        imgpointsL,
        imgpointsR,
        cameraMatrixL,
        distCoeffsL,
        cameraMatrixR,
        distCoeffsR,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC
    )

    baseline = float(np.linalg.norm(T))

    print("STEREO RMS:", stereo_rms)
    print("Translation T (mm):")
    print(T)
    print("Baseline:", baseline, "mm")

    # -----------------------------------------
    # STEREO RECTIFICATION
    # -----------------------------------------

    print("\nCalculating stereo rectification...")

    R1, R2, P1, P2, Q, roiL, roiR = (
        cv2.stereoRectify(
            cameraMatrixL,
            distCoeffsL,
            cameraMatrixR,
            distCoeffsR,
            image_size,
            R,
            T,
            alpha=0
        )
    )

    # -----------------------------------------
    # RECTIFICATION MAPS
    # -----------------------------------------

    mapLx, mapLy = cv2.initUndistortRectifyMap(
        cameraMatrixL,
        distCoeffsL,
        R1,
        P1,
        image_size,
        cv2.CV_32FC1
    )

    mapRx, mapRy = cv2.initUndistortRectifyMap(
        cameraMatrixR,
        distCoeffsR,
        R2,
        P2,
        image_size,
        cv2.CV_32FC1
    )

    # -----------------------------------------
    # SAVE PARAMETERS
    # -----------------------------------------

    output_file = "stereo_calibration.npz"

    np.savez_compressed(
        output_file,

        cameraMatrixL=cameraMatrixL,
        distCoeffsL=distCoeffsL,

        cameraMatrixR=cameraMatrixR,
        distCoeffsR=distCoeffsR,

        R=R,
        T=T,
        E=E,
        F=F,

        R1=R1,
        R2=R2,

        P1=P1,
        P2=P2,
        Q=Q,

        mapLx=mapLx,
        mapLy=mapLy,

        mapRx=mapRx,
        mapRy=mapRy,

        image_size=np.array(image_size),
        square_size_mm=SQUARE_SIZE_MM,
        baseline_mm=baseline,

        rms_left=rmsL,
        rms_right=rmsR,
        rms_stereo=stereo_rms
    )

    # -----------------------------------------
    # SUMMARY
    # -----------------------------------------

    print("\n==========================================")
    print("       EMEET STEREO CALIBRATION")
    print("             COMPLETED")
    print("==========================================")

    print("Valid pairs :", valid_count)
    print("Left RMS    :", rmsL)
    print("Right RMS   :", rmsR)
    print("Stereo RMS  :", stereo_rms)
    print("Baseline    :", baseline, "mm")

    print("\nSaved:", output_file)

    print("==========================================")


# =========================================================
# 9. MAIN
# =========================================================

if __name__ == "__main__":

    try:

        run_camera_program()

        perform_calibration()

    except Exception as error:

        print("\nPROGRAM ERROR:")
        print(error)

    finally:

        cv2.destroyAllWindows()
