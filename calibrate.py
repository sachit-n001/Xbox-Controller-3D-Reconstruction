"""Optional OpenCV calibration for a new set of checkerboard photos."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def calibrate(folder):
    shape = (9, 6)
    grid = np.zeros((54, 3), np.float32)
    grid[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
    observations = []
    size = None
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        found, corners = cv2.findChessboardCorners(image, shape)
        if not found:
            continue
        if size and size != image.shape[::-1]:
            raise ValueError("Use a consistent resolution and orientation.")
        size = image.shape[::-1]
        stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        observations.append(cv2.cornerSubPix(image, corners, (11, 11), (-1, -1), stop))
    if len(observations) < 3:
        raise ValueError("Need at least three usable checkerboard views.")
    rms, k, distortion, *_ = cv2.calibrateCamera(
        [grid] * len(observations), observations, size, None, None)
    np.savez('new_calibration.npz', camera_matrix=k, distortion_coefficients=distortion)
    print(f"{len(observations)} views, RMS {rms:.3f} px")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    calibrate(parser.parse_args().folder)
