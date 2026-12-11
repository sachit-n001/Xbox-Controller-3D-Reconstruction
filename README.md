# Xbox Controller 3D Reconstruction

How much depth can I recover from two photos of my Xbox controller? I marked the same 14 landmarks in both photos, then used eight to estimate how the camera moved. That left six points to reconstruct independently, including the audio jack and two edges of the D-pad.

| First View | Second View | Reconstructed Points |
|:---:|:---:|:---:|
| ![First view with numbered buttons](photos/Xbox_1_labeled.webp) | ![Second view with matching numbers](photos/Xbox_2_labeled.webp) | ![Six points relative to the first camera](results/cloud.webp) |

**Try it without installing anything.** Download the project and open [the viewer](results/viewer.html) in a browser. Drag to rotate the six landmarks or choose one to inspect its coordinates. [View the numeric results](results/points.csv).

## Reproduce the Result

Open Controller-3D.code-workspace in VS Code. In the terminal on macOS with Python 3.11 or 3.12, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reconstruct.py
python -m unittest -v
```

Select the .venv interpreter in VS Code and press F5 to rebuild the viewer and CSV. The tests check the original six coordinates, a synthetic scene with known depth and the handling of duplicate matches.

## From Pixels to Depth

1. Normalize the manually paired pixels in [matches.csv](data/matches.csv) with the saved camera matrix. The WebP photos are smaller display copies. The coordinates belong to the original images.
2. Fit an essential matrix to points 1–8 with the eight-point algorithm. Of four possible camera poses, choose the one that puts the most points in front of both cameras.
3. For each of points 9–14, solve the two projection equations per view with singular value decomposition. The first camera is the origin and the distance between cameras sets the unit of scale.

The audio jack lands at approximately (−0.352, −0.486, 1.965). These are relative coordinates. A known distance would be needed to convert them to centimeters. The six landmarks describe a sparse point cloud. Manual placement and uncorrected lens distortion can affect depth. Matching a saved run checks reproducibility, not physical accuracy.

## Camera Calibration

The demo uses the saved matrix because the original checkerboard photos are unavailable. To calibrate another camera, print [the target](data/checkerboard.pdf), photograph it from multiple angles, install opencv-python and run `python calibrate.py path/to/photos`. This writes new_calibration.npz separately. Use matching full-resolution pixel observations if you switch cameras.
