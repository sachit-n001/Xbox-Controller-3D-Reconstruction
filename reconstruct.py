"""Estimate relative camera pose and triangulate six independent landmarks."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def triangulate(left, right, rotation, translation):
    first = np.eye(3, 4)
    second = np.column_stack((rotation, translation))
    points = []
    for (u, v, _), (x, y, _) in zip(left, right):
        system = [u * first[2] - first[0], v * first[2] - first[1],
                  x * second[2] - second[0], y * second[2] - second[1]]
        point = np.linalg.svd(system)[2][-1]
        if abs(point[3]) < 1e-12:
            raise ValueError("Landmark at infinity. Check the matched pixels.")
        points.append(point[:3] / point[3])
    return np.array(points)


def pose(left, right):
    # Each row represents right.T @ E @ left = 0.
    design = np.array([np.outer(b, a).ravel() for a, b in zip(left, right)])
    if design.shape != (8, 9) or np.linalg.matrix_rank(design) < 8:
        raise ValueError("Eight independent matches required.")
    raw = np.linalg.svd(design)[2][-1].reshape(3, 3)
    u, _, vt = np.linalg.svd(raw)
    # Equal nonzero singular values and a zero third value define E.
    essential = u @ np.diag([1., 1., 0.]) @ vt
    u, _, vt = np.linalg.svd(essential)
    u[:, -1] *= np.sign(np.linalg.det(u))
    vt[-1] *= np.sign(np.linalg.det(vt))
    w = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    candidates = []
    for r in (u @ w @ vt, u @ w.T @ vt):
        for t in (u[:, 2], -u[:, 2]):
            xyz = triangulate(left, right, r, t)
            visible = (xyz[:, 2] > 0) & ((xyz @ r.T + t)[:, 2] > 0)
            candidates.append((visible.sum(), r, t))
    count, r, t = max(candidates, key=lambda item: item[0])
    if count < 5:
        raise ValueError("No pose puts a majority of landmarks in front of both cameras.")
    return r, t


def reconstruct():
    with open(ROOT / 'data/matches.csv') as file:
        rows = list(csv.DictReader(file))
    with np.load(ROOT / 'data/calibration.npz') as calibration:
        inverse = np.linalg.inv(calibration['camera_matrix'])

    def normalize(view):
        pixels = np.array([[p['x'+view], p['y'+view], 1] for p in rows], float)
        return (inverse @ pixels.T).T

    left, right = normalize('1'), normalize('2')
    r, t = pose(left[:8], right[:8])
    xyz = triangulate(left[8:], right[8:], r, t)
    return rows[8:], xyz


if __name__ == '__main__':
    labels, points = reconstruct()
    data = [[int(row['id']), row['name'], *point.tolist()]
            for row, point in zip(labels, points)]
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    with open(out / 'points.csv', 'w') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['id', 'landmark', 'x', 'y', 'z'])
        writer.writerows(data)
    template = (ROOT / 'viewer.template.html').read_text()
    (out / 'viewer.html').write_text(template.replace('__POINTS__', json.dumps(data)))
    print(f"Open {(out / 'viewer.html').as_uri()} to explore {len(data)} points.")
