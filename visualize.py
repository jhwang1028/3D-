"""Render the input and two hip-centred 3D skeletons at the source frame rate."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LIMBS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]
BODY = sorted({joint for edge in LIMBS for joint in edge})
BLUE, GRAY, AMBER = (165, 96, 8), (102, 88, 74), (0, 124, 228)
WHITE, INK = (255, 255, 255), (62, 48, 38)
ANGLE = np.radians(26)
TILT = np.radians(10)
VIEW = np.array([
    [np.cos(ANGLE), 0, np.sin(ANGLE)],
    [-np.sin(ANGLE)*np.sin(TILT), np.cos(TILT), np.cos(ANGLE)*np.sin(TILT)],
])


def label(image, string, pos, color=INK, size=0.58):
    cv2.putText(image, string, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def pixel(point):
    return tuple(np.rint(point).astype(int))


def skeleton(canvas, points, color, interpolated=None):
    valid = np.isfinite(points).all(axis=1)
    for a, b in LIMBS:
        if valid[a] and valid[b]:
            cv2.line(canvas, pixel(points[a]), pixel(points[b]), color, 3, cv2.LINE_AA)
    for j in BODY:
        if valid[j]:
            dot = AMBER if interpolated is not None and interpolated[j] else color
            cv2.circle(canvas, pixel(points[j]), 4, dot, -1, cv2.LINE_AA)


def pose_panel(xyz, title, color, filled=None):
    canvas = np.full((448, 352, 3), 250, np.uint8)
    origin, scale = np.array([176, 228]), 166
    skeleton(canvas, origin + (xyz @ VIEW.T) * scale, color, filled)
    for i, name in enumerate(("x", "y", "z")):
        start = np.array([47, 381]); end = start + VIEW[:, i] * scale * 0.23
        cv2.arrowedLine(canvas, pixel(start), pixel(end), (145, 145, 145), 1, cv2.LINE_AA, tipLength=.2)
        label(canvas, name, pixel(end + [3, -2]), size=.36)
    label(canvas, title, (14, 27), color, .66)
    cv2.line(canvas, (232, 398), (315, 398), GRAY, 2)
    label(canvas, "0.5 m", (250, 419), size=.46)
    return canvas


def render(video, csv_path, output, examples):
    df = pd.read_csv(csv_path).sort_values(["frame", "joint"])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    output.mkdir(parents=True, exist_ok=True)
    movie = cv2.VideoWriter(str(output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (956, 496))
    selected = {}
    try:
        if not movie.isOpened():
            raise RuntimeError("MP4 writer unavailable.")
        for frame_id, frame in df.groupby("frame", sort=True):
            ok, bgr = cap.read()
            if not ok or len(frame) != 33:
                raise ValueError(f"Video and CSV disagree at frame {frame_id}.")
            time = frame.time_s.iloc[0]
            keep = frame.accepted.to_numpy()
            image_xy = frame[["image_x", "image_y"]].to_numpy() * [bgr.shape[1], bgr.shape[0]]
            image_xy[~keep] = np.nan
            ratio = min(252/bgr.shape[1], 448/bgr.shape[0])
            small = cv2.resize(bgr, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            left = np.full((448, 252, 3), 30, np.uint8)
            oy, ox = (448-small.shape[0])//2, (252-small.shape[1])//2
            left[oy:oy+small.shape[0], ox:ox+small.shape[1]] = small
            skeleton(left, image_xy * ratio + [ox, oy], (0, 228, 237))
            raw = frame[["x", "y", "z"]].to_numpy()
            raw[~keep] = np.nan
            final = frame[["smooth_x", "smooth_y", "smooth_z"]].to_numpy()
            raw_panel = pose_panel(raw, "Raw 3D", GRAY)
            smooth_panel = pose_panel(final, "Processed 3D", BLUE, frame.interpolated.to_numpy())
            row = np.hstack((left, raw_panel, smooth_panel))
            footer = np.full((48, 956, 3), 255, np.uint8)
            label(footer, f"Frame {frame_id:03d}    {time:.2f} s", (15, 29))
            label(footer, "Orange dot = interpolated landmark", (565, 29), AMBER, .54)
            movie.write(np.vstack((row, footer)))
            if frame_id in examples:
                shown = image_xy[[0, *BODY]]
                shown = shown[np.isfinite(shown).all(axis=1)]
                if len(shown):
                    lo, hi = shown.min(axis=0), shown.max(axis=0)
                    centre = (lo + hi) / 2
                    half_y = min(bgr.shape[0] / 2, max(150, (hi[1]-lo[1])*.72, (hi[0]-lo[0])*.60))
                    half_x = min(bgr.shape[1] / 2, half_y*1.2)
                    cx = np.clip(centre[0], half_x, bgr.shape[1]-half_x)
                    cy = np.clip(centre[1], half_y, bgr.shape[0]-half_y)
                    crop = bgr[round(cy-half_y):round(cy+half_y), round(cx-half_x):round(cx+half_x)].copy()
                    skeleton(crop, image_xy - [round(cx-half_x), round(cy-half_y)], (0, 228, 237))
                else:
                    crop = bgr
                fit = min(246 / crop.shape[1], 205 / crop.shape[0])
                fitted = cv2.resize(crop, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA)
                source = np.full((205, 246, 3), 248, np.uint8)
                top_y, left_x = (205-fitted.shape[0])//2, (246-fitted.shape[1])//2
                source[top_y:top_y+fitted.shape[0], left_x:left_x+fitted.shape[1]] = fitted
                pose = np.full((180, 246, 3), 250, np.uint8)
                skeleton(pose, np.array([123, 93]) + (raw @ VIEW.T) * 76, GRAY)
                top = np.full((36, 246, 3), 255, np.uint8)
                label(top, f"F{frame_id}   {time:.2f} s", (9, 25), size=.51)
                selected[frame_id] = np.vstack((top, source, pose))
        if cap.read()[0]:
            raise ValueError("The video has more frames than the CSV.")
    finally:
        cap.release()
        movie.release()
    if not all(i in selected for i in examples):
        raise ValueError("An example frame is outside the clip.")
    if selected:
        gutter = np.full((421, 10, 3), 255, np.uint8)
        columns = []
        for i in examples:
            if columns:
                columns.append(gutter)
            columns.append(selected[i])
        cv2.imwrite(str(output / "example_poses.jpg"), np.hstack(columns),
                    [cv2.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=[])
    args = parser.parse_args()
    render(args.video, args.coordinates, args.output, args.frames)
