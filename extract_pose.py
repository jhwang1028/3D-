"""Extract frame-by-frame hip-relative 3D landmarks from a single-person clip."""
import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageSequence


def read_frames(path):
    if path.suffix.lower() == ".gif":
        with Image.open(path) as clip:
            elapsed = 0.0
            for frame in ImageSequence.Iterator(clip):
                duration = frame.info.get("duration", 0) / 1000
                if duration <= 0:
                    raise ValueError("GIF frame duration is missing.")
                yield elapsed, np.asarray(frame.convert("RGB"))
                elapsed += duration
        return

    clip = cv2.VideoCapture(str(path))
    if not clip.isOpened():
        raise ValueError(f"Could not open {path}")
    try:
        while True:
            ok, frame = clip.read()
            if not ok:
                break
            yield clip.get(cv2.CAP_PROP_POS_MSEC) / 1000, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        clip.release()


def extract(frames, model, output, axis_name="time_s"):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
    )
    rows = []
    last_time = -1.0
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        for frame, (time, rgb) in enumerate(frames):
            if time <= last_time or not np.isfinite(time):
                raise ValueError("Frame times must increase. Convert the input to a constant-rate video.")
            last_time = time
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            for joint in range(33):
                values = [""] * 6
                if result.pose_world_landmarks:
                    point = result.pose_world_landmarks[0][joint]
                    image = result.pose_landmarks[0][joint]
                    values = [point.x, point.y, point.z, image.visibility, image.x, image.y]
                rows.append([frame, round(time, 9), joint, *values])
    if not rows:
        raise ValueError("The input contains no decodable frames.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", axis_name, "joint", "x", "y", "z", "visibility", "image_x", "image_y"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(read_frames(args.video), args.model, args.output)
