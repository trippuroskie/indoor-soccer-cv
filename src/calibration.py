"""Pitch homography calibration and coordinate projection utilities."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass
class PitchConfig:
    """Static-camera pitch geometry and homography mapping."""

    name: str
    pitch_length_m: float  # X axis (goal-to-goal), e.g. 38.0m for indoor 6v6
    pitch_width_m: float  # Y axis (sideline-to-sideline), e.g. 20.0m for indoor 6v6
    image_points: list[list[float]]  # Nx2 pixel coordinates
    pitch_points: list[list[float]]  # Nx2 metric coordinates on [0..L] x [0..W]
    play_area_polygon: list[list[float]]  # Pixel polygon to filter out adjacent fields/spectators
    camera_matrix: list[list[float]] | None = None  # Optional 3x3 intrinsics for GoPro wide undistortion
    dist_coeffs: list[float] | None = None  # Optional [k1, k2, p1, p2, k3]

    @classmethod
    def from_json(cls, path: str | Path) -> "PitchConfig":
        data = json.loads(Path(path).read_text())
        return cls(
            name=data.get("name", "indoor_6v6"),
            pitch_length_m=float(data["pitch_length_m"]),
            pitch_width_m=float(data["pitch_width_m"]),
            image_points=data["image_points"],
            pitch_points=data["pitch_points"],
            play_area_polygon=data["play_area_polygon"],
            camera_matrix=data.get("camera_matrix"),
            dist_coeffs=data.get("dist_coeffs"),
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "pitch_length_m": self.pitch_length_m,
            "pitch_width_m": self.pitch_width_m,
            "image_points": self.image_points,
            "pitch_points": self.pitch_points,
            "play_area_polygon": self.play_area_polygon,
        }
        if self.camera_matrix is not None and self.dist_coeffs is not None:
            payload["camera_matrix"] = self.camera_matrix
            payload["dist_coeffs"] = self.dist_coeffs
        Path(path).write_text(json.dumps(payload, indent=2))


class PitchProjector:
    """Projects image foot-points to metric 2D pitch coordinates and checks play-area containment."""

    def __init__(self, config: PitchConfig) -> None:
        self.config = config
        src = np.asarray(config.image_points, dtype=np.float32)
        dst = np.asarray(config.pitch_points, dtype=np.float32)
        if len(src) < 4 or len(src) != len(dst):
            raise ValueError("Need at least 4 matched image_points and pitch_points for homography.")

        self.homography, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if self.homography is None:
            raise RuntimeError("Failed to compute pitch homography matrix.")
        self.inv_homography = np.linalg.inv(self.homography)
        self.play_poly = np.asarray(config.play_area_polygon, dtype=np.float32).reshape(-1, 1, 2)
        self._cam_mtx = np.asarray(config.camera_matrix, dtype=np.float32) if config.camera_matrix else None
        self._dist = np.asarray(config.dist_coeffs, dtype=np.float32) if config.dist_coeffs else None

    def undistort_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply optional lens undistortion for GoPro Wide / SuperView footage."""
        if self._cam_mtx is None or self._dist is None:
            return frame
        return cv2.undistort(frame, self._cam_mtx, self._dist)

    def is_in_play_area(self, x: float, y: float) -> bool:
        """Return True if pixel (x, y) lies inside or on the calibrated play-area polygon."""
        return cv2.pointPolygonTest(self.play_poly, (float(x), float(y)), False) >= 0

    def pixel_to_pitch(self, points: np.ndarray) -> np.ndarray:
        """Transform Nx2 pixel coordinates to Nx2 metric pitch coordinates (meters)."""
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(pts, self.homography).reshape(-1, 2)
        return projected

    def pitch_to_pixel(self, points: np.ndarray) -> np.ndarray:
        """Transform Nx2 metric pitch coordinates (meters) back to Nx2 pixel coordinates."""
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(pts, self.inv_homography).reshape(-1, 2)
        return projected

    def clamp_to_pitch(self, pt: np.ndarray, margin_m: float = 1.5) -> np.ndarray:
        """Clamp projected coordinates slightly outside pitch boundaries to avoid horizon blowups."""
        return np.array(
            [
                np.clip(pt[0], -margin_m, self.config.pitch_length_m + margin_m),
                np.clip(pt[1], -margin_m, self.config.pitch_width_m + margin_m),
            ],
            dtype=np.float32,
        )

    def draw_pitch_grid_overlay(self, frame: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        """Draw the projected metric grid & play polygon onto a frame for visual verification."""
        overlay = frame.copy()
        L = self.config.pitch_length_m
        W = self.config.pitch_width_m

        # Draw play polygon
        poly_int = self.play_poly.astype(np.int32)
        cv2.polylines(overlay, [poly_int], isClosed=True, color=(0, 255, 255), thickness=2)

        # Draw metric grid lines every 5 meters
        for x_m in np.arange(0, L + 0.1, 5.0):
            pts = self.pitch_to_pixel(np.array([[x_m, 0.0], [x_m, W]], dtype=np.float32)).astype(int)
            cv2.line(overlay, tuple(pts[0]), tuple(pts[1]), (255, 200, 0), 1, cv2.LINE_AA)
        for y_m in np.arange(0, W + 0.1, 5.0):
            pts = self.pitch_to_pixel(np.array([[0.0, y_m], [L, y_m]], dtype=np.float32)).astype(int)
            cv2.line(overlay, tuple(pts[0]), tuple(pts[1]), (255, 200, 0), 1, cv2.LINE_AA)

        # Highlight calibration points
        for idx, (px, py) in enumerate(self.config.image_points):
            cv2.circle(overlay, (int(px), int(py)), 6, (0, 0, 255), -1)
            pm = self.config.pitch_points[idx]
            cv2.putText(
                overlay,
                f"P{idx}({pm[0]:.0f},{pm[1]:.0f}m)",
                (int(px) + 8, int(py) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

        return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def interactive_calibrate(video_path: str, out_json: str, length_m: float, width_m: float) -> None:
    """Interactive OpenCV click tool to calibrate your own venue video in ~30 seconds."""
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame from {video_path}")

    print("\n=== Interactive Pitch Calibration ===")
    print(f"Pitch dimensions: {length_m}m (length) x {width_m}m (width)")
    print("Click 4+ known pitch landmarks in the image window, then enter their (x_m, y_m) in terminal.")
    print("Press 'q' or ESC when done.\n")

    clicked: list[list[float]] = []
    display = frame.copy()
    scale = min(1.0, 1400.0 / frame.shape[1])

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x, orig_y = x / scale, y / scale
            clicked.append([round(orig_x, 1), round(orig_y, 1)])
            cv2.circle(display, (int(orig_x), int(orig_y)), 8, (0, 255, 255), -1)
            cv2.putText(
                display,
                f"P{len(clicked) - 1}",
                (int(orig_x) + 10, int(orig_y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Calibrate Pitch (click landmarks, press q when done)", cv2.resize(display, None, fx=scale, fy=scale))
            print(f"  Clicked P{len(clicked) - 1}: ({orig_x:.1f}, {orig_y:.1f})")

    win = "Calibrate Pitch (click landmarks, press q when done)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, cv2.resize(display, None, fx=scale, fy=scale))

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()

    if len(clicked) < 4:
        raise RuntimeError("Need at least 4 clicked landmarks.")

    pitch_pts: list[list[float]] = []
    for i, pt in enumerate(clicked):
        raw = input(f"Enter pitch coordinates 'x_m y_m' for P{i} at pixel {pt}: ").strip()
        xm, ym = map(float, raw.replace(",", " ").split())
        pitch_pts.append([xm, ym])

    # Default play area polygon: project slightly expanded pitch corners back to pixels
    tmp_cfg = PitchConfig("custom", length_m, width_m, clicked, pitch_pts, clicked)
    proj = PitchProjector(tmp_cfg)
    corners_m = np.array(
        [[-1.0, -1.0], [length_m + 1.0, -1.0], [length_m + 1.0, width_m + 1.0], [-1.0, width_m + 1.0]],
        dtype=np.float32,
    )
    poly_px = proj.pitch_to_pixel(corners_m).tolist()
    cfg = PitchConfig(Path(out_json).stem, length_m, width_m, clicked, pitch_pts, poly_px)
    cfg.to_json(out_json)
    print(f"Saved calibration to {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive pitch homography calibration")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--out", required=True, help="Output JSON calibration path")
    parser.add_argument("--length", type=float, default=38.0, help="Pitch length in meters")
    parser.add_argument("--width", type=float, default=20.0, help="Pitch width in meters")
    args = parser.parse_args()
    interactive_calibrate(args.video, args.out, args.length, args.width)
