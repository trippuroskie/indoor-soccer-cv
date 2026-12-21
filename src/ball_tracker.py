"""Tier 1 robust sports-ball detection & offline global trajectory solver for fixed-camera indoor soccer.

Key upgrades over greedy single-candidate Kalman tracking:
1. Median-background static decoy rejection (eliminates painted penalty spots, center dots, spare balls).
2. Post-pass spatial hot-spot suppression (catches static decoys even when player shadows cross them).
3. Multi-candidate collection across full-frame YOLO + 1:1 native-res ROI zoom + overlapping fine grid tiles.
4. Player-masked foreground motion-blob rescue for heavily motion-blurred passes.
5. Offline global DAG Dynamic Programming (Viterbi) tracklet linking + clamped Hermite/parabolic gap filling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from src.calibration import PitchProjector


@dataclass
class BallCandidate:
    pixel_xy: tuple[float, float]
    pitch_xy: tuple[float, float]
    conf: float
    fg_diff: float
    temp_diff: float
    box_wh: tuple[float, float]
    source: str = "full"  # "full" | "roi" | "tile" | "yv9_roi" | "yv9_full" | "yv9_tile" | "wasb_roi" | "wasb_tile" | "motion_blob"


def _source_priority(source: str) -> int:
    if source in ("full", "roi", "yv9_roi", "yv9_full", "yv9_tile", "tile"):
        return 2
    if source in ("wasb_roi", "wasb_tile"):
        return 1
    return 0


def _point_in_player_upper_body(cx: float, cy: float, players: list, upper_frac: float = 0.72) -> bool:
    """Return True if point lands inside the upper body/torso/head of any player (keeps feet/turf open)."""
    for p in players:
        bx1, by1, bx2, by2 = p.bbox
        bh = by2 - by1
        if bx1 - 3.0 <= cx <= bx2 + 3.0 and by1 - 3.0 <= cy <= by1 + upper_frac * bh:
            return True
    return False


def _point_in_player_mask(cx: float, cy: float, players: Optional[list], min_inside_px: float = 0.5) -> bool:
    """Return True if point lies strictly inside any player's segmentation mask (blocks white shoes/socks/jerseys)."""
    if not players:
        return False
    pt = (float(cx), float(cy))
    for p in players:
        bx1, by1, bx2, by2 = p.bbox
        if not (bx1 - 2.0 <= cx <= bx2 + 2.0 and by1 - 2.0 <= cy <= by2 + 2.0):
            continue
        poly = getattr(p, "mask_poly", None)
        if poly is not None and len(poly) >= 4:
            if cv2.pointPolygonTest(poly, pt, True) >= min_inside_px:
                return True
        else:
            bh = by2 - by1
            if cy <= by1 + 0.72 * bh:
                return True
    return False


@dataclass
class _Tracklet:
    tid: int
    frames: list[int] = field(default_factory=list)
    cands: list[BallCandidate] = field(default_factory=list)
    score: float = 0.0

    @property
    def start_f(self) -> int:
        return self.frames[0]

    @property
    def end_f(self) -> int:
        return self.frames[-1]

    @property
    def start_px(self) -> np.ndarray:
        return np.array(self.cands[0].pixel_xy, dtype=np.float32)

    @property
    def end_px(self) -> np.ndarray:
        return np.array(self.cands[-1].pixel_xy, dtype=np.float32)

    @property
    def start_pitch(self) -> np.ndarray:
        return np.array(self.cands[0].pitch_xy, dtype=np.float32)

    @property
    def end_pitch(self) -> np.ndarray:
        return np.array(self.cands[-1].pitch_xy, dtype=np.float32)

    def exit_vel_px(self) -> Optional[np.ndarray]:
        if len(self.frames) < 2:
            return None
        k = min(4, len(self.frames) - 1)
        dt = max(1, self.frames[-1] - self.frames[-1 - k])
        p0 = np.array(self.cands[-1 - k].pixel_xy, dtype=np.float32)
        p1 = np.array(self.cands[-1].pixel_xy, dtype=np.float32)
        return (p1 - p0) / float(dt)

    def enter_vel_px(self) -> Optional[np.ndarray]:
        if len(self.frames) < 2:
            return None
        k = min(4, len(self.frames) - 1)
        dt = max(1, self.frames[k] - self.frames[0])
        p0 = np.array(self.cands[0].pixel_xy, dtype=np.float32)
        p1 = np.array(self.cands[k].pixel_xy, dtype=np.float32)
        return (p1 - p0) / float(dt)


def compute_median_background(
    video_path: str,
    projector: PitchProjector,
    n_samples: int = 21,
) -> np.ndarray:
    """Estimate static pitch background via temporal median across evenly spaced frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for background model: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(0, total - 1), min(n_samples, max(1, total)), dtype=int)
    samples = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            samples.append(projector.undistort_frame(fr))
    cap.release()
    if not samples:
        raise RuntimeError(f"Failed to sample frames for background model: {video_path}")
    return np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)


def measure_patch_fg_motion(
    frame: np.ndarray,
    prev_gray: Optional[np.ndarray],
    bg_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float]:
    """Measure foreground difference vs. static median background & frame-to-frame motion inside a candidate box."""
    h, w = frame.shape[:2]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    # Use core 75% of bbox so adjacent player limbs/shadows at the rim don't fake foreground energy
    ix1 = max(0, int(round(x1 + 0.125 * bw)))
    iy1 = max(0, int(round(y1 + 0.125 * bh)))
    ix2 = min(w, int(round(x2 - 0.125 * bw)))
    iy2 = min(h, int(round(y2 - 0.125 * bh)))
    if ix2 <= ix1 + 1 or iy2 <= iy1 + 1:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w, max(ix1 + 2, int(x2))), min(h, max(iy1 + 2, int(y2)))

    patch = frame[iy1:iy2, ix1:ix2]
    bg_patch = bg_bgr[iy1:iy2, ix1:ix2]
    if patch.size == 0:
        return 0.0, 0.0

    # Max absolute channel diff against static background
    diff_bg = np.max(np.abs(patch.astype(np.int16) - bg_patch.astype(np.int16)), axis=2)
    fg_diff = float(np.percentile(diff_bg, 75))

    temp_diff = fg_diff  # fallback on frame 0
    if prev_gray is not None:
        cur_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        prev_patch = prev_gray[iy1:iy2, ix1:ix2]
        if prev_patch.shape == cur_gray.shape:
            td = np.abs(cur_gray.astype(np.int16) - prev_patch.astype(np.int16))
            temp_diff = float(np.percentile(td, 80))

    return fg_diff, temp_diff


def _is_static_decoy(fg_diff: float, temp_diff: float) -> bool:
    """Reject detections identical to the static median background (penalty spots, cones, spare balls)."""
    return fg_diff < 20.0 and temp_diff < 16.0


def dedup_candidates(cands: list[BallCandidate], min_dist_px: float = 16.0) -> list[BallCandidate]:
    """Spatial NMS keeping highest-scoring candidate within min_dist_px."""
    if len(cands) <= 1:
        return cands
    ranked = sorted(
        cands,
        key=lambda c: (_source_priority(c.source), c.conf + 0.004 * min(c.fg_diff, 80.0)),
        reverse=True,
    )
    kept: list[BallCandidate] = []
    for c in ranked:
        if all(
            (c.pixel_xy[0] - k.pixel_xy[0]) ** 2 + (c.pixel_xy[1] - k.pixel_xy[1]) ** 2 > min_dist_px ** 2
            for k in kept
        ):
            kept.append(c)
    return kept


_dedup_candidates = dedup_candidates


def make_candidate_if_valid(
    box: np.ndarray,
    conf: float,
    source: str,
    frame: np.ndarray,
    prev_gray: Optional[np.ndarray],
    bg_bgr: np.ndarray,
    projector: PitchProjector,
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[Optional[BallCandidate], bool]:
    """Validate a raw YOLO sports-ball box; returns (candidate_or_None, was_rejected_as_static_decoy)."""
    ox, oy = offset_xy
    x1, y1, x2, y2 = float(box[0] + ox), float(box[1] + oy), float(box[2] + ox), float(box[3] + oy)
    bw, bh = x2 - x1, y2 - y1
    if bw > 95 or bh > 95 or bw < 5 or bh < 5:
        return None, False
    aspect = max(bw / max(bh, 1e-3), bh / max(bw, 1e-3))
    # Relaxed to 3.6 to keep fast motion-blurred ball streaks during hard passes/shots
    if aspect > 3.6:
        return None, False

    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    if not projector.is_in_play_area(cx, cy):
        return None, False

    fg_diff, temp_diff = measure_patch_fg_motion(frame, prev_gray, bg_bgr, x1, y1, x2, y2)
    if _is_static_decoy(fg_diff, temp_diff):
        return None, True

    pitch_pt = projector.clamp_to_pitch(
        projector.pixel_to_pitch(np.array([[cx, cy]], dtype=np.float32))[0],
        margin_m=1.5,
    )
    return (
        BallCandidate(
            pixel_xy=(cx, cy),
            pitch_xy=(float(pitch_pt[0]), float(pitch_pt[1])),
            conf=float(conf),
            fg_diff=fg_diff,
            temp_diff=temp_diff,
            box_wh=(bw, bh),
            source=source,
        ),
        False,
    )


def detect_ball_roi(
    model: YOLO,
    frame: np.ndarray,
    center_xy: tuple[float, float],
    projector: PitchProjector,
    device: str,
    bg_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    roi_size: int = 320,
    conf: float = 0.10,
) -> tuple[list[BallCandidate], int]:
    """Run 1:1 native-resolution ball detection on a tight ROI around the predicted ball location."""
    h, w = frame.shape[:2]
    half = roi_size // 2
    cx_i, cy_i = int(round(center_xy[0])), int(round(center_xy[1]))
    x0 = max(0, min(w - roi_size, cx_i - half))
    y0 = max(0, min(h - roi_size, cy_i - half))
    x1 = min(w, x0 + roi_size)
    y1 = min(h, y0 + roi_size)
    if x1 - x0 < 64 or y1 - y0 < 64:
        return [], 0

    crop = frame[y0:y1, x0:x1]
    res = model.predict(
        crop,
        classes=[32],
        conf=conf,
        imgsz=roi_size,
        device=device,
        verbose=False,
    )[0]

    cands: list[BallCandidate] = []
    decoys = 0
    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for box, c in zip(boxes, confs):
            cand, is_decoy = make_candidate_if_valid(
                box, float(c), "roi", frame, prev_gray, bg_bgr, projector, offset_xy=(x0, y0)
            )
            if is_decoy:
                decoys += 1
            elif cand is not None:
                cands.append(cand)
    return _dedup_candidates(cands), decoys


def detect_ball_grid_tiles(
    model: YOLO,
    frame: np.ndarray,
    projector: PitchProjector,
    device: str,
    bg_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    conf: float = 0.11,
) -> tuple[list[BallCandidate], int]:
    """Run overlapping SAHI-style grid tiling across the play area to catch tiny/far soccer balls."""
    h, w = frame.shape[:2]
    poly_xs = projector.play_poly[:, 0, 0]
    poly_ys = projector.play_poly[:, 0, 1]
    x_min = max(0, int(np.min(poly_xs)) - 20)
    x_max = min(w, int(np.max(poly_xs)) + 20)
    y_min = max(0, int(np.min(poly_ys)) - 24)
    y_max = min(h, int(np.max(poly_ys)) + 24)

    span_w = max(120, x_max - x_min)
    span_h = max(120, y_max - y_min)

    # 4 overlapping horizontal tiles x (1 or 2 vertical rows depending on play-area height)
    n_cols = 4 if span_w >= 1100 else 3
    n_rows = 2 if span_h >= 520 else 1

    tile_w = int(np.ceil(span_w / (n_cols - 0.2 * (n_cols - 1))))
    tile_h = int(np.ceil(span_h / (n_rows - 0.2 * (n_rows - 1)))) if n_rows > 1 else span_h

    xs = np.linspace(x_min, max(x_min, x_max - tile_w), n_cols).astype(int)
    ys = np.linspace(y_min, max(y_min, y_max - tile_h), n_rows).astype(int) if n_rows > 1 else [y_min]

    crops = []
    offsets = []
    for y0 in ys:
        y1 = min(h, y0 + tile_h)
        for x0 in xs:
            x1 = min(w, x0 + tile_w)
            if x1 > x0 + 64 and y1 > y0 + 64:
                crops.append(frame[y0:y1, x0:x1])
                offsets.append((int(x0), int(y0)))

    if not crops:
        return [], 0

    results = model.predict(
        crops,
        classes=[32],
        conf=conf,
        imgsz=512,
        device=device,
        verbose=False,
    )

    cands: list[BallCandidate] = []
    decoys = 0
    for res, (ox, oy) in zip(results, offsets):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for box, c in zip(boxes, confs):
            cand, is_decoy = make_candidate_if_valid(
                box, float(c), "tile", frame, prev_gray, bg_bgr, projector, offset_xy=(ox, oy)
            )
            if is_decoy:
                decoys += 1
            elif cand is not None:
                cands.append(cand)

    return _dedup_candidates(cands), decoys


def detect_ball_specialist_roi(
    spec_model: YOLO,
    frame: np.ndarray,
    center_xy: tuple[float, float],
    projector: PitchProjector,
    device: str,
    bg_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    roi_size: int = 320,
    conf: float = 0.14,
    players: Optional[list] = None,
) -> tuple[list[BallCandidate], int]:
    """Run dedicated single-class soccer-ball YOLOv9 specialist on a 1:1 ROI around predicted ball."""
    h, w = frame.shape[:2]
    half = roi_size // 2
    cx_i, cy_i = int(round(center_xy[0])), int(round(center_xy[1]))
    x0 = max(0, min(w - roi_size, cx_i - half))
    y0 = max(0, min(h - roi_size, cy_i - half))
    x1 = min(w, x0 + roi_size)
    y1 = min(h, y0 + roi_size)
    if x1 - x0 < 64 or y1 - y0 < 64:
        return [], 0

    crop = frame[y0:y1, x0:x1]
    res = spec_model.predict(
        crop,
        conf=conf,
        imgsz=roi_size,
        device=device,
        verbose=False,
    )[0]

    cands: list[BallCandidate] = []
    decoys = 0
    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for box, c in zip(boxes, confs):
            cx = float(0.5 * (box[0] + box[2]) + x0)
            cy = float(0.5 * (box[1] + box[3]) + y0)
            if _point_in_player_mask(cx, cy, players, min_inside_px=0.5):
                continue
            cand, is_decoy = make_candidate_if_valid(
                box, float(c), "yv9_roi", frame, prev_gray, bg_bgr, projector, offset_xy=(x0, y0)
            )
            if is_decoy:
                decoys += 1
            elif cand is not None:
                cands.append(cand)
    return _dedup_candidates(cands), decoys


def detect_ball_specialist_frame(
    spec_model: YOLO,
    frame: np.ndarray,
    projector: PitchProjector,
    device: str,
    bg_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    imgsz: int = 1280,
    conf: float = 0.18,
    players: Optional[list] = None,
) -> tuple[list[BallCandidate], int]:
    """Run dedicated single-class soccer-ball YOLOv9 specialist across full frame (~31ms on MPS)."""
    res = spec_model.predict(
        frame,
        conf=conf,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )[0]

    cands: list[BallCandidate] = []
    decoys = 0
    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for box, c in zip(boxes, confs):
            cx = float(0.5 * (box[0] + box[2]))
            cy = float(0.5 * (box[1] + box[3]))
            if _point_in_player_mask(cx, cy, players, min_inside_px=0.5):
                continue
            cand, is_decoy = make_candidate_if_valid(
                box, float(c), "yv9_full", frame, prev_gray, bg_bgr, projector
            )
            if is_decoy:
                decoys += 1
            elif cand is not None:
                cands.append(cand)
    return _dedup_candidates(cands), decoys


def detect_ball_specialist_tiles(
    spec_model: YOLO,
    frame: np.ndarray,
    projector: PitchProjector,
    device: str,
    bg_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    players: list,
    tile_size: int = 640,
    conf: float = 0.24,
) -> tuple[list[BallCandidate], int]:
    """Run fine-tuned indoor ball specialist on overlapping 1:1 native-resolution 640x640 play-area tiles."""
    h, w = frame.shape[:2]
    poly_xs = projector.play_poly[:, 0, 0]
    poly_ys = projector.play_poly[:, 0, 1]
    x_min = max(0, int(np.min(poly_xs)) - 20)
    x_max = min(w, int(np.max(poly_xs)) + 20)
    y_min = max(0, int(np.min(poly_ys)) - 24)
    y_max = min(h, int(np.max(poly_ys)) + 24)

    tw = min(w, tile_size)
    th = min(h, tile_size)
    span_w = max(tw, x_max - x_min)
    span_h = max(120, y_max - y_min)

    stride_x = max(160, int(tw * 0.80))
    n_cols = max(1, int(np.ceil(max(0, span_w - tw) / stride_x)) + 1)
    n_rows = 2 if span_h > int(th * 1.12) else 1

    xs = np.linspace(x_min, max(x_min, min(w - tw, x_max - tw)), n_cols).astype(int)
    if n_rows > 1:
        ys = np.linspace(y_min, max(y_min, min(h - th, y_max - th)), n_rows).astype(int)
    else:
        y0_single = max(0, min(h - th, int(round(0.5 * (y_min + y_max) - th * 0.5))))
        ys = np.array([y0_single], dtype=int)

    crops = []
    offsets = []
    seen = set()
    for y0 in ys:
        y0_i = max(0, min(h - th, int(y0)))
        for x0 in xs:
            x0_i = max(0, min(w - tw, int(x0)))
            if (x0_i, y0_i) in seen:
                continue
            seen.add((x0_i, y0_i))
            crops.append(frame[y0_i : y0_i + th, x0_i : x0_i + tw])
            offsets.append((x0_i, y0_i))

    if not crops:
        return [], 0

    results = spec_model.predict(
        crops,
        conf=conf,
        imgsz=tile_size,
        device=device,
        verbose=False,
    )

    cands: list[BallCandidate] = []
    decoys = 0
    for res, (ox, oy) in zip(results, offsets):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for box, c in zip(boxes, confs):
            cx = float(0.5 * (box[0] + box[2]) + ox)
            cy = float(0.5 * (box[1] + box[3]) + oy)
            if _point_in_player_mask(cx, cy, players, min_inside_px=0.5):
                continue
            cand, is_decoy = make_candidate_if_valid(
                box, float(c), "yv9_tile", frame, prev_gray, bg_bgr, projector, offset_xy=(ox, oy)
            )
            if is_decoy:
                decoys += 1
            elif cand is not None:
                cands.append(cand)

    return _dedup_candidates(cands), decoys


def detect_ball_wasb_roi(
    wasb_det,
    f_prev: np.ndarray,
    f_cur: np.ndarray,
    f_next: np.ndarray,
    center_xy: tuple[float, float],
    projector: PitchProjector,
    bg_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    players: list,
    score_thresh: float = 0.48,
) -> tuple[list[BallCandidate], int]:
    """Run 3-frame temporal WASB-SBDT HRNet on a 1:1 native-res 512x288 crop around predicted ball."""
    h, w = f_cur.shape[:2]
    crop_w, crop_h = min(w, 512), min(h, 288)
    cx_i, cy_i = int(round(center_xy[0])), int(round(center_xy[1]))
    x0 = max(0, min(w - crop_w, cx_i - crop_w // 2))
    y0 = max(0, min(h - crop_h, cy_i - crop_h // 2))
    x1, y1 = x0 + crop_w, y0 + crop_h

    peaks = wasb_det.detect_triplet_batch(
        [(f_prev[y0:y1, x0:x1], f_cur[y0:y1, x0:x1], f_next[y0:y1, x0:x1])],
        offsets_xy=[(float(x0), float(y0))],
        score_thresh=score_thresh,
        max_peaks=3,
    )[0]

    cands: list[BallCandidate] = []
    decoys = 0
    for cx, cy, prob in peaks:
        if not projector.is_in_play_area(cx, cy):
            continue
        if _point_in_player_upper_body(cx, cy, players, upper_frac=0.72):
            continue
        fg_diff, temp_diff = measure_patch_fg_motion(
            f_cur, prev_gray, bg_bgr, cx - 8.0, cy - 8.0, cx + 8.0, cy + 8.0
        )
        if _is_static_decoy(fg_diff, temp_diff):
            decoys += 1
            continue
        pitch_pt = projector.clamp_to_pitch(
            projector.pixel_to_pitch(np.array([[cx, cy]], dtype=np.float32))[0],
            margin_m=1.5,
        )
        cands.append(
            BallCandidate(
                pixel_xy=(cx, cy),
                pitch_xy=(float(pitch_pt[0]), float(pitch_pt[1])),
                conf=min(0.88, float(prob)),
                fg_diff=fg_diff,
                temp_diff=temp_diff,
                box_wh=(16.0, 16.0),
                source="wasb_roi",
            )
        )
    return _dedup_candidates(cands), decoys


def detect_ball_wasb_tiles(
    wasb_det,
    f_prev: np.ndarray,
    f_cur: np.ndarray,
    f_next: np.ndarray,
    projector: PitchProjector,
    bg_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    players: list,
    score_thresh: float = 0.62,
) -> tuple[list[BallCandidate], int]:
    """Run batched 3-frame temporal WASB-SBDT HRNet on overlapping 720x405 play-area tiles."""
    h, w = f_cur.shape[:2]
    poly_xs = projector.play_poly[:, 0, 0]
    poly_ys = projector.play_poly[:, 0, 1]
    x_min = max(0, int(np.min(poly_xs)) - 24)
    x_max = min(w, int(np.max(poly_xs)) + 24)
    y_min = max(0, int(np.min(poly_ys)) - 24)
    y_max = min(h, int(np.max(poly_ys)) + 24)

    span_w = max(256, x_max - x_min)
    span_h = max(180, y_max - y_min)
    tile_w = min(w, 720)
    tile_h = min(h, 405)

    n_cols = max(1, int(np.ceil((span_w - 120) / max(1, tile_w - 120))))
    n_rows = 2 if span_h > int(tile_h * 1.15) else 1
    xs = np.linspace(x_min, max(x_min, x_max - tile_w), n_cols).astype(int)
    ys = np.linspace(y_min, max(y_min, y_max - tile_h), n_rows).astype(int) if n_rows > 1 else [max(0, min(h - tile_h, y_min))]

    triplets = []
    offsets = []
    for y0 in ys:
        y0_i = max(0, min(h - tile_h, int(y0)))
        y1_i = min(h, y0_i + tile_h)
        for x0 in xs:
            x0_i = max(0, min(w - tile_w, int(x0)))
            x1_i = min(w, x0_i + tile_w)
            triplets.append((f_prev[y0_i:y1_i, x0_i:x1_i], f_cur[y0_i:y1_i, x0_i:x1_i], f_next[y0_i:y1_i, x0_i:x1_i]))
            offsets.append((float(x0_i), float(y0_i)))

    if not triplets:
        return [], 0

    batch_peaks = wasb_det.detect_triplet_batch(
        triplets,
        offsets_xy=offsets,
        score_thresh=score_thresh,
        max_peaks=2,
    )

    cands: list[BallCandidate] = []
    decoys = 0
    for peaks in batch_peaks:
        for cx, cy, prob in peaks:
            if not projector.is_in_play_area(cx, cy):
                continue
            if _point_in_player_upper_body(cx, cy, players, upper_frac=0.72):
                continue
            fg_diff, temp_diff = measure_patch_fg_motion(
                f_cur, prev_gray, bg_bgr, cx - 8.0, cy - 8.0, cx + 8.0, cy + 8.0
            )
            if _is_static_decoy(fg_diff, temp_diff):
                decoys += 1
                continue
            # Wide-area WASB scan requires tangible motion or strong foreground contrast
            if temp_diff < 12.0 and fg_diff < 28.0:
                continue
            pitch_pt = projector.clamp_to_pitch(
                projector.pixel_to_pitch(np.array([[cx, cy]], dtype=np.float32))[0],
                margin_m=1.5,
            )
            cands.append(
                BallCandidate(
                    pixel_xy=(cx, cy),
                    pitch_xy=(float(pitch_pt[0]), float(pitch_pt[1])),
                    conf=min(0.85, float(prob)),
                    fg_diff=fg_diff,
                    temp_diff=temp_diff,
                    box_wh=(16.0, 16.0),
                    source="wasb_tile",
                )
            )
    return _dedup_candidates(cands), decoys


def detect_motion_blob_candidates(
    frame: np.ndarray,
    prev_gray: Optional[np.ndarray],
    bg_bgr: np.ndarray,
    pred_xy: tuple[float, float],
    search_radius: float,
    players: list,
    projector: PitchProjector,
) -> list[BallCandidate]:
    """Pure-CV moving-blob rescue inside a predicted search window when YOLO misses extreme motion blur."""
    if prev_gray is None:
        return []
    h, w = frame.shape[:2]
    r = int(round(search_radius))
    cx_p, cy_p = int(round(pred_xy[0])), int(round(pred_xy[1]))
    x0 = max(0, cx_p - r)
    y0 = max(0, cy_p - r)
    x1 = min(w, cx_p + r)
    y1 = min(h, cy_p + r)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return []

    patch = frame[y0:y1, x0:x1]
    bg_patch = bg_bgr[y0:y1, x0:x1]
    cur_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    p_gray = prev_gray[y0:y1, x0:x1]

    diff_bg = np.max(np.abs(patch.astype(np.int16) - bg_patch.astype(np.int16)), axis=2)
    diff_t = np.abs(cur_gray.astype(np.int16) - p_gray.astype(np.int16))

    mask = ((diff_bg >= 28) & (diff_t >= 18)).astype(np.uint8) * 255

    # Mask out player bodies using segmentation contours (keeps area outside bodies & near ground clean)
    for p in players:
        bx1, by1, bx2, by2 = p.bbox
        if bx2 < x0 or bx1 > x1 or by2 < y0 or by1 > y1:
            continue
        if p.mask_poly is not None and len(p.mask_poly) >= 4:
            shifted = (p.mask_poly - np.array([[x0, y0]], dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(mask, [shifted], 0)
        else:
            # Fallback: mask upper 82% of player box (keeps feet/ground dribble area searchable)
            rx1 = max(0, int(bx1) - x0)
            ry1 = max(0, int(by1) - y0)
            rx2 = min(x1 - x0, int(bx2) - x0)
            ry2 = min(y1 - y0, int(by1 + 0.82 * (by2 - by1)) - y0)
            if rx2 > rx1 and ry2 > ry1:
                mask[ry1:ry2, rx1:rx2] = 0

    # Clean pixel speckle
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs: list[tuple[float, BallCandidate]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 18 or area > 850 or bw > 60 or bh > 60 or bw < 4 or bh < 4:
            continue
        aspect = max(bw / max(bh, 1), bh / max(bw, 1))
        if aspect > 4.2:
            continue
        fill_ratio = area / float(max(1, bw * bh))
        if fill_ratio < 0.28:
            continue

        lx, ly = float(centroids[lbl][0]), float(centroids[lbl][1])
        gx, gy = x0 + lx, y0 + ly
        if not projector.is_in_play_area(gx, gy):
            continue

        bx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        by0 = int(stats[lbl, cv2.CC_STAT_TOP])
        fg_val = float(np.percentile(diff_bg[by0 : by0 + bh, bx0 : bx0 + bw], 80))
        td_val = float(np.percentile(diff_t[by0 : by0 + bh, bx0 : bx0 + bw], 80))
        dist = float(np.hypot(gx - pred_xy[0], gy - pred_xy[1]))
        if dist > search_radius:
            continue

        pitch_pt = projector.clamp_to_pitch(
            projector.pixel_to_pitch(np.array([[gx, gy]], dtype=np.float32))[0],
            margin_m=1.5,
        )
        # Prefer blobs close to prediction with strong foreground/motion contrast
        rank_score = (fg_val + td_val) / (1.0 + 0.03 * dist)
        blobs.append(
            (
                rank_score,
                BallCandidate(
                    pixel_xy=(gx, gy),
                    pitch_xy=(float(pitch_pt[0]), float(pitch_pt[1])),
                    conf=0.11,
                    fg_diff=fg_val,
                    temp_diff=td_val,
                    box_wh=(float(bw), float(bh)),
                    source="motion_blob",
                ),
            )
        )

    blobs.sort(key=lambda item: item[0], reverse=True)
    return [b for _, b in blobs[:2]]


def _suppress_static_hotspots(
    candidates_per_frame: list[list[BallCandidate]],
    cell_px: float = 12.0,
) -> tuple[list[list[BallCandidate]], int]:
    """Post-pass safety net: drop spatial clusters that fire persistently in one spot with minimal motion."""
    n_frames = len(candidates_per_frame)
    if n_frames < 30:
        return candidates_per_frame, 0

    bin_entries: dict[tuple[int, int], list[BallCandidate]] = {}
    for cands in candidates_per_frame:
        for c in cands:
            if c.source == "motion_blob":
                continue
            key = (int(c.pixel_xy[0] // cell_px), int(c.pixel_xy[1] // cell_px))
            bin_entries.setdefault(key, []).append(c)

    min_persist = max(25, int(0.20 * n_frames))
    bad_centers: list[tuple[float, float]] = []
    for _key, items in bin_entries.items():
        if len(items) >= min_persist:
            med_motion = float(np.median([it.temp_diff for it in items]))
            if med_motion < 15.0:
                mx = float(np.median([it.pixel_xy[0] for it in items]))
                my = float(np.median([it.pixel_xy[1] for it in items]))
                bad_centers.append((mx, my))

    if not bad_centers:
        return candidates_per_frame, 0

    removed = 0
    cleaned: list[list[BallCandidate]] = []
    for cands in candidates_per_frame:
        keep = []
        for c in cands:
            if any(
                (c.pixel_xy[0] - bx) ** 2 + (c.pixel_xy[1] - by) ** 2 <= 18.0 ** 2
                for bx, by in bad_centers
            ):
                removed += 1
                continue
            keep.append(c)
        cleaned.append(keep)
    return cleaned, removed


def solve_global_ball_trajectory(
    candidates_per_frame: list[list[BallCandidate]],
    projector: PitchProjector,
    eff_fps: float,
    max_gap: int = 24,
) -> tuple[list[Optional[tuple[tuple[float, float], tuple[float, float], float, bool]]], dict[str, int]]:
    """
    Build velocity-consistent micro-tracklets from all frame candidates, run offline global DAG
    Dynamic Programming (Viterbi) to pick the globally optimal ball path, bridge short/medium gaps
    with clamped Hermite/parabolic trajectories, and lightly smooth continuous segments.

    Returns:
      - list of Optional[(pixel_xy, pitch_xy, conf, is_interpolated)] aligned with frames
      - diagnostics dict
    """
    n_frames = len(candidates_per_frame)
    if n_frames == 0:
        return [], {"hotspot_removed": 0, "tracklets_built": 0, "tracklets_linked": 0}

    cleaned_cands, hotspot_removed = _suppress_static_hotspots(candidates_per_frame)

    # 1) Build micro-tracklets greedily across dt <= 3 frames with strict speed gates
    active: list[_Tracklet] = []
    finished: list[_Tracklet] = []
    next_tid = 1

    max_px_per_frame = 68.0 * (30.0 / max(eff_fps, 15.0))
    max_mps = 34.0  # ~122 km/h hard shot upper bound

    for f_idx, cands in enumerate(cleaned_cands):
        # Retire tracklets stale by > 3 frames
        still_active: list[_Tracklet] = []
        for tr in active:
            if f_idx - tr.end_f > 3:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        if not cands:
            continue

        # Cap candidates per frame to top 6 (prefer YOLO > WASB > motion_blob)
        cands_sorted = sorted(
            cands,
            key=lambda c: (_source_priority(c.source), c.conf + 0.005 * min(c.fg_diff, 80.0)),
            reverse=True,
        )[:6]

        # Match existing active tracklets to current frame candidates (nearest velocity-predicted match)
        pairs: list[tuple[float, int, int]] = []  # (cost, active_idx, cand_idx)
        for ti, tr in enumerate(active):
            dt = f_idx - tr.end_f
            if dt <= 0:
                continue
            vel = tr.exit_vel_px()
            pred_px = tr.end_px + (vel * dt if vel is not None else 0.0)
            last_px = tr.end_px
            last_pitch = tr.end_pitch
            dt_s = dt / max(eff_fps, 1.0)
            for ci, c in enumerate(cands_sorted):
                c_px = np.array(c.pixel_xy, dtype=np.float32)
                c_pitch = np.array(c.pitch_xy, dtype=np.float32)
                d_last = float(np.linalg.norm(c_px - last_px))
                d_pred = float(np.linalg.norm(c_px - pred_px))
                d_pitch = float(np.linalg.norm(c_pitch - last_pitch))
                if d_last > max_px_per_frame * dt and d_pred > max_px_per_frame * 0.85 * dt:
                    continue
                if d_pitch / dt_s > max_mps:
                    continue
                # Cost favors close match to velocity prediction & crisp detector hits
                src_pen = 18.0 if c.source == "motion_blob" else (4.0 if c.source in ("wasb_roi", "wasb_tile") else 0.0)
                cost = d_pred + 0.35 * d_last - 25.0 * c.conf + src_pen
                pairs.append((cost, ti, ci))

        pairs.sort(key=lambda x: x[0])
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _cost, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            active[ti].frames.append(f_idx)
            active[ti].cands.append(cands_sorted[ci])
            used_t.add(ti)
            used_c.add(ci)

        # Spawn new tracklets for unmatched learned candidates (never spawn from isolated motion_blob)
        for ci, c in enumerate(cands_sorted):
            if ci in used_c or c.source == "motion_blob":
                continue
            active.append(_Tracklet(tid=next_tid, frames=[f_idx], cands=[c]))
            next_tid += 1

    all_tracklets = finished + active

    # 2) Score each tracklet (long, moving, high-confidence learned tracklets dominate)
    wasb_sources = {"wasb_roi", "wasb_tile"}
    valid_tracklets: list[_Tracklet] = []
    for tr in all_tracklets:
        learned_hits = [c for c in tr.cands if c.source != "motion_blob"]
        if not learned_hits:
            continue
        # Drop pure single-frame ultra-low-confidence blips
        if len(learned_hits) == 1:
            h0 = learned_hits[0]
            if h0.source in wasb_sources:
                # Reject isolated 1-frame WASB shoe flickers unless high-confidence & moving
                if h0.conf < 0.72 or h0.temp_diff < 20.0:
                    continue
            elif h0.conf < 0.16 and h0.fg_diff < 32.0:
                continue

        pts = np.array([c.pixel_xy for c in tr.cands], dtype=np.float32)
        travel_px = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0
        span_px = float(np.linalg.norm(pts[-1] - pts[0])) if len(pts) > 1 else 0.0

        s = 0.0
        for c in tr.cands:
            if c.source == "motion_blob":
                s += 0.25
            elif c.source in wasb_sources:
                s += 0.55 + 1.55 * c.conf + 0.012 * min(c.fg_diff, 80.0) + 0.014 * min(c.temp_diff, 50.0)
            else:
                s += 0.65 + 2.0 * c.conf + 0.012 * min(c.fg_diff, 80.0) + 0.012 * min(c.temp_diff, 50.0)
        # Reward sustained coherent tracks and real displacement
        s += 0.55 * len(learned_hits) + 0.015 * min(travel_px, 400.0)
        if len(tr.cands) >= 3 and span_px < 6.0 and float(np.median([c.temp_diff for c in tr.cands])) < 12.0:
            s *= 0.25  # Penalize stationary flicker / standing-shoe clusters
        tr.score = s
        valid_tracklets.append(tr)

    valid_tracklets.sort(key=lambda t: (t.start_f, t.end_f))
    m = len(valid_tracklets)
    if m == 0:
        return [None] * n_frames, {"hotspot_removed": hotspot_removed, "tracklets_built": 0, "tracklets_linked": 0}

    # 3) Global DAG Dynamic Programming (Viterbi) across tracklets
    dp = [tr.score for tr in valid_tracklets]
    parent = [-1] * m

    max_link_gap = max(45, int(round(eff_fps * 2.2)))
    max_bridge_px_per_f = 92.0 * (30.0 / max(eff_fps, 15.0))
    max_bridge_mps = 38.0

    for j in range(m):
        tj = valid_tracklets[j]
        enter_vj = tj.enter_vel_px()
        for i in range(j):
            ti = valid_tracklets[i]
            gap = tj.start_f - ti.end_f
            if gap <= 0:
                continue

            if gap <= max_link_gap:
                d_px = float(np.linalg.norm(tj.start_px - ti.end_px))
                d_pitch = float(np.linalg.norm(tj.start_pitch - ti.end_pitch))
                dt_s = gap / max(eff_fps, 1.0)
                req_px_f = d_px / float(gap)
                req_mps = d_pitch / dt_s

                if req_px_f > max_bridge_px_per_f or req_mps > max_bridge_mps:
                    # Physically impossible jump over a short gap -> disallow edge
                    continue

                bridge_v = (tj.start_px - ti.end_px) / float(gap)
                exit_vi = ti.exit_vel_px()
                smooth_penalty = 0.0
                if exit_vi is not None:
                    smooth_penalty += 0.04 * float(np.linalg.norm(bridge_v - exit_vi))
                if enter_vj is not None:
                    smooth_penalty += 0.04 * float(np.linalg.norm(bridge_v - enter_vj))

                # Small gap penalty + velocity consistency cost
                trans = -0.06 * gap - 0.008 * d_px - smooth_penalty
                cand_score = dp[i] + trans + tj.score
            else:
                # Allow clean re-acquisition after a long occlusion (> 2.2s) with a fixed restart penalty
                cand_score = dp[i] - 3.5 + tj.score

            if cand_score > dp[j]:
                dp[j] = cand_score
                parent[j] = i

    best_end = int(np.argmax(dp))
    chain_idxs: list[int] = []
    cur = best_end
    while cur != -1:
        chain_idxs.append(cur)
        cur = parent[cur]
    chain_idxs.reverse()
    chosen_tracklets = [valid_tracklets[k] for k in chain_idxs]

    # 4) Populate frame array from winning tracklets
    raw_px: list[Optional[np.ndarray]] = [None] * n_frames
    raw_conf: list[float] = [0.0] * n_frames
    is_interp: list[bool] = [True] * n_frames

    for tr in chosen_tracklets:
        for f_idx, c in zip(tr.frames, tr.cands):
            raw_px[f_idx] = np.array(c.pixel_xy, dtype=np.float32)
            raw_conf[f_idx] = float(c.conf)
            is_interp[f_idx] = (c.source == "motion_blob")

    # 5) Bridge gaps between confirmed observations using clamped cubic Hermite / parabolic trajectory
    obs_idxs = [i for i in range(n_frames) if raw_px[i] is not None]
    for idx_pos in range(len(obs_idxs) - 1):
        a = obs_idxs[idx_pos]
        b = obs_idxs[idx_pos + 1]
        gap = b - a
        if gap <= 1 or gap > max_gap:
            continue

        pa = raw_px[a]
        pb = raw_px[b]
        assert pa is not None and pb is not None
        chord = pb - pa
        dist_px = float(np.linalg.norm(chord))
        if dist_px > max_bridge_px_per_f * gap:
            continue

        # Estimate entry velocity at a and exit velocity at b from neighboring observed points
        va = np.zeros(2, dtype=np.float32)
        vb = np.zeros(2, dtype=np.float32)
        if idx_pos > 0 and (a - obs_idxs[idx_pos - 1]) <= 4:
            a_prev = obs_idxs[idx_pos - 1]
            va = (pa - raw_px[a_prev]) / float(a - a_prev)
        else:
            va = chord / float(gap)

        if idx_pos + 2 < len(obs_idxs) and (obs_idxs[idx_pos + 2] - b) <= 4:
            b_next = obs_idxs[idx_pos + 2]
            vb = (raw_px[b_next] - pb) / float(b_next - b)
        else:
            vb = chord / float(gap)

        # Clamp tangent magnitudes so Hermite spline never overshoots wildly on bounces
        max_tang = max(18.0, 1.45 * (dist_px / float(gap)))
        for vec in (va, vb):
            nrm = float(np.linalg.norm(vec))
            if nrm > max_tang:
                vec *= max_tang / nrm

        m0 = va * float(gap)
        m1 = vb * float(gap)
        for k in range(a + 1, b):
            t = (k - a) / float(gap)
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            px = h00 * pa + h10 * m0 + h01 * pb + h11 * m1
            raw_px[k] = px.astype(np.float32)
            raw_conf[k] = 0.0
            is_interp[k] = True

    # 6) Light velocity-preserving 3-point smoothing on continuous segments (reduces sub-pixel box jitter)
    smooth_px = list(raw_px)
    i = 0
    while i < n_frames:
        if raw_px[i] is None:
            i += 1
            continue
        j = i
        while j < n_frames and raw_px[j] is not None:
            j += 1
        # Segment is [i, j)
        if j - i >= 4:
            for k in range(i + 1, j - 1):
                p_prev, p_cur, p_next = raw_px[k - 1], raw_px[k], raw_px[k + 1]
                # Preserve sharp kick/bounce corners (only smooth if turning angle isn't sharp)
                v1 = p_cur - p_prev
                v2 = p_next - p_cur
                if float(np.linalg.norm(v1 - v2)) < 28.0:
                    smooth_px[k] = (0.20 * p_prev + 0.60 * p_cur + 0.20 * p_next).astype(np.float32)
        i = j

    # Convert to final (pixel_xy, pitch_xy, conf, is_interpolated) list
    output: list[Optional[tuple[tuple[float, float], tuple[float, float], float, bool]]] = []
    for k in range(n_frames):
        px = smooth_px[k]
        if px is None:
            output.append(None)
            continue
        pitch_pt = projector.clamp_to_pitch(
            projector.pixel_to_pitch(np.array([px], dtype=np.float32))[0],
            margin_m=1.5,
        )
        output.append(
            (
                (float(px[0]), float(px[1])),
                (float(pitch_pt[0]), float(pitch_pt[1])),
                float(raw_conf[k]),
                bool(is_interp[k]),
            )
        )

    diags = {
        "hotspot_removed": hotspot_removed,
        "tracklets_built": m,
        "tracklets_linked": len(chosen_tracklets),
    }
    return output, diags
