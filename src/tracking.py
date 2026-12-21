"""YOLO11-seg + BoT-SORT player tracking, tiled ball detection with Kalman filtering, Re-ID stitching, and team clustering."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from ultralytics import YOLO

from src.ball_tracker import (
    BallCandidate,
    compute_median_background,
    dedup_candidates,
    detect_ball_grid_tiles,
    detect_ball_roi,
    detect_ball_specialist_frame,
    detect_ball_specialist_roi,
    detect_ball_specialist_tiles,
    detect_ball_wasb_roi,
    detect_ball_wasb_tiles,
    detect_motion_blob_candidates,
    make_candidate_if_valid,
    solve_global_ball_trajectory,
)
from src.calibration import PitchProjector
from src.reid import (
    assign_player_codes,
    extract_reid_embedding,
    extract_team_feature,
    save_player_avatars,
    stitch_tracklets,
)
from src.tapnext_bridger import TAPNextGapBridger
from src.wasb_detector import WASBSoccerBallDetector


@dataclass
class PlayerDetection:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    conf: float
    foot_px: tuple[float, float]
    pitch_xy: tuple[float, float]
    team: int = -1  # 0 (Team A / Purple) or 1 (Team B / Stripes)
    code: str = ""  # Clean badge label: A1..A6, B1..B6
    mask_poly: Optional[np.ndarray] = None  # Simplified Nx2 segmentation contour for glowing outlines


@dataclass
class BallState:
    pixel_xy: tuple[float, float]
    pitch_xy: tuple[float, float]
    conf: float
    is_interpolated: bool = False


@dataclass
class FrameTrackData:
    frame_idx: int
    timestamp_s: float
    players: list[PlayerDetection] = field(default_factory=list)
    ball: Optional[BallState] = None


def _select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BallKalmanFilter:
    """Constant-velocity 2D Kalman filter in pixel space used as an online ROI-steering hint."""

    def __init__(self, dt: float) -> None:
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 25.0
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10.0
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 100.0
        self.initialized = False
        self.missed_frames = 0

    def peek_next(self) -> Optional[tuple[float, float]]:
        """Non-mutating 1-step prediction to aim ROI crop / motion-blob search before calling update()."""
        if not self.initialized:
            return None
        pred = self.kf.transitionMatrix @ self.kf.statePost
        return (float(pred[0, 0]), float(pred[1, 0]))

    def predict(self) -> Optional[np.ndarray]:
        if not self.initialized:
            return None
        pred = self.kf.predict()
        return pred[:2].reshape(2)

    def update(self, meas_xy: Optional[np.ndarray], max_jump_px: float = 240.0) -> Optional[np.ndarray]:
        pred = self.predict()
        if meas_xy is not None:
            meas = np.asarray(meas_xy, dtype=np.float32).reshape(2, 1)
            if not self.initialized:
                self.kf.statePost = np.array([[meas[0, 0]], [meas[1, 0]], [0.0], [0.0]], dtype=np.float32)
                self.initialized = True
                self.missed_frames = 0
                return meas.reshape(2)
            dist = float(np.linalg.norm(meas.reshape(2) - pred))
            gate = max_jump_px * (1.0 + 0.35 * min(self.missed_frames, 10))
            if dist <= gate or self.missed_frames >= 10:
                if dist > gate:
                    self.kf.statePost = np.array([[meas[0, 0]], [meas[1, 0]], [0.0], [0.0]], dtype=np.float32)
                else:
                    self.kf.correct(meas)
                self.missed_frames = 0
                return self.kf.statePost[:2].reshape(2)

        self.missed_frames += 1
        if self.initialized and self.missed_frames <= 8:
            self.kf.statePost[2:, 0] *= 0.90
            return self.kf.statePost[:2].reshape(2)
        return None

    def nudge_last(self, meas_xy: np.ndarray, max_jump_px: float = 200.0) -> None:
        """Retroactively refine the previous frame's state when 3-frame WASB rescues a missed frame."""
        meas = np.asarray(meas_xy, dtype=np.float32).reshape(2, 1)
        if not self.initialized:
            self.kf.statePost = np.array([[meas[0, 0]], [meas[1, 0]], [0.0], [0.0]], dtype=np.float32)
            self.initialized = True
            self.missed_frames = 0
            return
        cur_pos = self.kf.statePost[:2].reshape(2)
        dist = float(np.linalg.norm(meas.reshape(2) - cur_pos))
        if dist <= max_jump_px:
            self.kf.correct(meas)
            self.missed_frames = 0
        elif self.missed_frames >= 4:
            self.kf.statePost = np.array([[meas[0, 0]], [meas[1, 0]], [0.0], [0.0]], dtype=np.float32)
            self.missed_frames = 0


def _pick_hint_candidate(
    cands: list[BallCandidate],
    pred_xy: Optional[tuple[float, float]],
    missed_frames: int,
) -> Optional[np.ndarray]:
    """Select the best candidate to steer the live ROI hint filter (final path is solved globally offline)."""
    if not cands:
        return None
    if pred_xy is not None and missed_frames <= 8:
        px, py = pred_xy
        # Prefer candidates near prediction (real YOLO detections prioritized over motion blobs)
        best = min(
            cands,
            key=lambda c: float(np.hypot(c.pixel_xy[0] - px, c.pixel_xy[1] - py))
            - 45.0 * c.conf
            + (30.0 if c.source == "motion_blob" else 0.0),
        )
        return np.array(best.pixel_xy, dtype=np.float32)

    yolo_cands = [c for c in cands if c.source != "motion_blob"]
    if not yolo_cands:
        return None
    best = max(yolo_cands, key=lambda c: c.conf + 0.004 * min(c.fg_diff, 80.0))
    return np.array(best.pixel_xy, dtype=np.float32)


def run_tracking_pipeline(
    video_path: str,
    projector: PitchProjector,
    avatars_dir: str | Path,
    model_name: str = "yolo11m-seg.pt",
    frame_stride: int = 2,
    max_frames: Optional[int] = None,
    use_ball_tiling: bool = True,
    use_tier2: bool = True,
) -> tuple[list[FrameTrackData], dict[int, int], dict[int, str], dict[int, str], dict[str, float]]:
    """
    Track players (with segmentation masks) + ball (Tier 1 median-bg decoy filter, 1:1 ROI zoom,
    overlapping grid tiling, motion-blob rescue, offline global Viterbi DP; plus Tier 2 dedicated
    YOLOv9 soccer-ball specialist, 3-frame temporal WASB-SBDT HRNet, and Google DeepMind
    BootsTAPNext self-verified bidirectional gap bridging), cluster teams, stitch fragmented
    tracklets via Re-ID, assign clean player codes, and save avatars.
    """
    device = _select_device()
    print(f"[tracking] Loading {model_name} on device={device} ...")
    model = YOLO(model_name)

    models_dir = Path(__file__).resolve().parent.parent / "models"
    indoor_spec_path = models_dir / "indoor_ball_specialist.pt"
    yv9_path = indoor_spec_path if indoor_spec_path.exists() else (models_dir / "yolov9_soccer_ball.pt")
    is_indoor_spec = yv9_path == indoor_spec_path
    wasb_path = models_dir / "wasb_soccer_best.pth.tar"
    tapnext_path = models_dir / "bootstapnext.pth"

    spec_model: Optional[YOLO] = None
    wasb_det: Optional[WASBSoccerBallDetector] = None
    if use_tier2:
        if yv9_path.exists():
            tier_lbl = "Tier 3" if is_indoor_spec else "Tier 2"
            print(f"[tracking] {tier_lbl}: Loading soccer-ball specialist {yv9_path.name} on {device} ...")
            spec_model = YOLO(str(yv9_path))
        if wasb_path.exists():
            print(f"[tracking] Tier 2: Loading 3-frame WASB-SBDT HRNet {wasb_path.name} on {device} ...")
            wasb_det = WASBSoccerBallDetector(wasb_path, device=device)

    print("[tracking] Building temporal median background model (21 frames) for static ball-decoy rejection ...")
    bg_bgr = compute_median_background(video_path, projector, n_samples=21)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    eff_fps = raw_fps / frame_stride

    print(
        f"[tracking] Video: {width}x{height} @ {raw_fps:.2f} fps "
        f"(stride={frame_stride} -> {eff_fps:.2f} eff fps, raw_frames={total_raw})"
    )

    ball_kf = BallKalmanFilter(dt=1.0 / eff_fps)
    team_features: dict[int, list[np.ndarray]] = defaultdict(list)
    reid_embeddings: dict[int, list[np.ndarray]] = defaultdict(list)
    best_avatar_crops: dict[int, tuple[float, np.ndarray]] = {}
    frames_data: list[FrameTrackData] = []
    candidates_per_frame: list[list[BallCandidate]] = []

    prev_gray: Optional[np.ndarray] = None
    prev_prev_gray: Optional[np.ndarray] = None
    prev2_frame: Optional[np.ndarray] = None
    prev_frame: Optional[np.ndarray] = None
    prev_players: list[PlayerDetection] = []
    prev_pred_xy: Optional[tuple[float, float]] = None
    prev_missed: int = 0

    decoys_rejected = 0
    roi_hits = 0
    tile_hits = 0
    blob_hits = 0
    yv9_hits = 0
    wasb_hits = 0
    static_cell_hits: dict[tuple[int, int], int] = defaultdict(int)

    def _is_online_hotspot(c: BallCandidate) -> bool:
        if c.source == "motion_blob" or c.temp_diff >= 15.0:
            return False
        cell = (int(c.pixel_xy[0] // 12.0), int(c.pixel_xy[1] // 12.0))
        return static_cell_hits[cell] >= 15

    raw_idx = 0
    proc_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_idx % frame_stride != 0:
            raw_idx += 1
            continue
        if max_frames is not None and proc_idx >= max_frames:
            break

        frame = projector.undistort_frame(frame)
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Tier 2 streaming 3-frame WASB-SBDT rescue on frame (proc_idx - 1) using (t-2, t-1, t)
        if wasb_det is not None and prev2_frame is not None and prev_frame is not None:
            prev_cands = candidates_per_frame[proc_idx - 1]
            prev_live = [c for c in prev_cands if not _is_online_hotspot(c)]
            has_strong_yolo = any(
                c.source in ("full", "roi", "yv9_roi", "yv9_full", "yv9_tile", "tile") and c.conf >= 0.28
                for c in prev_live
            )
            if not has_strong_yolo:
                w_cands: list[BallCandidate] = []
                if prev_pred_xy is not None and prev_missed <= 10:
                    w_roi, w_dec = detect_ball_wasb_roi(
                        wasb_det,
                        prev2_frame,
                        prev_frame,
                        frame,
                        prev_pred_xy,
                        projector,
                        bg_bgr,
                        prev_prev_gray,
                        prev_players,
                        score_thresh=0.48,
                    )
                    decoys_rejected += w_dec
                    w_cands.extend(w_roi)

                has_any_learned = any(c.source != "motion_blob" for c in prev_live) or len(w_cands) > 0
                if not has_any_learned and (prev_missed <= 14 or (proc_idx - 1) % 2 == 0):
                    w_tile, wt_dec = detect_ball_wasb_tiles(
                        wasb_det,
                        prev2_frame,
                        prev_frame,
                        frame,
                        projector,
                        bg_bgr,
                        prev_prev_gray,
                        prev_players,
                        score_thresh=0.62,
                    )
                    decoys_rejected += wt_dec
                    w_cands.extend(w_tile)

                if w_cands:
                    wasb_hits += 1
                    candidates_per_frame[proc_idx - 1] = dedup_candidates(prev_cands + w_cands)
                    if ball_kf.missed_frames >= 1:
                        best_w = max(w_cands, key=lambda c: c.conf)
                        if best_w.conf >= 0.55:
                            ball_kf.nudge_last(np.array(best_w.pixel_xy, dtype=np.float32))

        # 1) Full-frame player segmentation + tracking + multi-candidate ball detection
        res = model.track(
            frame,
            persist=True,
            tracker="botsort.yaml",
            classes=[0, 32],
            conf=0.12,
            imgsz=1280,
            device=device,
            verbose=False,
        )[0]

        players: list[PlayerDetection] = []
        frame_cands: list[BallCandidate] = []

        has_masks = res.masks is not None and res.masks.xy is not None
        mask_polys = res.masks.xy if has_masks else None

        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            ids = (
                res.boxes.id.cpu().numpy().astype(int)
                if res.boxes.id is not None
                else np.full(len(boxes), -1, dtype=int)
            )

            for i, (box, cls, conf, tid) in enumerate(zip(boxes, clss, confs, ids)):
                if cls == 0 and conf >= 0.30 and tid >= 0:
                    foot_x = float(0.5 * (box[0] + box[2]))
                    foot_y = float(box[3])
                    if not projector.is_in_play_area(foot_x, foot_y):
                        continue
                    if (box[3] - box[1]) < 28:
                        continue

                    poly_simplified: Optional[np.ndarray] = None
                    if mask_polys is not None and i < len(mask_polys) and len(mask_polys[i]) >= 4:
                        raw_poly = mask_polys[i].astype(np.float32)
                        eps = max(1.5, 0.008 * cv2.arcLength(raw_poly, True))
                        approx = cv2.approxPolyDP(raw_poly, eps, True).reshape(-1, 2)
                        if len(approx) >= 4:
                            poly_simplified = approx

                    pitch_pt = projector.pixel_to_pitch(np.array([[foot_x, foot_y]], dtype=np.float32))[0]
                    pitch_pt = projector.clamp_to_pitch(pitch_pt, margin_m=2.0)

                    players.append(
                        PlayerDetection(
                            track_id=int(tid),
                            bbox=box.astype(np.float32),
                            conf=float(conf),
                            foot_px=(foot_x, foot_y),
                            pitch_xy=(float(pitch_pt[0]), float(pitch_pt[1])),
                            mask_poly=poly_simplified,
                        )
                    )

                    # Extract clean mask-aware team + Re-ID descriptors every 3 frames
                    if proc_idx % 3 == 0:
                        tf = extract_team_feature(frame, box, poly_simplified)
                        if tf is not None:
                            team_features[int(tid)].append(tf)
                        emb = extract_reid_embedding(frame, box, poly_simplified)
                        if emb is not None:
                            reid_embeddings[int(tid)].append(emb)

                    # Keep sharpest, largest, unclipped avatar crop for live Player Cards
                    if proc_idx % 5 == 0:
                        bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                        margin_ok = box[0] > 8 and box[2] < width - 8 and box[1] > 8
                        score = float(conf) * np.sqrt(max(bw * bh, 1.0)) * (1.25 if margin_ok else 0.7)
                        prev = best_avatar_crops.get(int(tid))
                        if prev is None or score > prev[0]:
                            pad_x, pad_y = int(bw * 0.12), int(bh * 0.08)
                            ax1 = max(0, int(box[0]) - pad_x)
                            ay1 = max(0, int(box[1]) - pad_y)
                            ax2 = min(width, int(box[2]) + pad_x)
                            ay2 = min(height, int(box[3]) + pad_y)
                            if ax2 > ax1 + 12 and ay2 > ay1 + 20:
                                best_avatar_crops[int(tid)] = (score, frame[ay1:ay2, ax1:ax2].copy())

                elif cls == 32:
                    cand, is_decoy = make_candidate_if_valid(
                        box, float(conf), "full", frame, prev_gray, bg_bgr, projector
                    )
                    if is_decoy:
                        decoys_rejected += 1
                    elif cand is not None:
                        frame_cands.append(cand)

        # Update online low-motion cell hit counter (catches swaying net decoys before post-pass)
        for c in frame_cands:
            if c.temp_diff < 15.0:
                static_cell_hits[(int(c.pixel_xy[0] // 12.0), int(c.pixel_xy[1] // 12.0))] += 1

        # 2) 1:1 native-resolution ROI zoom around predicted ball location if full-frame missed near prediction
        pred_xy = ball_kf.peek_next()
        cur_missed_before = ball_kf.missed_frames
        live_cands = [c for c in frame_cands if not _is_online_hotspot(c)]
        has_near_pred = (
            pred_xy is not None
            and any(
                np.hypot(c.pixel_xy[0] - pred_xy[0], c.pixel_xy[1] - pred_xy[1]) <= 95.0
                for c in live_cands
            )
        )
        if pred_xy is not None and ball_kf.missed_frames <= 6 and not has_near_pred:
            roi_cands, roi_dec = detect_ball_roi(
                model, frame, pred_xy, projector, device, bg_bgr, prev_gray, roi_size=320, conf=0.10
            )
            decoys_rejected += roi_dec
            if roi_cands:
                roi_hits += 1
                frame_cands.extend(roi_cands)

            # Tier 2: dedicated soccer-ball YOLOv9 specialist on 1:1 ROI
            live_cands = [c for c in frame_cands if not _is_online_hotspot(c)]
            has_near_pred = any(
                np.hypot(c.pixel_xy[0] - pred_xy[0], c.pixel_xy[1] - pred_xy[1]) <= 95.0
                for c in live_cands
            )
            if not has_near_pred and spec_model is not None:
                yv9_cands, yv9_dec = detect_ball_specialist_roi(
                    spec_model,
                    frame,
                    pred_xy,
                    projector,
                    device,
                    bg_bgr,
                    prev_gray,
                    roi_size=480 if is_indoor_spec else 320,
                    conf=0.18 if is_indoor_spec else 0.14,
                    players=players,
                )
                decoys_rejected += yv9_dec
                if yv9_cands:
                    yv9_hits += 1
                    frame_cands.extend(yv9_cands)

        # 3) Tier 2/3 full-frame specialist + 1:1 native 640x640 specialist tiles + Tier 1 COCO grid tiles
        live_cands = [c for c in frame_cands if not _is_online_hotspot(c)]
        if not live_cands and spec_model is not None:
            yv9_full, yv9_fdec = detect_ball_specialist_frame(
                spec_model,
                frame,
                projector,
                device,
                bg_bgr,
                prev_gray,
                imgsz=1280,
                conf=0.22 if is_indoor_spec else 0.18,
                players=players,
            )
            decoys_rejected += yv9_fdec
            if yv9_full:
                yv9_hits += 1
                frame_cands.extend(yv9_full)

        live_cands = [c for c in frame_cands if not _is_online_hotspot(c)]
        has_strong_or_coco = any(
            c.source in ("full", "roi", "yv9_roi") or c.conf >= 0.38 for c in live_cands
        )
        if not has_strong_or_coco and use_ball_tiling:
            run_tiles = ball_kf.missed_frames <= 14 or (proc_idx % 2 == 0)
            if run_tiles:
                if is_indoor_spec and spec_model is not None:
                    sp_tile_cands, sp_tile_dec = detect_ball_specialist_tiles(
                        spec_model,
                        frame,
                        projector,
                        device,
                        bg_bgr,
                        prev_gray,
                        players,
                        tile_size=640,
                        conf=0.24,
                    )
                    decoys_rejected += sp_tile_dec
                    if sp_tile_cands:
                        yv9_hits += 1
                        frame_cands.extend(sp_tile_cands)

                live_cands = [c for c in frame_cands if not _is_online_hotspot(c)]
                has_strong_tile = any(c.source == "yv9_tile" and c.conf >= 0.35 for c in live_cands)
                if not has_strong_tile:
                    tile_cands, tile_dec = detect_ball_grid_tiles(
                        model, frame, projector, device, bg_bgr, prev_gray, conf=0.11
                    )
                    decoys_rejected += tile_dec
                    if tile_cands:
                        tile_hits += 1
                        frame_cands.extend(tile_cands)

        # 4) Player-masked foreground motion-blob rescue for fast motion-blurred passes missed by YOLO
        live_cands = [c for c in frame_cands if not _is_online_hotspot(c)]
        if not live_cands and pred_xy is not None and ball_kf.missed_frames <= 5:
            search_r = 75.0 + 28.0 * ball_kf.missed_frames
            blob_cands = detect_motion_blob_candidates(
                frame, prev_gray, bg_bgr, pred_xy, search_r, players, projector
            )
            if blob_cands:
                blob_hits += 1
                frame_cands.extend(blob_cands)

        frame_cands = dedup_candidates(frame_cands)

        # Update live ROI-steering filter using non-hotspot candidates only
        live_cands = [c for c in frame_cands if not _is_online_hotspot(c)]
        hint_meas = _pick_hint_candidate(live_cands, pred_xy, ball_kf.missed_frames)
        ball_kf.update(hint_meas)

        candidates_per_frame.append(frame_cands)
        frames_data.append(
            FrameTrackData(
                frame_idx=raw_idx,
                timestamp_s=raw_idx / raw_fps,
                players=players,
                ball=None,
            )
        )

        # Advance 3-frame rolling state for streaming WASB-SBDT
        prev_prev_gray = prev_gray
        prev_gray = cur_gray
        prev2_frame = prev_frame
        prev_frame = frame
        prev_players = players
        prev_pred_xy = pred_xy
        prev_missed = cur_missed_before

        proc_idx += 1
        raw_idx += 1
        if proc_idx % 100 == 0:
            cand_frames = sum(1 for cs in candidates_per_frame if len(cs) > 0)
            print(
                f"  processed {proc_idx} frames (raw {raw_idx}/{total_raw}) | "
                f"players={len(players)} | cand_frames={cand_frames}/{proc_idx} | "
                f"decoys_rej={decoys_rejected} (roi={roi_hits}, yv9={yv9_hits}, wasb={wasb_hits}, tile={tile_hits}, blob={blob_hits})"
            )

    cap.release()

    # Release detection models before BootsTAPNext to keep MPS unified memory lean
    del model, spec_model, wasb_det
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    # 5) Offline Global DAG Dynamic Programming (Viterbi) ball trajectory solver + Hermite gap fill
    max_gap_frames = max(12, int(round(eff_fps * 0.85)))
    solved_ball, ball_diags = solve_global_ball_trajectory(
        candidates_per_frame=candidates_per_frame,
        projector=projector,
        eff_fps=eff_fps,
        max_gap=max_gap_frames,
    )

    # 5b) Tier 2: Google DeepMind BootsTAPNext self-verified bidirectional gap bridging
    tapnext_diags = {"tapnext_gaps_tested": 0, "tapnext_gaps_bridged": 0, "tapnext_frames_filled": 0}
    if use_tier2 and tapnext_path.exists():
        # Check if any bridgeable internal gaps remain before loading 933 MB checkpoint
        has_gap = False
        gi = 0
        n_sol = len(solved_ball)
        while gi < n_sol:
            if solved_ball[gi] is None:
                gj = gi
                while gj < n_sol and solved_ball[gj] is None:
                    gj += 1
                if gi > 0 and gj < n_sol and 12 <= (gj - gi) <= 115:
                    has_gap = True
                    break
                gi = gj
            else:
                gi += 1

        if has_gap:
            print(f"[tracking] Tier 2: Loading Google DeepMind BootsTAPNext ({tapnext_path.name}) to bridge occlusion gaps ...")
            bridger = TAPNextGapBridger(tapnext_path, device=device)
            solved_ball, tapnext_diags = bridger.bridge_gaps(
                video_path=video_path,
                frame_stride=frame_stride,
                eff_fps=eff_fps,
                projector=projector,
                solved_ball=solved_ball,
                min_gap=12,
                max_gap=115,
            )
            del bridger
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()

    for fd, b_entry in zip(frames_data, solved_ball):
        if b_entry is not None:
            px_xy, pm_xy, b_conf, is_interp = b_entry
            fd.ball = BallState(
                pixel_xy=px_xy,
                pitch_xy=pm_xy,
                conf=b_conf,
                is_interpolated=is_interp,
            )

    # 6) Global tracklet-level Team Clustering (2 teams via K-Means on mask-cleaned torso appearance)
    raw_track_teams = _cluster_teams(team_features)
    for fd in frames_data:
        for p in fd.players:
            p.team = raw_track_teams.get(p.track_id, 0)

    # 7) Offline Re-ID Tracklet Stitching (collapses fragmented IDs across occlusions!)
    id_map, raw_tracks_n, stitched_tracks_n = stitch_tracklets(
        frames_data=frames_data,
        track_teams=raw_track_teams,
        track_embeddings=reid_embeddings,
    )
    track_teams = {id_map[k]: v for k, v in raw_track_teams.items() if k in id_map}

    # 8) Assign crisp player codes (A1..A6, B1..B6) & save cropped player avatars
    player_codes = assign_player_codes(frames_data)
    for fd in frames_data:
        for p in fd.players:
            p.code = player_codes.get(p.track_id, f"P{p.track_id}")

    player_avatars = save_player_avatars(best_avatar_crops, id_map, player_codes, avatars_dir)

    raw_ball_hits = sum(1 for fd in frames_data if fd.ball is not None and not fd.ball.is_interpolated)
    filled_ball_hits = sum(1 for fd in frames_data if fd.ball is not None)
    print(
        f"[tracking] Done! {proc_idx} frames | Re-ID stitched tracks: {raw_tracks_n} -> {stitched_tracks_n} | "
        f"ball_confirmed={raw_ball_hits}/{proc_idx} ({100*raw_ball_hits/max(proc_idx,1):.1f}%) | "
        f"ball_solved={filled_ball_hits}/{proc_idx} ({100*filled_ball_hits/max(proc_idx,1):.1f}%) | "
        f"decoys_rej={decoys_rejected}, hotspot_rm={ball_diags['hotspot_removed']}, "
        f"tracklets={ball_diags['tracklets_built']}->{ball_diags['tracklets_linked']} | "
        f"roi={roi_hits}, yv9={yv9_hits}, wasb={wasb_hits}, tile={tile_hits}, blob={blob_hits} | "
        f"tapnext={tapnext_diags['tapnext_gaps_bridged']}/{tapnext_diags['tapnext_gaps_tested']} gaps "
        f"(+{tapnext_diags['tapnext_frames_filled']}f) | avatars={len(player_avatars)}"
    )

    meta = {
        "raw_fps": raw_fps,
        "eff_fps": eff_fps,
        "frame_stride": frame_stride,
        "width": width,
        "height": height,
        "processed_frames": proc_idx,
        "raw_tracks": raw_tracks_n,
        "stitched_tracks": stitched_tracks_n,
        "ball_raw_rate": raw_ball_hits / max(proc_idx, 1),
        "ball_filled_rate": filled_ball_hits / max(proc_idx, 1),
        "ball_decoys_rejected": decoys_rejected,
        "ball_hotspot_removed": ball_diags["hotspot_removed"],
        "ball_roi_hits": roi_hits,
        "ball_yv9_hits": yv9_hits,
        "ball_wasb_hits": wasb_hits,
        "ball_tile_hits": tile_hits,
        "ball_blob_hits": blob_hits,
        "ball_tapnext_gaps_tested": tapnext_diags["tapnext_gaps_tested"],
        "ball_tapnext_gaps_bridged": tapnext_diags["tapnext_gaps_bridged"],
        "ball_tapnext_frames_filled": tapnext_diags["tapnext_frames_filled"],
    }
    return frames_data, track_teams, player_codes, player_avatars, meta



def _cluster_teams(track_features: dict[int, list[np.ndarray]]) -> dict[int, int]:
    """Cluster player tracklets into two teams using aggregated torso appearance descriptors."""
    tids = [tid for tid, feats in track_features.items() if len(feats) > 0]
    if len(tids) < 2:
        return {tid: 0 for tid in tids}

    X = np.stack([np.median(np.stack(track_features[tid], axis=0), axis=0) for tid in tids], axis=0)
    km = KMeans(n_clusters=2, n_init=20, random_state=42)
    labels = km.fit_predict(X)

    # Consistent ordering: Team 0 = darker jerseys (Team A / Purple), Team 1 = lighter/striped (Team B)
    mean_l0 = float(np.mean(X[labels == 0, 0]))
    mean_l1 = float(np.mean(X[labels == 1, 0]))
    if mean_l0 > mean_l1:
        labels = 1 - labels

    return {tid: int(lbl) for tid, lbl in zip(tids, labels)}
