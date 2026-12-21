"""Tier 2 self-verified bidirectional gap bridger powered by Google DeepMind's BootsTAPNext.

After Tier 1/2 detection + offline Viterbi DP solve the main ball tracklets, some 1–4 second
occlusion or low-contrast gaps remain between confirmed anchors (a -> b). This module runs
BootsTAPNext forward from confirmed anchor `a` and backward from confirmed anchor `b` inside a
tight cropped window, and ONLY accepts bridges that pass strict endpoint self-verification and
physical speed checks (preventing hallucinations or drift onto players/turf).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from src.calibration import PitchProjector
from src.tapnext.tapnext_torch import TAPNext


class TAPNextGapBridger:
    """Chunked fp16 MPS/CUDA BootsTAPNext bidirectional ball gap bridger."""

    def __init__(self, weights_path: str | Path, device: str = "mps") -> None:
        self.device = device
        self.model = TAPNext(image_size=(256, 256))
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()

    def _run_chunked(
        self,
        vid_batch: torch.Tensor,
        query_points: torch.Tensor,
        chunk: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run online recurrent state-cached inference in small chunks to keep MPS memory flat."""
        t_len = vid_batch.shape[1]
        state = None
        tr_parts = []
        vis_parts = []
        use_fp16 = self.device in ("mps", "cuda")
        with torch.no_grad():
            if use_fp16:
                with torch.autocast(self.device, dtype=torch.float16):
                    for s in range(0, t_len, chunk):
                        e = min(t_len, s + chunk)
                        tr, _, vis_l, state = self.model(
                            video=vid_batch[:, s:e],
                            query_points=query_points if state is None else None,
                            state=state,
                        )
                        tr_parts.append(tr.float().cpu())
                        vis_parts.append(torch.sigmoid(vis_l.float()).cpu())
            else:
                for s in range(0, t_len, chunk):
                    e = min(t_len, s + chunk)
                    tr, _, vis_l, state = self.model(
                        video=vid_batch[:, s:e],
                        query_points=query_points if state is None else None,
                        state=state,
                    )
                    tr_parts.append(tr.float().cpu())
                    vis_parts.append(torch.sigmoid(vis_l.float()).cpu())
        tracks = torch.cat(tr_parts, dim=1).numpy()  # [B, T, Q, 2] (y, x)
        vis = torch.cat(vis_parts, dim=1).numpy()  # [B, T, Q, 1]
        return tracks, vis

    def bridge_gaps(
        self,
        video_path: str,
        frame_stride: int,
        eff_fps: float,
        projector: PitchProjector,
        solved_ball: list[Optional[tuple[tuple[float, float], tuple[float, float], float, bool]]],
        min_gap: int = 12,
        max_gap: int = 115,
    ) -> tuple[
        list[Optional[tuple[tuple[float, float], tuple[float, float], float, bool]]],
        dict[str, int],
    ]:
        """Attempt to bridge remaining internal None-gaps between confirmed ball anchors."""
        n = len(solved_ball)
        if n < 10:
            return solved_ball, {"tapnext_gaps_tested": 0, "tapnext_gaps_bridged": 0, "tapnext_frames_filled": 0}

        # Find internal None-gaps bounded by valid detections on both sides
        gaps: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if solved_ball[i] is None:
                j = i
                while j < n and solved_ball[j] is None:
                    j += 1
                gap_len = j - i
                if i > 0 and j < n and min_gap <= gap_len <= max_gap:
                    gaps.append((i - 1, j))
                i = j
            else:
                i += 1

        if not gaps:
            return solved_ball, {"tapnext_gaps_tested": 0, "tapnext_gaps_bridged": 0, "tapnext_frames_filled": 0}

        out = list(solved_ball)
        bridged_gaps = 0
        filled_frames = 0

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return out, {"tapnext_gaps_tested": 0, "tapnext_gaps_bridged": 0, "tapnext_frames_filled": 0}

        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        max_step_px = 95.0 * (30.0 / max(eff_fps, 15.0))
        max_mps = 38.0

        for a, b in gaps:
            ba = out[a]
            bb = out[b]
            if ba is None or bb is None:
                continue
            xa, ya = ba[0]
            xb, yb = bb[0]
            span = b - a

            # Tight square crop enclosing both confirmed anchors with padding
            pad = 175
            x0 = max(0, int(min(xa, xb) - pad))
            y0 = max(0, int(min(ya, yb) - pad))
            x1 = min(vid_w, int(max(xa, xb) + pad))
            y1 = min(vid_h, int(max(ya, yb) + pad))
            side = min(vid_h, max(320, x1 - x0, y1 - y0))
            cx_w = 0.5 * (x0 + x1)
            cy_w = 0.5 * (y0 + y1)
            x0 = max(0, min(vid_w - side, int(round(cx_w - 0.5 * side))))
            y0 = max(0, min(vid_h - side, int(round(cy_w - 0.5 * side))))
            x1 = min(vid_w, x0 + side)
            y1 = min(vid_h, y0 + side)
            cw = max(1, x1 - x0)
            ch = max(1, y1 - y0)

            # Use every frame for short gaps (keeps fast passes locked), stride-2 for longer gaps
            step = 1 if span <= 36 else 2
            sub_idxs = list(range(a, b, step))
            if sub_idxs[-1] != b:
                sub_idxs.append(b)
            target_raw = {fi * frame_stride: idx_pos for idx_pos, fi in enumerate(sub_idxs)}

            cap.set(cv2.CAP_PROP_POS_FRAMES, a * frame_stride)
            crops: list[Optional[np.ndarray]] = [None] * len(sub_idxs)
            cur_raw = a * frame_stride
            max_raw = b * frame_stride
            while cur_raw <= max_raw:
                ok, fr = cap.read()
                if not ok:
                    break
                if cur_raw in target_raw:
                    fr = projector.undistort_frame(fr)
                    crop = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                    crops[target_raw[cur_raw]] = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                cur_raw += 1

            if any(c is None for c in crops):
                continue

            vid_f = torch.from_numpy(np.stack(crops, axis=0)).float() / 127.5 - 1.0
            vid_b = torch.flip(vid_f, dims=[0])
            batch = torch.stack([vid_f, vid_b], dim=0).to(self.device)

            qps = torch.tensor(
                [
                    [[0.0, (ya - y0) * 256.0 / ch, (xa - x0) * 256.0 / cw]],
                    [[0.0, (yb - y0) * 256.0 / ch, (xb - x0) * 256.0 / cw]],
                ],
                dtype=torch.float32,
                device=self.device,
            )

            tracks, vis_p = self._run_chunked(batch, qps, chunk=4)
            tr_f = tracks[0, :, 0]  # [T, 2] (y, x)
            vis_f = vis_p[0, :, 0, 0]
            tr_b = tracks[1, :, 0][::-1]
            vis_b = vis_p[1, :, 0, 0][::-1]

            fx = tr_f[:, 1] * cw / 256.0 + x0
            fy = tr_f[:, 0] * ch / 256.0 + y0
            bx = tr_b[:, 1] * cw / 256.0 + x0
            by = tr_b[:, 0] * ch / 256.0 + y0

            err_f = float(np.hypot(fx[-1] - xb, fy[-1] - yb))
            err_b = float(np.hypot(bx[0] - xa, by[0] - ya))
            fb_diff = np.hypot(fx - bx, fy - by)
            med_fb = float(np.median(fb_diff))

            # Self-verification decision gate (zero hallucination!)
            sub_pts: Optional[np.ndarray] = None
            mode = "reject"
            t_norm = np.linspace(0.0, 1.0, len(sub_idxs), dtype=np.float32)

            if err_f <= 52.0 and err_b <= 52.0 and med_fb <= 55.0:
                # Both forward and backward hit opposite confirmed anchors -> smooth visibility-weighted blend
                wf = (1.0 - t_norm) * np.clip(vis_f + 0.15, 0.15, 1.15)
                wb = t_norm * np.clip(vis_b + 0.15, 0.15, 1.15)
                w_sum = np.maximum(wf + wb, 1e-5)
                px = (wf * fx + wb * bx) / w_sum
                py = (wf * fy + wb * by) / w_sum
                sub_pts = np.stack([px, py], axis=1)
                mode = "both"
            elif err_f <= 32.0 and float(np.median(vis_f)) >= 0.30:
                # Forward pass nailed anchor b -> distribute small residual linearly to exact endpoint
                dx_end = xb - fx[-1]
                dy_end = yb - fy[-1]
                sub_pts = np.stack([fx + t_norm * dx_end, fy + t_norm * dy_end], axis=1)
                mode = "fwd"
            elif err_b <= 32.0 and float(np.median(vis_b)) >= 0.30:
                # Backward pass nailed anchor a -> distribute small residual linearly to exact endpoint
                dx_start = xa - bx[0]
                dy_start = ya - by[0]
                sub_pts = np.stack([bx + (1.0 - t_norm) * dx_start, by + (1.0 - t_norm) * dy_start], axis=1)
                mode = "bwd"

            if sub_pts is None:
                continue

            # Pin exact anchors
            sub_pts[0] = np.array([xa, ya], dtype=np.float32)
            sub_pts[-1] = np.array([xb, yb], dtype=np.float32)

            # Interpolate back to full frame cadence [a..b]
            full_frames = np.arange(a, b + 1, dtype=np.float32)
            sub_frames = np.array(sub_idxs, dtype=np.float32)
            full_x = np.interp(full_frames, sub_frames, sub_pts[:, 0])
            full_y = np.interp(full_frames, sub_frames, sub_pts[:, 1])

            # Physical plausibility & play-area sanity check before committing
            steps_px = np.hypot(np.diff(full_x), np.diff(full_y))
            if float(np.max(steps_px)) > max_step_px * 1.4:
                continue

            pitch_pts = []
            valid_bridge = True
            for k_i in range(len(full_frames)):
                px_k, py_k = float(full_x[k_i]), float(full_y[k_i])
                pm = projector.clamp_to_pitch(
                    projector.pixel_to_pitch(np.array([[px_k, py_k]], dtype=np.float32))[0],
                    margin_m=1.5,
                )
                if k_i > 0:
                    d_m = float(np.hypot(pm[0] - pitch_pts[-1][0], pm[1] - pitch_pts[-1][1]))
                    if d_m * eff_fps > max_mps * 1.35:
                        valid_bridge = False
                        break
                pitch_pts.append((float(pm[0]), float(pm[1])))

            if not valid_bridge:
                continue

            # Commit verified TAPNext bridge frames
            for offset in range(1, span):
                f_idx = a + offset
                out[f_idx] = (
                    (float(full_x[offset]), float(full_y[offset])),
                    pitch_pts[offset],
                    0.35,  # tracked by verified TAPNext
                    True,
                )
            bridged_gaps += 1
            filled_frames += span - 1
            print(
                f"  [tapnext] Bridged gap [{a}..{b}] ({span-1}f, mode={mode}) | "
                f"errF={err_f:.1f}px errB={err_b:.1f}px medFB={med_fb:.1f}px"
            )

        cap.release()
        return out, {
            "tapnext_gaps_tested": len(gaps),
            "tapnext_gaps_bridged": bridged_gaps,
            "tapnext_frames_filled": filled_frames,
        }
