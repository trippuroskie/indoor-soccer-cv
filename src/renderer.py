"""Padel-Vision-inspired Soccer Vision broadcast video renderer (glowing seg outlines, double neon foot rings, overhead badges) and dashboard PNG."""

from __future__ import annotations

import subprocess
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from src.analytics import MatchAnalytics
from src.calibration import PitchConfig
from src.tracking import FrameTrackData

# Padel-Vision-inspired neon palette (BGR for OpenCV)
TEAM_COLORS_BGR = {
    0: (246, 130, 99),   # Team A: Electric Indigo / Periwinkle (#6382f6)
    1: (68, 115, 255),   # Team B: Vibrant Coral / Orange (#ff7344)
}
FOCUS_COLOR_BGR = (36, 191, 251)  # Bright Gold (#fbbf24)
BALL_COLOR_BGR = (128, 235, 74)   # Neon Emerald (#4aeb80)


def _draw_glow_ellipse(
    frame: np.ndarray,
    center: tuple[int, int],
    rx: int,
    ry: int,
    color: tuple[int, int, int],
    is_focus: bool = False,
) -> None:
    """Draw Padel-Vision-style double concentric neon ground rings under a player's feet."""
    overlay = frame.copy()
    # Outer soft ring
    cv2.ellipse(overlay, center, (rx + 12, ry + 5), 0, 0, 360, color, 4 if is_focus else 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)

    # Inner bright ring + white core highlight
    cv2.ellipse(frame, center, (rx, ry), 0, 0, 360, color, 3 if is_focus else 2, cv2.LINE_AA)
    cv2.ellipse(frame, center, (max(4, rx - 3), max(2, ry - 1)), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_seg_glow(
    frame: np.ndarray,
    mask_poly: Optional[np.ndarray],
    color: tuple[int, int, int],
    is_focus: bool = False,
) -> None:
    """Draw a subtle glowing segmentation silhouette around the player."""
    if mask_poly is None or len(mask_poly) < 4:
        return
    pts = mask_poly.astype(np.int32).reshape(-1, 1, 2)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.polylines(overlay, [pts], True, (255, 255, 255), 4 if is_focus else 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.22 if is_focus else 0.14, frame, 0.78 if is_focus else 0.86, 0, dst=frame)
    cv2.polylines(frame, [pts], True, color, 2 if is_focus else 1, cv2.LINE_AA)


def _draw_pill_badge(
    frame: np.ndarray,
    text: str,
    cx: int,
    y_bottom: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.52,
) -> None:
    """Draw a crisp rounded floating badge above a player's head or ball."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    pad_x, pad_y = 9, 5
    x1 = max(4, cx - tw // 2 - pad_x)
    x2 = min(frame.shape[1] - 4, cx + tw // 2 + pad_x)
    y2 = max(th + 2 * pad_y + 4, y_bottom)
    y1 = y2 - th - 2 * pad_y

    # Rounded pill via rectangle + end circles
    r = (y2 - y1) // 2
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1 + r, y1), (max(x1 + r, x2 - r), y2), bg_color, -1)
    cv2.circle(overlay, (x1 + r, y1 + r), r, bg_color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (x2 - r, y1 + r), r, bg_color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, dst=frame)

    cv2.putText(
        frame,
        text,
        (x1 + pad_x, y2 - pad_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        2,
        cv2.LINE_AA,
    )


def render_annotated_video(
    video_path: str,
    out_video_path: str,
    preview_frame_path: str,
    frames_data: list[FrameTrackData],
    analytics: MatchAnalytics,
    pitch_cfg: PitchConfig,
    frame_stride: int,
    eff_fps: float,
) -> None:
    """Render Padel-Vision-style clean broadcast video (glowing masks, neon foot rings, overhead ID pills, top status pill)."""
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(out_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + "_raw.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, eff_fps, (width, height))

    ball_trail_px: deque[tuple[int, int]] = deque(maxlen=22)
    focus_id = analytics.focus_track_id
    seq_by_num = {s.seq_num: s for s in analytics.sequences}

    best_preview_frame: Optional[np.ndarray] = None
    best_preview_score = -1

    frame_map = {fd.frame_idx: (fpos, fd) for fpos, fd in enumerate(frames_data)}
    max_raw = frames_data[-1].frame_idx if frames_data else 0

    raw_idx = 0
    while raw_idx <= max_raw:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_idx not in frame_map:
            raw_idx += 1
            continue

        fpos, fd = frame_map[raw_idx]
        focus_visible = False

        # Draw players sorted back-to-front by foot y so foreground overlays stay crisp
        for p in sorted(fd.players, key=lambda pl: pl.foot_px[1]):
            x1, y1, x2, y2 = p.bbox
            fx, fy = int(p.foot_px[0]), int(p.foot_px[1])
            rx = int(max(20, (x2 - x1) * 0.56))
            ry = max(8, int(rx * 0.32))
            is_focus = (p.track_id == focus_id)
            color = FOCUS_COLOR_BGR if is_focus else TEAM_COLORS_BGR.get(p.team, (200, 200, 200))

            # 1) Glowing segmentation silhouette
            _draw_seg_glow(frame, p.mask_poly, color, is_focus=is_focus)

            # 2) Double concentric neon foot rings
            _draw_glow_ellipse(frame, (fx, fy), rx, ry, color, is_focus=is_focus)

            # 3) Floating overhead badge (A1, B2, etc.)
            cx_head = int(0.5 * (x1 + x2))
            y_head = max(36, int(y1) - 10)
            badge_text = f"*{p.code}" if is_focus else p.code
            txt_col = (18, 22, 30) if is_focus else (255, 255, 255)
            _draw_pill_badge(frame, badge_text, cx_head, y_head, bg_color=color, text_color=txt_col, scale=0.52)

            if is_focus:
                focus_visible = True

        # Draw ball + glowing comet trail + floating "BALL" pill
        if fd.ball is not None:
            bx, by = int(fd.ball.pixel_xy[0]), int(fd.ball.pixel_xy[1])
            ball_trail_px.append((bx, by))
            for k in range(1, len(ball_trail_px)):
                alpha_k = k / len(ball_trail_px)
                thick = max(1, int(4 * alpha_k))
                col_k = (
                    int(255 * alpha_k + 60 * (1 - alpha_k)),
                    int(255 * alpha_k + 220 * (1 - alpha_k)),
                    int(255 * alpha_k + 120 * (1 - alpha_k)),
                )
                cv2.line(frame, ball_trail_px[k - 1], ball_trail_px[k], col_k, thick, cv2.LINE_AA)

            cv2.circle(frame, (bx, by), 10, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (bx, by), 5, BALL_COLOR_BGR, -1, cv2.LINE_AA)
            _draw_pill_badge(frame, "BALL", bx, by - 14, bg_color=(18, 22, 32), text_color=(240, 250, 255), scale=0.40)

        # Top-center Padel-Vision-style status pill: "● POSSESSION 02 · IN PLAY · 00:05.0"
        seq_num = analytics.frame_seq_num[fpos]
        seq = seq_by_num.get(seq_num)
        seq_elapsed = max(0.0, fd.timestamp_s - seq.start_s) if seq else fd.timestamp_s
        pill_txt = f"  POSSESSION {max(seq_num, 1):02d}  |  IN PLAY  |  {seq_elapsed:05.1f}s"
        _draw_pill_badge(frame, pill_txt, width // 2, 46, bg_color=(14, 18, 28), text_color=(240, 245, 252), scale=0.56)
        # Green live dot inside top-center pill
        (ptw, _), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.circle(frame, (width // 2 - ptw // 2 + 4, 34), 5, (80, 230, 120), -1, cv2.LINE_AA)

        writer.write(frame)

        if fpos >= int(len(frames_data) * 0.25):
            score = len(fd.players) * 2 + (8 if fd.ball is not None else 0) + (8 if focus_visible else 0)
            if score > best_preview_score:
                best_preview_score = score
                best_preview_frame = frame.copy()

        raw_idx += 1

    cap.release()
    writer.release()

    if best_preview_frame is not None:
        cv2.imwrite(preview_frame_path, best_preview_frame)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(tmp_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp_path.unlink(missing_ok=True)
    print(f"[render] Wrote Soccer Vision broadcast video -> {out_path}")
    print(f"[render] Wrote preview frame                 -> {preview_frame_path}")


def export_focus_highlights(
    annotated_video_path: str,
    out_highlight_path: str,
    highlight_windows_s: list[tuple[float, float]],
) -> Optional[str]:
    """Automatically cut focus-player highlight clips from the annotated match video."""
    if not highlight_windows_s:
        return None
    start, end = highlight_windows_s[0]
    dur = max(2.0, end - start)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.2f}",
        "-i",
        str(annotated_video_path),
        "-t",
        f"{dur:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_highlight_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[render] Exported focus highlight clip ({start:.1f}s..{end:.1f}s) -> {out_highlight_path}")
    return str(out_highlight_path)


def _draw_mpl_pitch(ax: plt.Axes, L: float, W: float) -> None:
    ax.set_facecolor("#12263f")
    ax.add_patch(Rectangle((0, 0), L, W, fill=False, edgecolor="#94b8e8", lw=1.6))
    ax.plot([L / 2, L / 2], [0, W], color="#94b8e8", lw=1.0, alpha=0.8)
    ax.add_patch(Circle((L / 2, W / 2), W * 0.16, fill=False, edgecolor="#94b8e8", lw=1.0, alpha=0.8))
    bw, bh = L * 0.15, W * 0.52
    ax.add_patch(Rectangle((0, (W - bh) / 2), bw, bh, fill=False, edgecolor="#94b8e8", lw=1.0, alpha=0.8))
    ax.add_patch(Rectangle((L - bw, (W - bh) / 2), bw, bh, fill=False, edgecolor="#94b8e8", lw=1.0, alpha=0.8))
    ax.set_xlim(-1.0, L + 1.0)
    ax.set_ylim(W + 1.0, -1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("Pitch Length (m)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Pitch Width (m)", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)


def render_dashboard(
    out_png_path: str,
    analytics: MatchAnalytics,
    pitch_cfg: PitchConfig,
    meta: dict[str, float],
) -> None:
    """Generate a 4-panel dark-mode post-match analytics dashboard PNG."""
    L, W = pitch_cfg.pitch_length_m, pitch_cfg.pitch_width_m
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), facecolor="#0a0e1a")
    fig.suptitle(
        "SOCCER VISION — Indoor 6v6 AI Match Intelligence Report",
        color="#f8fafc",
        fontsize=16,
        fontweight="bold",
        y=0.97,
    )

    ax = axes[0, 0]
    _draw_mpl_pitch(ax, L, W)
    bins_x, bins_y = 48, 28
    for team_id, cmap_name, alpha in [(0, "Blues", 0.65), (1, "Oranges", 0.55)]:
        pts = [pt for s in analytics.player_stats.values() if s.team == team_id for pt in s.positions]
        if pts:
            arr = np.asarray(pts)
            H, _, _ = np.histogram2d(arr[:, 0], arr[:, 1], bins=[bins_x, bins_y], range=[[0, L], [0, W]])
            H = gaussian_filter(H.T, sigma=1.6)
            if H.max() > 0:
                H_norm = H / H.max()
                masked = np.ma.masked_where(H_norm < 0.08, H_norm)
                ax.imshow(masked, extent=[0, L, W, 0], origin="upper", cmap=cmap_name, alpha=alpha, zorder=2)
    ax.set_title("Pitch Coverage Heatmaps (Team A vs. Team B)", color="#f1f5f9", fontsize=11, pad=8)

    ax = axes[0, 1]
    _draw_mpl_pitch(ax, L, W)
    fid = analytics.focus_track_id
    if fid is not None and fid in analytics.player_stats:
        fs = analytics.player_stats[fid]
        arr = np.asarray(fs.positions)
        sp_kmh = np.asarray(fs.speeds_mps) * 3.6
        if len(arr) >= 2:
            sc = ax.scatter(arr[:, 0], arr[:, 1], c=sp_kmh, cmap="plasma", s=16, alpha=0.9, zorder=4, vmin=0, vmax=22)
            ax.plot(arr[:, 0], arr[:, 1], color="#fbbf24", lw=1.0, alpha=0.5, zorder=3)
            cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
            cb.set_label("Speed (km/h)", color="#cbd5e1", fontsize=8)
            cb.ax.tick_params(colors="#94a3b8", labelsize=7)
        for ev in analytics.touches:
            if ev.track_id == fid:
                ax.scatter([ev.pitch_xy[0]], [ev.pitch_xy[1]], marker="*", s=180, color="#4ade80", edgecolors="black", zorder=6)
        ax.set_title(
            f"Focus Player ({fs.code}) Path  |  Dist: {fs.distance_m:.1f}m, Top: {fs.top_speed_mps*3.6:.1f} km/h",
            color="#fbbf24",
            fontsize=11,
            pad=8,
        )

    ax = axes[1, 0]
    ax.set_facecolor("#111827")
    t_series = [i / max(meta.get("eff_fps", 30.0), 1.0) for i in range(len(analytics.team_flow_speed_kmh))]
    a_spd = [x[0] for x in analytics.team_flow_speed_kmh]
    b_spd = [-x[1] for x in analytics.team_flow_speed_kmh]
    ax.fill_between(t_series, a_spd, 0, color="#6382f6", alpha=0.45, label="Team A Speed (km/h)")
    ax.fill_between(t_series, b_spd, 0, color="#ff7344", alpha=0.45, label="Team B Speed (km/h)")
    ax.axhline(0, color="#475569", lw=1.0)
    ax.legend(facecolor="#0a0e1a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    ax.set_title("Match Flow — Mirrored Team Speed Intensity", color="#f1f5f9", fontsize=11, pad=8)
    ax.set_xlabel("Time (s)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Speed (km/h)", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.grid(True, color="#1f2937", alpha=0.6)

    ax = axes[1, 1]
    ax.set_facecolor("#111827")
    ranked = sorted(analytics.player_stats.values(), key=lambda s: s.distance_m, reverse=True)[:8]
    if ranked:
        labels = [f"{'★ ' if s.track_id == fid else ''}{s.code}" for s in ranked][::-1]
        dists = [s.distance_m for s in ranked][::-1]
        colors = ["#fbbf24" if s.track_id == fid else ("#6382f6" if s.team == 0 else "#ff7344") for s in ranked][::-1]
        bars = ax.barh(labels, dists, color=colors, height=0.62)
        for bar, s in zip(bars, ranked[::-1]):
            ax.text(
                bar.get_width() + 0.4,
                bar.get_y() + bar.get_height() / 2,
                f"{s.distance_m:.1f}m | {s.top_speed_mps*3.6:.1f} km/h | {s.touches}t",
                va="center",
                color="#e2e8f0",
                fontsize=8.5,
            )
        ax.set_xlim(0, max(dists) * 1.45 + 2.0)
    ax.set_title("Re-ID Stitched Player Leaderboard", color="#f1f5f9", fontsize=11, pad=8)
    ax.set_xlabel("Distance Covered (m)", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8.5)
    ax.grid(True, axis="x", color="#1f2937", alpha=0.6)

    summary = (
        f"Re-ID Tracks: {int(meta.get('raw_tracks', 0))} -> {int(meta.get('stitched_tracks', 0))}  |  "
        f"Touches: {len(analytics.touches)}  |  Passes: {sum(1 for t in analytics.transfers if t.is_pass)}  |  "
        f"Ball Tracked: {meta['ball_filled_rate']*100:.0f}%"
    )
    fig.text(0.5, 0.018, summary, ha="center", color="#94a3b8", fontsize=10, fontweight="bold")
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.94])
    Path(out_png_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[render] Wrote analytics dashboard           -> {out_png_path}")
