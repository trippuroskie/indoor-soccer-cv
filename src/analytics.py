"""Soccer Vision analytics: velocity-inflection touches, cropped YOLO11-pose foot detection, possession sequences, Action DNA, and Match Flow."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.calibration import PitchConfig
from src.tracking import FrameTrackData


@dataclass
class PlayerStats:
    track_id: int
    code: str
    team: int
    avatar: Optional[str] = None
    frames_seen: int = 0
    distance_m: float = 0.0
    top_speed_mps: float = 0.0
    avg_speed_mps: float = 0.0
    sprint_count: int = 0
    touches: int = 0
    passes: int = 0
    shots: int = 0
    shots_on_target: int = 0
    interceptions: int = 0
    attack_zone_pct: float = 0.0
    right_foot_touches: int = 0
    left_foot_touches: int = 0
    headers: int = 0
    positions: list[tuple[float, float]] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    speeds_mps: list[float] = field(default_factory=list)


@dataclass
class TouchEvent:
    frame_pos: int
    raw_frame_idx: int
    timestamp_s: float
    track_id: int
    code: str
    team: int
    pitch_xy: tuple[float, float]
    ball_px: tuple[float, float]
    player_bbox: list[float]
    action: str = "TOUCH"  # PASS | SHOT | INTERCEPTION | CONTROL
    body_part: str = "Foot"  # Right Foot | Left Foot | Header | Control
    ball_speed_after_mps: float = 0.0
    is_on_target: bool = False


@dataclass
class TransferEvent:
    timestamp_s: float
    from_track: int
    to_track: int
    from_code: str
    to_code: str
    from_team: int
    to_team: int
    is_pass: bool


@dataclass
class PossessionSequence:
    seq_num: int
    team: int
    start_s: float
    end_s: float
    passes: int
    touches: int
    events: list[dict]


@dataclass
class MatchAnalytics:
    player_stats: dict[int, PlayerStats]
    frame_speeds: dict[tuple[int, int], float]
    frame_cum_dist: dict[tuple[int, int], float]
    frame_possession_team: list[Optional[int]]
    frame_possession_player: list[Optional[int]]
    frame_seq_num: list[int]
    team_flow_speed_kmh: list[tuple[float, float]]  # (team0_kmh, team1_kmh) per frame
    ball_speeds_mps: list[float]
    touches: list[TouchEvent]
    transfers: list[TransferEvent]
    sequences: list[PossessionSequence]
    team_possession_pct: tuple[float, float]
    action_dna: dict[str, list[float]]  # axes, team0, team1
    head_to_head: dict[str, dict[str, float]]
    match_summary: dict
    focus_track_id: Optional[int]
    highlight_windows_s: list[tuple[float, float]]


def _classify_touches_with_pose(
    video_path: str,
    touches: list[TouchEvent],
    pose_model_name: str = "yolo11n-pose.pt",
) -> None:
    """Run lightweight cropped YOLO11-pose ONLY on touch frames to classify Left/Right Foot or Header."""
    if not touches:
        return
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[pose] Running cropped {pose_model_name} on {len(touches)} touch events ({device}) ...")
    pose_model = YOLO(pose_model_name)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    for ev in touches:
        cap.set(cv2.CAP_PROP_POS_FRAMES, ev.raw_frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = ev.player_bbox
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = bw * 0.45, bh * 0.25
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w_img, int(x2 + pad_x))
        cy2 = min(h_img, int(y2 + pad_y))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 16:
            continue

        res = pose_model.predict(crop, imgsz=256, conf=0.25, device=device, verbose=False)[0]
        if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
            continue

        # Pick person closest to center of crop
        kps_all = res.keypoints.xy.cpu().numpy()
        confs_all = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kps_all.shape[:2])
        crop_center = np.array([crop.shape[1] * 0.5, crop.shape[0] * 0.5])
        best_i = 0
        best_dist = 1e9
        for i, kps in enumerate(kps_all):
            valid_pts = kps[confs_all[i] > 0.25]
            if len(valid_pts) == 0:
                continue
            d = float(np.linalg.norm(valid_pts.mean(axis=0) - crop_center))
            if d < best_dist:
                best_dist = d
                best_i = i

        kps = kps_all[best_i] + np.array([cx1, cy1])
        kconf = confs_all[best_i]
        bpx = np.array(ev.ball_px, dtype=np.float32)

        # COCO keypoints: 0=nose, 5/6=shoulders, 15=left_ankle, 16=right_ankle
        candidates: list[tuple[float, str]] = []
        if kconf[15] > 0.25:
            candidates.append((float(np.linalg.norm(kps[15] - bpx)), "Left Foot"))
        if kconf[16] > 0.25:
            candidates.append((float(np.linalg.norm(kps[16] - bpx)), "Right Foot"))
        if kconf[0] > 0.30 and bpx[1] < (y1 + bh * 0.35):
            candidates.append((float(np.linalg.norm(kps[0] - bpx)), "Header"))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            ev.body_part = candidates[0][1]

    cap.release()


def compute_match_analytics(
    frames_data: list[FrameTrackData],
    eff_fps: float,
    pitch_cfg: PitchConfig,
    player_codes: dict[int, str],
    player_avatars: dict[int, str],
    video_path: Optional[str] = None,
    focus_track_id: Optional[int] = None,
    run_pose_on_touches: bool = True,
    possession_radius_m: float = 2.5,
    sprint_threshold_mps: float = 4.4,
) -> MatchAnalytics:
    """Compute Soccer Vision analytics with velocity-inflection touches, cropped pose, sequences, and Action DNA."""
    L, W = pitch_cfg.pitch_length_m, pitch_cfg.pitch_width_m

    # 1) Per-track smoothed trajectories, speed, cumulative distance, and sprints
    track_points: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
    track_team: dict[int, int] = {}

    for fpos, fd in enumerate(frames_data):
        for p in fd.players:
            track_points[p.track_id].append((fpos, fd.timestamp_s, p.pitch_xy[0], p.pitch_xy[1]))
            track_team[p.track_id] = p.team

    player_stats: dict[int, PlayerStats] = {}
    frame_speeds: dict[tuple[int, int], float] = {}
    frame_cum_dist: dict[tuple[int, int], float] = {}

    for tid, pts in track_points.items():
        if len(pts) < 5:
            continue
        fposes = np.array([p[0] for p in pts], dtype=int)
        ts = np.array([p[1] for p in pts], dtype=np.float64)
        xy = np.array([[p[2], p[3]] for p in pts], dtype=np.float64)

        win = max(3, int(round(eff_fps * 0.30)))
        if win % 2 == 0:
            win += 1
        if len(xy) >= win:
            kernel = np.ones(win) / win
            xs = np.convolve(np.pad(xy[:, 0], win // 2, mode="edge"), kernel, mode="valid")
            ys = np.convolve(np.pad(xy[:, 1], win // 2, mode="edge"), kernel, mode="valid")
            xy_smooth = np.stack([xs, ys], axis=1)
        else:
            xy_smooth = xy

        diffs = np.diff(xy_smooth, axis=0)
        dts = np.maximum(np.diff(ts), 1e-3)
        step_dists = np.linalg.norm(diffs, axis=1)
        raw_speeds = step_dists / dts
        valid_step = (dts < 0.8) & (raw_speeds < 8.5)
        speeds = np.where(valid_step, raw_speeds, 0.0)
        speeds_full = np.concatenate([[speeds[0] if len(speeds) else 0.0], speeds])

        s_win = max(3, int(round(eff_fps * 0.25)))
        if len(speeds_full) >= s_win:
            speeds_smooth = np.convolve(
                np.pad(speeds_full, (s_win // 2, s_win - 1 - s_win // 2), mode="edge"),
                np.ones(s_win) / s_win,
                mode="valid",
            )
        else:
            speeds_smooth = speeds_full

        clean_steps = np.where((valid_step) & (speeds > 0.35), step_dists, 0.0)
        cum_d = np.concatenate([[0.0], np.cumsum(clean_steps)])
        total_dist = float(cum_d[-1]) if len(cum_d) else 0.0

        # Sprints
        in_sprint = speeds_smooth >= sprint_threshold_mps
        sprints = 0
        run_len = 0
        min_sprint_frames = max(3, int(round(eff_fps * 0.35)))
        for flag in in_sprint:
            if flag:
                run_len += 1
            else:
                if run_len >= min_sprint_frames:
                    sprints += 1
                run_len = 0
        if run_len >= min_sprint_frames:
            sprints += 1

        for fp, sp, cd in zip(fposes, speeds_smooth, cum_d):
            frame_speeds[(int(fp), tid)] = float(sp)
            frame_cum_dist[(int(fp), tid)] = float(cd)

        # Attacking zone presence (Team 0 defends left -> attacks x > L*0.55; Team 1 attacks x < L*0.45)
        team = track_team[tid]
        if team == 0:
            att_pct = float(np.mean(xy_smooth[:, 0] > L * 0.45) * 100.0)
        else:
            att_pct = float(np.mean(xy_smooth[:, 0] < L * 0.55) * 100.0)

        player_stats[tid] = PlayerStats(
            track_id=tid,
            code=player_codes.get(tid, f"P{tid}"),
            team=team,
            avatar=player_avatars.get(tid),
            frames_seen=len(pts),
            distance_m=total_dist,
            top_speed_mps=float(np.percentile(speeds_smooth, 98)) if len(speeds_smooth) else 0.0,
            avg_speed_mps=float(np.mean(speeds_smooth)) if len(speeds_smooth) else 0.0,
            sprint_count=sprints,
            attack_zone_pct=att_pct,
            positions=[(float(x), float(y)) for x, y in xy_smooth],
            timestamps=[float(t) for t in ts],
            speeds_mps=[float(s) for s in speeds_smooth],
        )

    # 2) Precompute ball 2D velocity vectors & inflections for smarter touch/shot detection
    n_frames = len(frames_data)
    ball_vel = np.zeros((n_frames, 2), dtype=np.float64)
    ball_speeds = np.zeros(n_frames, dtype=np.float64)
    for i in range(1, n_frames):
        b_prev = frames_data[i - 1].ball
        b_cur = frames_data[i].ball
        if b_prev is not None and b_cur is not None:
            dt = frames_data[i].timestamp_s - frames_data[i - 1].timestamp_s
            if 0.005 < dt < 0.5:
                v = (np.array(b_cur.pitch_xy) - np.array(b_prev.pitch_xy)) / dt
                spd = float(np.linalg.norm(v))
                if spd <= 28.0:
                    ball_vel[i] = v
                    ball_speeds[i] = spd

    # Smooth ball speed slightly
    if n_frames >= 5:
        ball_speeds_smooth = np.convolve(np.pad(ball_speeds, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
    else:
        ball_speeds_smooth = ball_speeds

    # 3) Possession, velocity-inflection touches, shots, passes & turnovers
    frame_poss_team: list[Optional[int]] = []
    frame_poss_player: list[Optional[int]] = []
    team_flow_speed_kmh: list[tuple[float, float]] = []
    touches: list[TouchEvent] = []
    transfers: list[TransferEvent] = []

    last_poss_team: Optional[int] = None
    last_poss_player: Optional[int] = None
    last_touch_by_player: dict[int, float] = {}
    last_touch_event: Optional[TouchEvent] = None

    for fpos, fd in enumerate(frames_data):
        # Match Flow dual-team speed (km/h) — average of top-2 active movers per team
        t0_spds = sorted([frame_speeds.get((fpos, p.track_id), 0.0) * 3.6 for p in fd.players if p.team == 0], reverse=True)
        t1_spds = sorted([frame_speeds.get((fpos, p.track_id), 0.0) * 3.6 for p in fd.players if p.team == 1], reverse=True)
        flow0 = float(np.mean(t0_spds[:2])) if t0_spds else 0.0
        flow1 = float(np.mean(t1_spds[:2])) if t1_spds else 0.0
        team_flow_speed_kmh.append((round(flow0, 2), round(flow1, 2)))

        owner_id: Optional[int] = None
        owner_team: Optional[int] = None

        if fd.ball is not None:
            bxy = np.array(fd.ball.pitch_xy, dtype=np.float64)
            best_d = 1e9
            best_p = None
            for p in fd.players:
                if p.track_id not in player_stats:
                    continue
                d = float(np.linalg.norm(bxy - np.array(p.pitch_xy, dtype=np.float64)))
                if d < best_d:
                    best_d = d
                    best_p = p

            if best_p is not None and best_d <= possession_radius_m:
                owner_id = best_p.track_id
                owner_team = best_p.team
                last_poss_team = owner_team
                last_poss_player = owner_id

                # Check velocity inflection (angle > 24 deg or delta-v > 1.7 m/s) OR tight control (<1.45m)
                v_before = ball_vel[max(0, fpos - 2) : fpos + 1].mean(axis=0) if fpos >= 2 else ball_vel[fpos]
                v_after = ball_vel[fpos : min(n_frames, fpos + 4)].mean(axis=0)
                dv = float(np.linalg.norm(v_after - v_before))
                n1, n2 = float(np.linalg.norm(v_before)), float(np.linalg.norm(v_after))
                angle_deg = 0.0
                if n1 > 0.8 and n2 > 0.8:
                    cos_a = float(np.clip(np.dot(v_before, v_after) / (n1 * n2), -1.0, 1.0))
                    angle_deg = float(np.degrees(np.arccos(cos_a)))

                is_inflection = (dv >= 1.6) or (angle_deg >= 24.0)
                is_close_control = best_d <= 1.55

                prev_t = last_touch_by_player.get(owner_id, -999.0)
                if (is_inflection or is_close_control) and (fd.timestamp_s - prev_t >= 0.85):
                    spd_after = float(np.linalg.norm(v_after))
                    # Check if shot toward left goal (x->0) or right goal (x->L)
                    is_shot = False
                    is_on_target = False
                    if spd_after >= 5.5:
                        vx, vy = v_after[0], v_after[1]
                        if vx < -4.0 and bxy[0] < L * 0.45:
                            t_goal = -bxy[0] / vx
                            y_goal = bxy[1] + vy * t_goal
                            if 3.5 <= y_goal <= W - 3.5:
                                is_shot = True
                                if (W * 0.5 - 2.6) <= y_goal <= (W * 0.5 + 2.6):
                                    is_on_target = True
                        elif vx > 4.0 and bxy[0] > L * 0.55:
                            t_goal = (L - bxy[0]) / vx
                            y_goal = bxy[1] + vy * t_goal
                            if 3.5 <= y_goal <= W - 3.5:
                                is_shot = True
                                if (W * 0.5 - 2.6) <= y_goal <= (W * 0.5 + 2.6):
                                    is_on_target = True

                    action = "SHOT" if is_shot else "CONTROL"
                    if last_touch_event is not None and last_touch_event.track_id != owner_id and (fd.timestamp_s - last_touch_event.timestamp_s) <= 5.0:
                        is_pass = (last_touch_event.team == owner_team)
                        if not is_shot:
                            action = "PASS" if is_pass else "INTERCEPTION"
                        transfers.append(
                            TransferEvent(
                                timestamp_s=fd.timestamp_s,
                                from_track=last_touch_event.track_id,
                                to_track=owner_id,
                                from_code=last_touch_event.code,
                                to_code=player_stats[owner_id].code,
                                from_team=last_touch_event.team,
                                to_team=owner_team,
                                is_pass=is_pass,
                            )
                        )
                        if is_pass:
                            player_stats[last_touch_event.track_id].passes += 1
                        else:
                            player_stats[owner_id].interceptions += 1

                    if is_shot:
                        player_stats[owner_id].shots += 1
                        if is_on_target:
                            player_stats[owner_id].shots_on_target += 1

                    ev = TouchEvent(
                        frame_pos=fpos,
                        raw_frame_idx=fd.frame_idx,
                        timestamp_s=fd.timestamp_s,
                        track_id=owner_id,
                        code=player_stats[owner_id].code,
                        team=owner_team,
                        pitch_xy=fd.ball.pitch_xy,
                        ball_px=fd.ball.pixel_xy,
                        player_bbox=[float(v) for v in best_p.bbox],
                        action=action,
                        ball_speed_after_mps=spd_after,
                        is_on_target=is_on_target,
                    )
                    touches.append(ev)
                    player_stats[owner_id].touches += 1
                    last_touch_by_player[owner_id] = fd.timestamp_s
                    last_touch_event = ev

        frame_poss_team.append(owner_team if owner_team is not None else last_poss_team)
        frame_poss_player.append(owner_id if owner_id is not None else last_poss_player)

    # 4) Cropped YOLO11-pose on touch frames (fast: ~10-20 crops total)
    if run_pose_on_touches and video_path:
        _classify_touches_with_pose(video_path, touches)
        for ev in touches:
            ps = player_stats.get(ev.track_id)
            if ps:
                if ev.body_part == "Right Foot":
                    ps.right_foot_touches += 1
                elif ev.body_part == "Left Foot":
                    ps.left_foot_touches += 1
                elif ev.body_part == "Header":
                    ps.headers += 1

    # 5) Segment Possession Sequences ("Rallies" equivalent for the top-right IN PLAY card!)
    sequences: list[PossessionSequence] = []
    frame_seq_num = [0] * n_frames
    cur_team: Optional[int] = None
    cur_start_idx = 0
    seq_counter = 0

    def _close_seq(end_idx: int) -> None:
        nonlocal seq_counter
        if cur_team is None or end_idx <= cur_start_idx + 8:
            return
        seq_counter += 1
        t_start = frames_data[cur_start_idx].timestamp_s
        t_end = frames_data[end_idx].timestamp_s
        seq_touches = [ev for ev in touches if cur_start_idx <= ev.frame_pos <= end_idx]
        seq_passes = sum(
            1 for tr in transfers if t_start <= tr.timestamp_s <= t_end and tr.is_pass and tr.from_team == cur_team
        )
        sequences.append(
            PossessionSequence(
                seq_num=seq_counter,
                team=cur_team,
                start_s=round(t_start, 2),
                end_s=round(t_end, 2),
                passes=seq_passes,
                touches=len(seq_touches),
                events=[
                    {"t": round(e.timestamp_s, 2), "code": e.code, "team": e.team, "action": e.action}
                    for e in seq_touches
                ],
            )
        )
        for k in range(cur_start_idx, end_idx + 1):
            frame_seq_num[k] = seq_counter

    for i, tm in enumerate(frame_poss_team):
        if tm is None:
            continue
        if cur_team is None:
            cur_team = tm
            cur_start_idx = i
        elif tm != cur_team:
            _close_seq(i - 1)
            cur_team = tm
            cur_start_idx = i
    if cur_team is not None and n_frames > 0:
        _close_seq(n_frames - 1)

    # 6) Possession %, Action DNA (6-axis radar), Head-to-Head, and Pro Whole-Match Summary
    t0_frames = sum(1 for t in frame_poss_team if t == 0)
    t1_frames = sum(1 for t in frame_poss_team if t == 1)
    tot_poss = max(t0_frames + t1_frames, 1)
    poss_pct = (100.0 * t0_frames / tot_poss, 100.0 * t1_frames / tot_poss)

    duration_s = (
        float(frames_data[-1].timestamp_s - frames_data[0].timestamp_s)
        if len(frames_data) >= 2
        else max(n_frames / max(eff_fps, 1.0), 1.0)
    )
    duration_s = max(duration_s, 1.0)
    dur_min = duration_s / 60.0
    min_stable_frames = max(15, int(round(eff_fps * 0.65)))

    # Auto-infer attacking direction from each team's deepest positional depth (10th percentile X):
    # Whichever team's deepest players sit closer to x=0 defends x=0 and attacks +X; the other attacks -X.
    xs_by_team: dict[int, list[float]] = {0: [], 1: []}
    for s in player_stats.values():
        if s.positions:
            xs_by_team[s.team].extend(x for x, _ in s.positions)
    if xs_by_team[0] and xs_by_team[1]:
        p10_0 = float(np.percentile(xs_by_team[0], 10))
        p10_1 = float(np.percentile(xs_by_team[1], 10))
        # Tie-break near x=0 with median X if both teams are inside the near box
        if abs(p10_0 - p10_1) < 1.2:
            team0_attacks_pos_x = float(np.median(xs_by_team[0])) >= float(np.median(xs_by_team[1]))
        else:
            team0_attacks_pos_x = p10_0 < p10_1
    else:
        team0_attacks_pos_x = True

    def _attacks_pos_x(tm: int) -> bool:
        return team0_attacks_pos_x if tm == 0 else (not team0_attacks_pos_x)

    # Refresh per-player attack_zone_pct using the inferred attacking direction
    for s in player_stats.values():
        if s.positions:
            pos_x = _attacks_pos_x(s.team)
            in_att = sum(1 for x, _ in s.positions if (x > L * 0.5 if pos_x else x < L * 0.5))
            s.attack_zone_pct = 100.0 * in_att / len(s.positions)

    def _team_agg(tm: int) -> dict[str, float]:
        ps_list = [s for s in player_stats.values() if s.team == tm]
        stable_ps = [s for s in ps_list if s.frames_seen >= min_stable_frames] or ps_list
        pos_x = _attacks_pos_x(tm)
        dist = sum(s.distance_m for s in ps_list)
        top_kmh = max((s.top_speed_mps * 3.6 for s in stable_ps), default=0.0)
        tchs = sum(s.touches for s in ps_list)
        pses = sum(s.passes for s in ps_list)
        shts = sum(s.shots for s in ps_list)
        shts_ot = sum(s.shots_on_target for s in ps_list)
        ints = sum(s.interceptions for s in ps_list)
        sprs = sum(s.sprint_count for s in ps_list)
        rf = sum(s.right_foot_touches for s in ps_list)
        lf = sum(s.left_foot_touches for s in ps_list)
        hdrs = sum(s.headers for s in ps_list)
        att = float(np.mean([s.attack_zone_pct for s in stable_ps])) if stable_ps else 0.0

        turnovers_lost = sum(1 for tr in transfers if not tr.is_pass and tr.from_team == tm)
        passes_attempted = pses + turnovers_lost
        pass_acc = round(100.0 * pses / passes_attempted, 1) if passes_attempted > 0 else 0.0

        team_touches = [ev for ev in touches if ev.team == tm]
        ft_touches = sum(
            1
            for ev in team_touches
            if (ev.pitch_xy[0] > L * 0.62 if pos_x else ev.pitch_xy[0] < L * 0.38)
        )
        box_touches = sum(
            1
            for ev in team_touches
            if (ev.pitch_xy[0] > L - 7.5 if pos_x else ev.pitch_xy[0] < 7.5)
            and (3.0 <= ev.pitch_xy[1] <= W - 3.0)
        )
        peak_ball_kmh = max((ev.ball_speed_after_mps * 3.6 for ev in team_touches), default=0.0)

        # Box entries & presence: player positions inside opposing penalty box (7m x 12m)
        box_frames = 0
        box_entries = 0
        for s in ps_list:
            was_in_box = False
            for x, y in s.positions:
                in_box = (
                    (x > L - 7.0 if pos_x else x < 7.0) and (4.0 <= y <= W - 4.0)
                )
                if in_box:
                    box_frames += 1
                    if not was_in_box:
                        box_entries += 1
                was_in_box = in_box

        team_seqs = [sq for sq in sequences if sq.team == tm]
        longest_seq_passes = max((sq.passes for sq in team_seqs), default=0)
        avg_flow = (
            float(np.mean([f[tm] for f in team_flow_speed_kmh]))
            if team_flow_speed_kmh
            else 0.0
        )

        return {
            "distance_m": round(dist, 1),
            "distance_per_min_m": round(dist / dur_min, 1),
            "top_kmh": round(top_kmh, 1),
            "top_mph": round(top_kmh * 0.621371, 1),
            "avg_flow_kmh": round(avg_flow, 1),
            "peak_ball_kmh": round(peak_ball_kmh, 1),
            "touches": float(tchs),
            "touches_per_min": round(tchs / dur_min, 1),
            "passes": float(pses),
            "passes_attempted": float(passes_attempted),
            "pass_accuracy_pct": pass_acc,
            "passes_per_min": round(pses / dur_min, 1),
            "shots": float(shts),
            "shots_on_target": float(shts_ot),
            "interceptions": float(ints),
            "turnovers_lost": float(turnovers_lost),
            "sprints": float(sprs),
            "attack_pct": round(att, 1),
            "final_third_touches": float(ft_touches),
            "box_touches": float(box_touches),
            "box_entries": float(box_entries),
            "box_presence": round(box_frames / max(eff_fps, 1.0), 1),
            "possession_pct": round(poss_pct[tm], 1),
            "possession_sequences": float(len(team_seqs)),
            "longest_sequence_passes": float(longest_seq_passes),
            "right_foot": float(rf),
            "left_foot": float(lf),
            "headers": float(hdrs),
        }

    h2h = {"team_a": _team_agg(0), "team_b": _team_agg(1)}

    # Compute Opta-style Field Tilt (% share of attacking-third touches; fallback to attacking-zone presence)
    ft_a = h2h["team_a"]["final_third_touches"]
    ft_b = h2h["team_b"]["final_third_touches"]
    if ft_a + ft_b > 0:
        tilt_a = round(100.0 * ft_a / (ft_a + ft_b), 1)
    else:
        att_sum = max(h2h["team_a"]["attack_pct"] + h2h["team_b"]["attack_pct"], 1.0)
        tilt_a = round(100.0 * h2h["team_a"]["attack_pct"] / att_sum, 1)
    h2h["team_a"]["field_tilt_pct"] = tilt_a
    h2h["team_b"]["field_tilt_pct"] = round(100.0 - tilt_a, 1)

    tot_passes_comp = int(h2h["team_a"]["passes"] + h2h["team_b"]["passes"])
    tot_passes_att = int(h2h["team_a"]["passes_attempted"] + h2h["team_b"]["passes_attempted"])
    tot_shots = int(h2h["team_a"]["shots"] + h2h["team_b"]["shots"])
    tot_sot = int(h2h["team_a"]["shots_on_target"] + h2h["team_b"]["shots_on_target"])
    tot_turnovers = int(h2h["team_a"]["turnovers_lost"] + h2h["team_b"]["turnovers_lost"])
    tot_dist = round(h2h["team_a"]["distance_m"] + h2h["team_b"]["distance_m"], 1)
    tot_sprints = int(h2h["team_a"]["sprints"] + h2h["team_b"]["sprints"])
    avg_seq_dur = (
        round(float(np.mean([max(0.1, sq.end_s - sq.start_s) for sq in sequences])), 1)
        if sequences
        else 0.0
    )
    active_players = sum(1 for s in player_stats.values() if s.frames_seen >= min_stable_frames)

    match_summary = {
        "duration_s": round(duration_s, 1),
        "team_a": h2h["team_a"],
        "team_b": h2h["team_b"],
        "totals": {
            "duration_s": round(duration_s, 1),
            "active_players_tracked": active_players,
            "total_distance_m": tot_dist,
            "distance_per_min_m": round(tot_dist / dur_min, 1),
            "total_touches": len(touches),
            "touches_per_min": round(len(touches) / dur_min, 1),
            "total_passes_completed": tot_passes_comp,
            "total_passes_attempted": tot_passes_att,
            "overall_pass_accuracy_pct": round(100.0 * tot_passes_comp / tot_passes_att, 1) if tot_passes_att > 0 else 0.0,
            "passes_per_min": round(tot_passes_comp / dur_min, 1),
            "total_shots": tot_shots,
            "total_shots_on_target": tot_sot,
            "shots_per_min": round(tot_shots / dur_min, 1),
            "total_turnovers": tot_turnovers,
            "turnovers_per_min": round(tot_turnovers / dur_min, 1),
            "total_sprints": tot_sprints,
            "sprints_per_min": round(tot_sprints / dur_min, 1),
            "peak_player_speed_kmh": round(max(h2h["team_a"]["top_kmh"], h2h["team_b"]["top_kmh"]), 1),
            "peak_ball_speed_kmh": round(
                max(
                    max(h2h["team_a"]["peak_ball_kmh"], h2h["team_b"]["peak_ball_kmh"]),
                    float(np.max(ball_speeds_smooth) * 3.6) if len(ball_speeds_smooth) else 0.0,
                ),
                1,
            ),
            "avg_match_tempo_kmh": round(0.5 * (h2h["team_a"]["avg_flow_kmh"] + h2h["team_b"]["avg_flow_kmh"]), 1),
            "possession_sequences": len(sequences),
            "avg_sequence_duration_s": avg_seq_dur,
            "possession_balance_index": round(100.0 - abs(poss_pct[0] - poss_pct[1]), 1),
        },
    }

    # Normalized 6-axis Action DNA radar (0..100 scale relative to match max)
    axes = ["PASSING", "TOUCHES", "SPEED", "ATTACK ZONE", "PRESSING", "BOX / SHOTS"]
    raw_a = [
        h2h["team_a"]["passes"],
        h2h["team_a"]["touches"],
        h2h["team_a"]["top_kmh"],
        h2h["team_a"]["attack_pct"],
        h2h["team_a"]["interceptions"] + h2h["team_a"]["distance_m"] * 0.04,
        h2h["team_a"]["shots"] * 3.0 + h2h["team_a"]["box_presence"],
    ]
    raw_b = [
        h2h["team_b"]["passes"],
        h2h["team_b"]["touches"],
        h2h["team_b"]["top_kmh"],
        h2h["team_b"]["attack_pct"],
        h2h["team_b"]["interceptions"] + h2h["team_b"]["distance_m"] * 0.04,
        h2h["team_b"]["shots"] * 3.0 + h2h["team_b"]["box_presence"],
    ]
    dna_a, dna_b = [], []
    for va, vb in zip(raw_a, raw_b):
        denom = max(va, vb, 1.0)
        dna_a.append(round(100.0 * va / denom, 1))
        dna_b.append(round(100.0 * vb / denom, 1))

    # 7) Pick default Focus Player ("Wife Mode") & auto-highlight windows
    if focus_track_id is None or focus_track_id not in player_stats:
        candidates = sorted(
            player_stats.values(),
            key=lambda s: (s.touches * 18.0 + s.passes * 15.0 + s.distance_m + 0.04 * s.frames_seen),
            reverse=True,
        )
        focus_track_id = candidates[0].track_id if candidates else None

    highlight_windows: list[tuple[float, float]] = []
    if focus_track_id is not None and focus_track_id in player_stats:
        raw_windows: list[tuple[float, float]] = []
        for ev in touches:
            if ev.track_id == focus_track_id:
                raw_windows.append((max(0.0, ev.timestamp_s - 2.2), ev.timestamp_s + 3.2))
        fs = player_stats[focus_track_id]
        if fs.speeds_mps:
            peak_idx = int(np.argmax(fs.speeds_mps))
            if fs.speeds_mps[peak_idx] >= 3.2 or not raw_windows:
                pt = fs.timestamps[peak_idx]
                raw_windows.append((max(0.0, pt - 2.2), pt + 3.2))
        raw_windows.sort()
        for start, end in raw_windows:
            if highlight_windows and start <= highlight_windows[-1][1] + 1.0:
                highlight_windows[-1] = (highlight_windows[-1][0], max(highlight_windows[-1][1], end))
            else:
                highlight_windows.append((start, end))

    return MatchAnalytics(
        player_stats=player_stats,
        frame_speeds=frame_speeds,
        frame_cum_dist=frame_cum_dist,
        frame_possession_team=frame_poss_team,
        frame_possession_player=frame_poss_player,
        frame_seq_num=frame_seq_num,
        team_flow_speed_kmh=team_flow_speed_kmh,
        ball_speeds_mps=[float(x) for x in ball_speeds_smooth],
        touches=touches,
        transfers=transfers,
        sequences=sequences,
        team_possession_pct=poss_pct,
        action_dna={"axes": axes, "team_a": dna_a, "team_b": dna_b},
        head_to_head=h2h,
        match_summary=match_summary,
        focus_track_id=focus_track_id,
        highlight_windows_s=highlight_windows,
    )
