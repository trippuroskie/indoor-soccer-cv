"""Mask-aware Re-ID appearance extraction, offline spatiotemporal tracklet stitching, and player avatar cropping."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def extract_reid_embedding(
    frame: np.ndarray,
    bbox: np.ndarray,
    mask_poly: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    Extract a normalized 3-zone (torso, shorts, socks/shoes) Lab+HSV appearance embedding.
    Uses the segmentation polygon when available to eliminate green turf background noise.
    """
    h_img, w_img = frame.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w_img, int(bbox[2]))
    y2 = min(h_img, int(bbox[3]))
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 24:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    # Build foreground mask inside crop
    if mask_poly is not None and len(mask_poly) >= 3:
        fg = np.zeros((bh, bw), dtype=np.uint8)
        shifted = (mask_poly - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(fg, [shifted], 1)
        valid_fg = fg > 0
    else:
        valid_fg = np.ones((bh, bw), dtype=bool)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    turf_mask = (hsv[:, :, 0] >= 34) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 42) & (hsv[:, :, 2] >= 30)
    valid = valid_fg & (~turf_mask)
    if valid.sum() < 25:
        valid = valid_fg if valid_fg.sum() >= 20 else np.ones((bh, bw), dtype=bool)

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

    # Split vertically into 3 anatomical bands: torso (15%-52%), shorts (52%-76%), socks/cleats (76%-98%)
    zones = [
        (int(bh * 0.15), int(bh * 0.52), 2.0),
        (int(bh * 0.52), int(bh * 0.76), 1.0),
        (int(bh * 0.76), int(bh * 0.98), 0.9),
    ]
    feats: list[np.ndarray] = []
    for zy1, zy2, weight in zones:
        zy2 = max(zy1 + 1, min(bh, zy2))
        z_mask = valid[zy1:zy2, :]
        z_lab = lab[zy1:zy2, :]
        z_hsv = hsv[zy1:zy2, :]
        if z_mask.sum() < 8:
            # Fallback to uniform zero vector for missing band
            feats.append(np.zeros(24, dtype=np.float32))
            continue

        pix_lab = z_lab[z_mask]
        pix_hsv = z_hsv[z_mask]

        h_l, _ = np.histogram(pix_lab[:, 0], bins=8, range=(0, 256), density=False)
        h_a, _ = np.histogram(pix_lab[:, 1], bins=6, range=(90, 175), density=False)
        h_b, _ = np.histogram(pix_lab[:, 2], bins=6, range=(90, 175), density=False)
        h_h, _ = np.histogram(pix_hsv[:, 0], bins=4, range=(0, 180), density=False)

        vec = np.concatenate([h_l, h_a, h_b, h_h]).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-6)
        feats.append(vec * weight)

    emb = np.concatenate(feats).astype(np.float32)
    norm = float(np.linalg.norm(emb))
    if norm < 1e-6:
        return None
    return emb / norm


def extract_team_feature(
    frame: np.ndarray,
    bbox: np.ndarray,
    mask_poly: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Extract a clean torso-only feature vector for 2-team jersey clustering."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 24:
        return None

    cx1 = max(0, int(x1 + 0.20 * bw))
    cx2 = min(w_img, int(x2 - 0.20 * bw))
    cy1 = max(0, int(y1 + 0.17 * bh))
    cy2 = min(h_img, int(y1 + 0.52 * bh))
    if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
        return None

    crop = frame[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    if mask_poly is not None and len(mask_poly) >= 3:
        fg = np.zeros((ch, cw), dtype=np.uint8)
        shifted = (mask_poly - np.array([[cx1, cy1]], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(fg, [shifted], 1)
        valid_fg = fg > 0
    else:
        valid_fg = np.ones((ch, cw), dtype=bool)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    turf_mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35)
    valid = valid_fg & (~turf_mask)
    if valid.sum() < 12:
        valid = valid_fg if valid_fg.sum() >= 10 else np.ones((ch, cw), dtype=bool)

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    valid_lab = lab[valid]
    valid_hsv = hsv[valid].astype(np.float32)

    med_lab = np.median(valid_lab, axis=0) / 255.0
    p80_l = np.percentile(valid_lab[:, 0], 80) / 255.0
    std_l = np.std(valid_lab[:, 0]) / 128.0
    bright_frac = float(np.mean(valid_lab[:, 0] > 140))
    med_sat = np.median(valid_hsv[:, 1]) / 255.0

    return np.array(
        [
            med_lab[0] * 2.0,
            p80_l * 2.5,
            bright_frac * 2.5,
            std_l * 1.5,
            (med_lab[1] - 0.5) * 2.0,
            (med_lab[2] - 0.5) * 2.0,
            med_sat * 1.0,
        ],
        dtype=np.float32,
    )


@dataclass
class _Tracklet:
    tid: int
    team: int
    frames: set[int]
    start_t: float
    end_t: float
    start_xy: np.ndarray
    end_xy: np.ndarray
    emb: Optional[np.ndarray]
    member_ids: list[int] = field(default_factory=list)


def stitch_tracklets(
    frames_data: list,
    track_teams: dict[int, int],
    track_embeddings: dict[int, list[np.ndarray]],
    max_gap_s: float = 5.5,
    max_speed_mps: float = 8.8,
) -> tuple[dict[int, int], int, int]:
    """
    Merge fragmented BoT-SORT tracklets using spatiotemporal reachability + Re-ID cosine similarity.

    Returns:
        id_map: {old_track_id -> stitched_canonical_id}
        raw_count: number of raw tracks before stitching
        stitched_count: number of canonical tracks after stitching
    """
    obs_by_tid: dict[int, list[tuple[int, float, np.ndarray]]] = defaultdict(list)
    for fpos, fd in enumerate(frames_data):
        for p in fd.players:
            obs_by_tid[p.track_id].append((fpos, fd.timestamp_s, np.array(p.pitch_xy, dtype=np.float32)))

    tracklets: dict[int, _Tracklet] = {}
    for tid, obs in obs_by_tid.items():
        obs.sort(key=lambda x: x[0])
        embs = track_embeddings.get(tid, [])
        mean_emb = None
        if embs:
            m = np.mean(np.stack(embs, axis=0), axis=0)
            n = float(np.linalg.norm(m))
            if n > 1e-6:
                mean_emb = m / n
        tracklets[tid] = _Tracklet(
            tid=tid,
            team=track_teams.get(tid, 0),
            frames={o[0] for o in obs},
            start_t=obs[0][1],
            end_t=obs[-1][1],
            start_xy=obs[0][2],
            end_xy=obs[-1][2],
            emb=mean_emb,
            member_ids=[tid],
        )

    raw_count = len(tracklets)

    # Iteratively merge the best spatiotemporally + visually compatible pair (A ends before B starts)
    while True:
        best_score = -1.0
        best_pair: Optional[tuple[int, int]] = None
        tlist = list(tracklets.values())

        for a in tlist:
            for b in tlist:
                if a.tid == b.tid:
                    continue
                if a.team != b.team:
                    continue
                gap_s = b.start_t - a.end_t
                if gap_s < -0.05 or gap_s > max_gap_s:
                    continue
                if a.frames & b.frames:
                    continue

                dist_m = float(np.linalg.norm(b.start_xy - a.end_xy))
                max_reach = max(2.4, max_speed_mps * max(gap_s, 0.25))
                if dist_m > max_reach:
                    continue

                if a.emb is not None and b.emb is not None:
                    cos_sim = float(np.dot(a.emb, b.emb))
                else:
                    cos_sim = 0.75

                # Relax appearance threshold slightly when spatially right next to where track A vanished
                min_sim = 0.72 if (dist_m < 2.2 and gap_s < 1.5) else 0.82
                if cos_sim < min_sim:
                    continue

                # Prefer higher visual similarity, shorter gap, and smaller jump distance
                spatial_bonus = max(0.0, 1.0 - dist_m / (max_reach + 1e-3))
                time_bonus = max(0.0, 1.0 - max(0.0, gap_s) / max_gap_s)
                score = cos_sim * 2.0 + spatial_bonus * 0.7 + time_bonus * 0.4
                if score > best_score:
                    best_score = score
                    best_pair = (a.tid, b.tid)

        if best_pair is None:
            break

        aid, bid = best_pair
        a = tracklets[aid]
        b = tracklets.pop(bid)
        a.frames |= b.frames
        a.end_t = max(a.end_t, b.end_t)
        a.end_xy = b.end_xy
        a.member_ids.extend(b.member_ids)
        if a.emb is not None and b.emb is not None:
            merged = a.emb + b.emb
            a.emb = merged / max(float(np.linalg.norm(merged)), 1e-6)
        elif b.emb is not None:
            a.emb = b.emb

    # Build mapping old_id -> canonical_id and relabel frames_data in-place
    id_map: dict[int, int] = {}
    for canon_id, tr in tracklets.items():
        for mid in tr.member_ids:
            id_map[mid] = canon_id

    for fd in frames_data:
        seen_in_frame: set[int] = set()
        deduped = []
        for p in fd.players:
            p.track_id = id_map.get(p.track_id, p.track_id)
            p.team = track_teams.get(p.track_id, p.team)
            if p.track_id not in seen_in_frame:
                seen_in_frame.add(p.track_id)
                deduped.append(p)
        fd.players = deduped

    return id_map, raw_count, len(tracklets)


def assign_player_codes(frames_data: list) -> dict[int, str]:
    """Assign clean Padel-Vision-style codes (A1..A6 for Team 0, B1..B6 for Team 1) by playtime."""
    counts: dict[int, int] = defaultdict(int)
    teams: dict[int, int] = {}
    for fd in frames_data:
        for p in fd.players:
            counts[p.track_id] += 1
            teams[p.track_id] = p.team

    codes: dict[int, str] = {}
    for team_id, prefix in [(0, "A"), (1, "B")]:
        tids = sorted([tid for tid, tm in teams.items() if tm == team_id], key=lambda x: counts[x], reverse=True)
        for idx, tid in enumerate(tids, start=1):
            codes[tid] = f"{prefix}{idx}"
    return codes


def save_player_avatars(
    best_crops: dict[int, tuple[float, np.ndarray]],
    id_map: dict[int, int],
    player_codes: dict[int, str],
    avatars_dir: str | Path,
) -> dict[int, str]:
    """Save crisp square portrait thumbnails for each stitched player to display on live Player Cards."""
    out_dir = Path(avatars_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick highest-quality crop across all stitched members of each canonical ID
    best_by_canon: dict[int, tuple[float, np.ndarray]] = {}
    for old_id, (score, crop) in best_crops.items():
        cid = id_map.get(old_id, old_id)
        if cid not in best_by_canon or score > best_by_canon[cid][0]:
            best_by_canon[cid] = (score, crop)

    saved_paths: dict[int, str] = {}
    for cid, (_score, crop) in best_by_canon.items():
        code = player_codes.get(cid, f"P{cid}")
        h, w = crop.shape[:2]
        if h < 10 or w < 10:
            continue
        # Pad to square portrait focused on upper body + head
        side = max(w, min(h, int(w * 1.45)))
        crop_upper = crop[: min(h, side), :]
        uh, uw = crop_upper.shape[:2]
        pad_l = max(0, (side - uw) // 2)
        pad_r = max(0, side - uw - pad_l)
        pad_t = max(0, (side - uh) // 2)
        pad_b = max(0, side - uh - pad_t)
        square = cv2.copyMakeBorder(crop_upper, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        thumb = cv2.resize(square, (128, 128), interpolation=cv2.INTER_AREA)
        fname = f"{code}.jpg"
        cv2.imwrite(str(out_dir / fname), thumb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved_paths[cid] = fname
    return saved_paths
