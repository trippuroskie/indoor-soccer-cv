"""End-to-end Soccer Vision indoor 6v6 CV analytics CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analytics import compute_match_analytics
from src.calibration import PitchConfig, PitchProjector
from src.renderer import export_focus_highlights, render_annotated_video, render_dashboard
from src.tracking import run_tracking_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Soccer Vision indoor 6v6 CV analytics pipeline")
    parser.add_argument("--video", required=True, help="Input match video path")
    parser.add_argument("--calib", required=True, help="Pitch calibration JSON path")
    parser.add_argument("--out-dir", default="output/northvan_demo", help="Output directory")
    parser.add_argument("--model", default="yolo11m-seg.pt", help="Ultralytics YOLO-seg model weights")
    parser.add_argument("--stride", type=int, default=2, help="Process every Nth frame (2 = 30fps on 60fps video)")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frames")
    parser.add_argument("--focus-id", type=int, default=None, help="Optional track ID for Focus Player")
    parser.add_argument("--no-ball-tiling", action="store_true", help="Disable tiled small-ball fallback detection")
    parser.add_argument("--no-tier2", action="store_true", help="Disable Tier 2 ball models (YOLOv9-soccer, WASB-SBDT, BootsTAPNext)")
    parser.add_argument("--no-pose", action="store_true", help="Skip cropped YOLO11-pose on touch frames")
    parser.add_argument("--skip-video-render", action="store_true", help="Skip re-rendering annotated_match.mp4")
    parser.add_argument("--match-id", default=None, help="Short slug ID for multi-match manifest")
    parser.add_argument("--match-title", default=None, help="Human-readable match title")
    parser.add_argument("--venue", default=None, help="Venue or camera setup label")
    parser.add_argument("--team-a-name", default="Team A", help="Display name for Team A (cluster 0 / darker kit)")
    parser.add_argument("--team-b-name", default="Team B", help="Display name for Team B (cluster 1 / lighter kit)")
    parser.add_argument("--source-url", default=None, help="Public video URL")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    avatars_dir = out_dir / "avatars"

    pitch_cfg = PitchConfig.from_json(args.calib)
    projector = PitchProjector(pitch_cfg)

    frames_data, _track_teams, player_codes, player_avatars, meta = run_tracking_pipeline(
        video_path=args.video,
        projector=projector,
        avatars_dir=avatars_dir,
        model_name=args.model,
        frame_stride=args.stride,
        max_frames=args.max_frames,
        use_ball_tiling=not args.no_ball_tiling,
        use_tier2=not args.no_tier2,
    )

    analytics = compute_match_analytics(
        frames_data=frames_data,
        eff_fps=meta["eff_fps"],
        pitch_cfg=pitch_cfg,
        player_codes=player_codes,
        player_avatars=player_avatars,
        video_path=args.video,
        focus_track_id=args.focus_id,
        run_pose_on_touches=not args.no_pose,
    )

    out_video = str(out_dir / "annotated_match.mp4")
    out_preview = str(out_dir / "preview_frame.jpg")
    out_dashboard = str(out_dir / "match_dashboard.png")
    out_highlight = str(out_dir / "focus_highlights.mp4")
    out_stats = out_dir / "match_stats.json"
    out_telemetry = out_dir / "telemetry.json"

    if not args.skip_video_render:
        render_annotated_video(
            video_path=args.video,
            out_video_path=out_video,
            preview_frame_path=out_preview,
            frames_data=frames_data,
            analytics=analytics,
            pitch_cfg=pitch_cfg,
            frame_stride=args.stride,
            eff_fps=meta["eff_fps"],
        )

    render_dashboard(
        out_png_path=out_dashboard,
        analytics=analytics,
        pitch_cfg=pitch_cfg,
        meta=meta,
    )

    hl_path = (
        export_focus_highlights(out_video, out_highlight, analytics.highlight_windows_s)
        if not args.skip_video_render
        else (out_highlight if Path(out_highlight).exists() else None)
    )

    match_id = args.match_id or out_dir.name
    raw_video_rel = "/" + str(Path(args.video)).lstrip("./")
    base_url = "/" + str(out_dir).lstrip("./")
    match_info = {
        "id": match_id,
        "title": args.match_title or pitch_cfg.name.replace("_", " ").title(),
        "venue": args.venue or pitch_cfg.name,
        "team_a_name": args.team_a_name,
        "team_b_name": args.team_b_name,
        "source_url": args.source_url,
        "raw_video": raw_video_rel,
        "base_url": base_url,
    }

    stats_payload = {
        "match_info": match_info,
        "meta": meta,
        "pitch": {
            "name": pitch_cfg.name,
            "length_m": pitch_cfg.pitch_length_m,
            "width_m": pitch_cfg.pitch_width_m,
        },
        "team_possession_pct": {
            "team_a": round(analytics.team_possession_pct[0], 1),
            "team_b": round(analytics.team_possession_pct[1], 1),
        },
        "total_touches": len(analytics.touches),
        "completed_passes": sum(1 for t in analytics.transfers if t.is_pass),
        "turnovers": sum(1 for t in analytics.transfers if not t.is_pass),
        "shots": sum(1 for e in analytics.touches if e.action == "SHOT"),
        "shots_on_target": sum(1 for e in analytics.touches if e.action == "SHOT" and e.is_on_target),
        "focus_track_id": analytics.focus_track_id,
        "focus_code": player_codes.get(analytics.focus_track_id, "") if analytics.focus_track_id is not None else "",
        "highlight_clip": hl_path,
        "highlight_windows_s": [[round(a, 2), round(b, 2)] for a, b in analytics.highlight_windows_s],
        "action_dna": analytics.action_dna,
        "head_to_head": analytics.head_to_head,
        "match_summary": analytics.match_summary,
        "players": [
            {
                "track_id": s.track_id,
                "code": s.code,
                "team": s.team,
                "avatar": f"avatars/{s.avatar}" if s.avatar else None,
                "frames_seen": s.frames_seen,
                "distance_m": round(s.distance_m, 1),
                "top_speed_kmh": round(s.top_speed_mps * 3.6, 1),
                "top_speed_mph": round(s.top_speed_mps * 2.23694, 1),
                "avg_speed_kmh": round(s.avg_speed_mps * 3.6, 1),
                "sprints": s.sprint_count,
                "touches": s.touches,
                "passes": s.passes,
                "shots": s.shots,
                "shots_on_target": s.shots_on_target,
                "interceptions": s.interceptions,
                "right_foot": s.right_foot_touches,
                "left_foot": s.left_foot_touches,
                "headers": s.headers,
            }
            for s in sorted(analytics.player_stats.values(), key=lambda x: (x.touches * 12 + x.distance_m), reverse=True)
        ],
    }
    out_stats.write_text(json.dumps(stats_payload, indent=2))

    # Rich per-frame telemetry for the live Soccer Vision UI
    telemetry_frames = []
    for fpos, fd in enumerate(frames_data):
        telemetry_frames.append(
            {
                "t": round(fd.timestamp_s, 3),
                "seq": analytics.frame_seq_num[fpos],
                "pt": analytics.frame_possession_team[fpos],
                "pp": analytics.frame_possession_player[fpos],
                "bs": round(analytics.ball_speeds_mps[fpos] * 3.6, 1),  # km/h
                "f0": analytics.team_flow_speed_kmh[fpos][0],
                "f1": analytics.team_flow_speed_kmh[fpos][1],
                "b": (
                    [round(fd.ball.pitch_xy[0], 2), round(fd.ball.pitch_xy[1], 2), 1 if fd.ball.is_interpolated else 0]
                    if fd.ball is not None
                    else None
                ),
                "p": [
                    [
                        p.track_id,
                        p.code,
                        p.team,
                        round(p.pitch_xy[0], 2),
                        round(p.pitch_xy[1], 2),
                        round(analytics.frame_speeds.get((fpos, p.track_id), 0.0) * 3.6, 1),  # km/h
                        round(analytics.frame_cum_dist.get((fpos, p.track_id), 0.0), 1),  # cumulative m
                    ]
                    for p in fd.players
                ],
            }
        )

    telemetry_payload = {
        "summary": stats_payload,
        "sequences": [
            {
                "seq_num": seq.seq_num,
                "team": seq.team,
                "start_s": seq.start_s,
                "end_s": seq.end_s,
                "passes": seq.passes,
                "touches": seq.touches,
                "events": seq.events,
            }
            for seq in analytics.sequences
        ],
        "touches": [
            {
                "t": round(ev.timestamp_s, 2),
                "id": ev.track_id,
                "code": ev.code,
                "team": ev.team,
                "x": round(ev.pitch_xy[0], 2),
                "y": round(ev.pitch_xy[1], 2),
                "action": ev.action,
                "is_on_target": ev.is_on_target,
                "body_part": ev.body_part,
                "ball_kmh": round(ev.ball_speed_after_mps * 3.6, 1),
            }
            for ev in analytics.touches
        ],
        "transfers": [
            {
                "t": round(tr.timestamp_s, 2),
                "from": tr.from_track,
                "to": tr.to_track,
                "from_code": tr.from_code,
                "to_code": tr.to_code,
                "from_team": tr.from_team,
                "to_team": tr.to_team,
                "is_pass": tr.is_pass,
            }
            for tr in analytics.transfers
        ],
        "player_series": {
            str(tid): {
                "code": s.code,
                "team": s.team,
                "t": [round(t, 2) for t in s.timestamps[::2]],
                "spd_kmh": [round(v * 3.6, 1) for v in s.speeds_mps[::2]],
                "xy": [[round(x, 2), round(y, 2)] for x, y in s.positions[::2]],
            }
            for tid, s in analytics.player_stats.items()
            if s.frames_seen >= 15
        },
        "frames": telemetry_frames,
    }
    out_telemetry.write_text(json.dumps(telemetry_payload))

    # Update output/matches_manifest.json for multi-match comparison & switching in the UI
    manifest_path = out_dir.parent / "matches_manifest.json"
    manifest: list[dict] = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = []
    manifest_entry = {
        **match_info,
        "stats_url": f"{base_url}/match_stats.json",
        "telemetry_url": f"{base_url}/telemetry.json",
        "preview_url": f"{base_url}/preview_frame.jpg",
        "duration_s": analytics.match_summary["duration_s"],
        "meta": {
            "raw_tracks": meta["raw_tracks"],
            "stitched_tracks": meta["stitched_tracks"],
            "ball_raw_rate": round(meta["ball_raw_rate"], 3),
            "ball_filled_rate": round(meta["ball_filled_rate"], 3),
            "width": meta["width"],
            "height": meta["height"],
            "eff_fps": round(meta["eff_fps"], 1),
        },
        "totals": analytics.match_summary["totals"],
        "team_a": analytics.match_summary["team_a"],
        "team_b": analytics.match_summary["team_b"],
    }
    manifest = [m for m in manifest if m.get("id") != match_id]
    manifest.append(manifest_entry)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"[done] Saved stats JSON -> {out_stats}")
    print(f"[done] Saved telemetry  -> {out_telemetry} ({len(telemetry_frames)} frames)")
    print(f"[done] Updated manifest -> {manifest_path} ({len(manifest)} matches)")
    print("\n=== Top Stitched Players ===")
    for row in stats_payload["players"][:8]:
        star = "★" if row["track_id"] == analytics.focus_track_id else " "
        print(
            f" {star} {row['code']:3s} (id={row['track_id']:3d}, Team {row['team']}) | "
            f"dist={row['distance_m']:5.1f}m | top={row['top_speed_kmh']:4.1f} km/h | "
            f"touches={row['touches']} (R:{row['right_foot']}/L:{row['left_foot']}) | "
            f"passes={row['passes']} | shots={row['shots']}"
        )


if __name__ == "__main__":
    main()
