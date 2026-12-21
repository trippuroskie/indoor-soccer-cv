"""Tier 3 self-supervised in-domain indoor soccer ball dataset builder & fine-tuner.

Harvests high-confidence confirmed ball observations + hard-negative decoy patches
(penalty spots, spare balls, swaying nets, player cleats) from processed matches,
applies perspective-accurate box sizing + small-scale & motion-blur augmentations,
and fine-tunes `models/yolov9_soccer_ball.pt` into `models/indoor_ball_specialist.pt`.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.ball_tracker import compute_median_background, measure_patch_fg_motion
from src.calibration import PitchConfig, PitchProjector


MATCH_SOURCES = [
    ("smallpitch_md3", "data/clip_smallpitch_md3.mp4", "config/smallpitch_md3.json", "output/smallpitch_md3", 1),
    ("smallpitch_md2", "data/clip_smallpitch_md2.mp4", "config/smallpitch_md2.json", "output/smallpitch_md2", 1),
    ("northvan_mar14", "data/clip_U7_live.mp4", "config/northvan_6v6.json", "output/northvan_demo", 2),
    ("northvan_may6", "data/clip_northvan_may6.mp4", "config/northvan_may6.json", "output/northvan_may6", 2),
]


def _estimate_ball_radius_px(H_inv: np.ndarray, mx: float, my: float) -> float:
    """Estimate perspective-accurate pixel radius of an indoor soccer ball (~0.22m dia) at (mx, my)."""
    pts = np.array(
        [[[mx, my]], [[mx + 0.14, my]], [[mx - 0.14, my]], [[mx, my + 0.14]], [[mx, my - 0.14]]],
        dtype=np.float32,
    )
    px = cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
    c = px[0]
    dists = np.linalg.norm(px[1:] - c, axis=1)
    r = float(np.median(dists))
    return float(np.clip(r, 5.5, 24.0))


def _apply_motion_blur(img: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((ksize, ksize), dtype=np.float32)
    k[ksize // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (ksize, ksize))
    s = float(k.sum())
    if s > 1e-6:
        k /= s
    return cv2.filter2D(img, -1, k)


def _write_sample(
    img_dir: Path,
    lbl_dir: Path,
    stem: str,
    crop: np.ndarray,
    boxes_xyxy: list[tuple[float, float, float, float]],
) -> None:
    h, w = crop.shape[:2]
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = []
    for x1, y1, x2, y2 in boxes_xyxy:
        x1c = max(0.0, min(float(w - 1), x1))
        y1c = max(0.0, min(float(h - 1), y1))
        x2c = max(0.0, min(float(w), x2))
        y2c = max(0.0, min(float(h), y2))
        bw = x2c - x1c
        bh = y2c - y1c
        if bw >= 3.5 and bh >= 3.5:
            xc = (x1c + x2c) * 0.5 / float(w)
            yc = (y1c + y2c) * 0.5 / float(h)
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw / float(w):.6f} {bh / float(h):.6f}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def build_dataset(dataset_dir: Path, crop_size: int = 640, seed: int = 42) -> Path:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite {dataset_dir}. Choose an empty --dataset-dir "
            "or use --skip-build to reuse a prepared dataset."
        )
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train_pos": 0, "train_aug": 0, "train_neg": 0, "val_pos": 0, "val_neg": 0}

    for match_name, vid_p, cfg_p, out_p, stride in MATCH_SOURCES:
        tel_path = Path(out_p) / "telemetry.json"
        if not tel_path.exists() or not Path(vid_p).exists():
            print(f"[dataset] Skipping missing {match_name}")
            continue

        proj = PitchProjector(PitchConfig.from_json(cfg_p))
        H_inv = np.linalg.inv(proj.homography)
        bg_bgr = compute_median_background(vid_p, proj, n_samples=21)
        tel = json.load(open(tel_path))
        frames = tel["frames"]

        # Collect confirmed (is_interp == 0) ball frames
        confirmed: dict[int, tuple[float, float, float]] = {}  # proc_idx -> (cx, cy, r_px)
        for fi, fr_d in enumerate(frames):
            b = fr_d.get("b")
            if b is not None and b[2] == 0:
                mx, my = float(b[0]), float(b[1])
                pt = cv2.perspectiveTransform(np.array([[[mx, my]]], dtype=np.float32), H_inv)[0, 0]
                cx, cy = float(pt[0]), float(pt[1])
                r_px = _estimate_ball_radius_px(H_inv, mx, my)
                confirmed[fi] = (cx, cy, r_px)

        sorted_fis = sorted(confirmed.keys())
        if not sorted_fis:
            continue

        # Contiguous temporal 15% val block in the middle-late portion to prevent adjacent-frame leakage
        n_conf = len(sorted_fis)
        val_start = int(0.72 * n_conf)
        val_end = min(n_conf, val_start + max(15, int(0.16 * n_conf)))
        val_set = set(sorted_fis[val_start:val_end])
        # Leave a 5-frame buffer around val block excluded from train
        buffer_set = set()
        if val_set:
            vmin, vmax = min(val_set), max(val_set)
            for fi in sorted_fis:
                if (vmin - 6 <= fi < vmin) or (vmax < fi <= vmax + 6):
                    buffer_set.add(fi)

        poly_xs = proj.play_poly[:, 0, 0]
        poly_ys = proj.play_poly[:, 0, 1]
        px_min, px_max = int(np.min(poly_xs)), int(np.max(poly_xs))
        py_min, py_max = int(np.min(poly_ys)), int(np.max(poly_ys))

        cap = cv2.VideoCapture(vid_p)
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_needed = {fi * stride: fi for fi in sorted_fis if fi not in buffer_set}
        max_raw = max(raw_needed.keys())

        raw_i = 0
        while raw_i <= max_raw:
            ok, frame = cap.read()
            if not ok:
                break
            if raw_i not in raw_needed:
                raw_i += 1
                continue

            fi = raw_needed[raw_i]
            raw_i += 1
            frame = proj.undistort_frame(frame)
            cx, cy, r_px = confirmed[fi]

            # Sanity-verify foreground contrast vs static background (skip any stale/occluded outlier)
            fg_diff, _ = measure_patch_fg_motion(
                frame, None, bg_bgr, cx - r_px, cy - r_px, cx + r_px, cy + r_px
            )
            if fg_diff < 22.0:
                continue

            split = "val" if fi in val_set else "train"
            img_dir = dataset_dir / "images" / split
            lbl_dir = dataset_dir / "labels" / split

            # 1) Native 1:1 640x640 crop with random offset so ball appears across entire frame
            margin = max(28, int(r_px * 2.2))
            off_x = rng.randint(margin, crop_size - margin)
            off_y = rng.randint(margin, crop_size - margin)
            x0 = max(0, min(vid_w - crop_size, int(round(cx - off_x))))
            y0 = max(0, min(vid_h - crop_size, int(round(cy - off_y))))
            crop = frame[y0 : y0 + crop_size, x0 : x0 + crop_size]
            bx1, by1 = cx - r_px - x0, cy - r_px - y0
            bx2, by2 = cx + r_px - x0, cy + r_px - y0
            _write_sample(img_dir, lbl_dir, f"{match_name}_f{fi:04d}_nat", crop, [(bx1, by1, bx2, by2)])
            stats[f"{split}_pos"] += 1

            if split == "train":
                # 2) Scale-down (0.55x–0.72x) wide crop resized to 640x640 -> teaches 6–9px far-end balls!
                if rng.random() < 0.45:
                    scale = rng.uniform(0.55, 0.72)
                    src_side = min(vid_h, int(round(crop_size / scale)))
                    s_off_x = rng.randint(int(src_side * 0.12), int(src_side * 0.88))
                    s_off_y = rng.randint(int(src_side * 0.12), int(src_side * 0.88))
                    sx0 = max(0, min(vid_w - src_side, int(round(cx - s_off_x))))
                    sy0 = max(0, min(vid_h - src_side, int(round(cy - s_off_y))))
                    wide = frame[sy0 : sy0 + src_side, sx0 : sx0 + src_side]
                    resized = cv2.resize(wide, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
                    sf = crop_size / float(src_side)
                    nbx1, nby1 = (cx - r_px - sx0) * sf, (cy - r_px - sy0) * sf
                    nbx2, nby2 = (cx + r_px - sx0) * sf, (cy + r_px - sy0) * sf
                    _write_sample(img_dir, lbl_dir, f"{match_name}_f{fi:04d}_tiny", resized, [(nbx1, nby1, nbx2, nby2)])
                    stats["train_aug"] += 1

                # 3) Motion-blur + lighting-jitter crop -> teaches fast passes & dim dome contrast
                if rng.random() < 0.30:
                    ksize = rng.choice([5, 7, 9])
                    ang = rng.uniform(0.0, 180.0)
                    blurred = _apply_motion_blur(crop, ksize, ang)
                    gamma = rng.uniform(0.72, 1.18)
                    blurred = np.clip(blurred.astype(np.float32) * gamma, 0, 255).astype(np.uint8)
                    pad_b = ksize * 0.35
                    _write_sample(
                        img_dir,
                        lbl_dir,
                        f"{match_name}_f{fi:04d}_blur",
                        blurred,
                        [(bx1 - pad_b, by1 - pad_b, bx2 + pad_b, by2 + pad_b)],
                    )
                    stats["train_aug"] += 1

            # 4) Hard-negative background crop (far from real ball, inside play area / penalty spots / nets)
            neg_prob = 0.35 if split == "train" else 0.25
            if rng.random() < neg_prob:
                nx_hi = max(1, min(vid_w - crop_size, px_max))
                nx_lo = max(0, min(nx_hi - 1, px_min - 40))
                ny_hi = max(1, min(vid_h - crop_size, py_max))
                ny_lo = max(0, min(ny_hi - 1, py_min - 180))
                for _attempt in range(8):
                    nx0 = int(np_rng.integers(nx_lo, nx_hi + 1))
                    ny0 = int(np_rng.integers(ny_lo, ny_hi + 1))
                    # Ensure real ball is cleanly outside this negative crop (with 40px safety margin)
                    if not (nx0 - 40 <= cx <= nx0 + crop_size + 40 and ny0 - 40 <= cy <= ny0 + crop_size + 40):
                        neg_crop = frame[ny0 : ny0 + crop_size, nx0 : nx0 + crop_size]
                        _write_sample(img_dir, lbl_dir, f"{match_name}_f{fi:04d}_neg", neg_crop, [])
                        stats[f"{split}_neg"] += 1
                        break

        cap.release()
        print(f"[dataset] Harvested {match_name}: {len(confirmed)} confirmed frames")

    yaml_path = dataset_dir / "indoor_ball.yaml"
    yaml_path.write_text(
        f"path: {dataset_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: ball\n"
    )
    print(f"[dataset] Complete! Stats: {stats} -> {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build indoor soccer ball dataset and fine-tune specialist detector")
    parser.add_argument("--base-weights", default="models/yolov9_soccer_ball.pt", help="Pretrained ball detector weights")
    parser.add_argument("--out-weights", default="models/indoor_ball_specialist.pt", help="Output fine-tuned weights")
    parser.add_argument("--dataset-dir", default="data/indoor_ball_ds", help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=5, help="Fine-tuning epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--lr0", type=float, default=0.0005, help="Initial AdamW learning rate")
    parser.add_argument("--mosaic", type=float, default=0.0, help="Mosaic augmentation probability")
    parser.add_argument("--name", default="indoor_ball_v2", help="Run name")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing dataset")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    yaml_path = dataset_dir / "indoor_ball.yaml"
    if not args.skip_build or not yaml_path.exists():
        yaml_path = build_dataset(dataset_dir, crop_size=args.imgsz)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Fine-tuning {args.base_weights} on {device} for {args.epochs} epochs (lr0={args.lr0}, mosaic={args.mosaic}) ...")
    model = YOLO(args.base_weights)
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=0.5,
        mosaic=args.mosaic,
        close_mosaic=2 if args.mosaic > 0 else 0,
        hsv_h=0.015,
        hsv_s=0.40,
        hsv_v=0.30,
        scale=0.30,
        fliplr=0.5,
        workers=4,
        project="output/train_runs",
        name=args.name,
        exist_ok=True,
        patience=8,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    out_pt = Path(args.out_weights)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)
    print(f"[train] Saved fine-tuned indoor specialist -> {out_pt}")


if __name__ == "__main__":
    main()
