# Indoor Soccer CV

I wanted to see how much of a 6v6 match I could reconstruct from one fixed camera. This project tracks players and the ball, maps them onto the pitch, and turns the results into a replay you can explore one touch at a time.

**[Open the interactive demo](https://trippuroskie.github.io/indoor-soccer-cv/)** · [Compare two clips](https://trippuroskie.github.io/indoor-soccer-cv/#compareMatchesSection) · [Analyze your own video](#analyze-your-own-video)

[![Annotated match frame showing player IDs, a highlighted player in yellow, and the path of the ball](docs/images/match.png)](https://www.youtube.com/watch?v=iqDbsw3RDV8)

*Local video output from [Small Pitch FC, Matchday 03](https://www.youtube.com/watch?v=iqDbsw3RDV8). Blue and orange mark the estimated teams. Yellow follows the selected player. The white trail shows the ball’s recent path.*

## Explore a match

[![Dashboard showing a tactical replay, player speeds, a pitch heatmap, match flow and team comparisons](docs/images/dashboard.png)](https://trippuroskie.github.io/indoor-soccer-cv/)

The demo opens in **Annotated** with player IDs, team outlines and the ball trail drawn on the actual video. Pause on a pass, switch to **Tracking replay**, and select the receiver on the pitch. Scrub back to see where the run started. Switching views keeps your place, speed and play/pause state.

The yellow highlight in the video is fixed when the clip is rendered. Selecting a different player updates the tactical replay and dashboard. If video playback fails, the tracking replay opens automatically.

Watch either 30-second excerpt from Small Pitch FC in the demo. **Original match** links to the full game on YouTube.

| Annotated demo | Original footage |
| --- | --- |
| [Matchday 03](https://trippuroskie.github.io/indoor-soccer-cv/?match=smallpitch_md3) | [Small Pitch FC · Red vs Black](https://www.youtube.com/watch?v=iqDbsw3RDV8) |
| [Matchday 02](https://trippuroskie.github.io/indoor-soccer-cv/?match=smallpitch_md2) | [Small Pitch FC · Tight Game](https://www.youtube.com/watch?v=S7c_eTMWuDM) |

### Reading the estimates

- **Detected** counts frames where the tracker accepted a ball observation. **Coverage** also includes positions filled between observations. In Tracking replay, a dashed ring marks a filled position. The ball disappears when the tracker has no estimate.
- **Possession, passes and shots** are inferred from proximity, motion and pitch geometry. A missed ball or a switched player ID can change several stats at once.
- **Player codes** are local to each clip. Tracking can split one player into several IDs. Distances and speeds depend on camera calibration.

The clips were also used to develop the ball tracker. These examples illustrate its behavior on familiar footage. Coverage does not measure localization accuracy.

## Run the demo locally

With Python 3.11 or newer, run these commands from a terminal. The replay needs only the standard library.

```sh
git clone https://github.com/trippuroskie/indoor-soccer-cv.git
cd indoor-soccer-cv
python3 -m src.serve_dashboard
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). The server prefers matches you have processed locally. Use [the bundled demo](http://127.0.0.1:8765/web/?demo) to revisit the examples. Press Ctrl+C to stop the server.

## Analyze your own video

Use an elevated, stationary camera with visible pitch markings. Start with a short clip. Install [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html) with libx264 support. Save your recording as `data/game.mp4`.

```sh
uv sync --locked
uv run python -m src.calibration --video data/game.mp4 \
  --out data/game.json --length 40 --width 20
```

Replace 40 and 20 with the pitch length and width in metres. Click at least four known points spread across the pitch, press **Q**, then enter each point’s coordinates in the terminal in the same order. For a 40 × 20 m pitch, the four corners could be `0 0`, `40 0`, `40 20` and `0 20`. Recalibrate if the camera moves or the image is cropped.

```sh
uv run python -m src.run_pipeline --video data/game.mp4 \
  --calib data/game.json --out-dir output/game --match-title "Friday 6v6" \
  --stride 1 --max-frames 300 --no-tier2
```

The first run needs internet access for the default YOLO segmentation and pose weights. Remove `--max-frames 300` to process the entire recording. Use a separate output directory per match. Keep paths relative to the repository root so the dashboard can load the files.

Start the local server above or refresh the page. You can switch between raw and annotated video, inspect the match summary, and explore the player roster. The pipeline writes video, telemetry and statistics under `output/game/` and updates `output/matches_manifest.json`.

### How the tracker works

1. YOLO segmentation and BoT-SORT produce short player tracks. Appearance and motion help reconnect IDs across occlusions.
2. A pitch homography converts image coordinates into metres. Kit colors group players into teams.
3. The ball tracker searches the frame and smaller crops, rejects static markings, and links plausible detections over time.
4. The analytics stage estimates touches, possession sequences, passes, shots and running distances. Pose estimation helps classify contact with the ball.

The baseline command skips optional ball models. For experiments, drop `--no-tier2` and place trusted checkpoints in `models/`. The pipeline checks for `indoor_ball_specialist.pt` or `yolov9_soccer_ball.pt`, [WASB](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md) as `wasb_soccer_best.pth.tar`, and [BootsTAPNext](https://github.com/google-deepmind/tapnet) as `bootstapnext.pth`. The demo used additional models including a locally fine-tuned specialist. Weights and training data are excluded, so a baseline run will give different results.

## Hosting

[GitHub Pages](https://trippuroskie.github.io/indoor-soccer-cv/) serves just the [web directory](web/) through the [deployment workflow](.github/workflows/pages.yml). To host a fork, change the workflow’s repository guard and the GitHub links, then select **GitHub Actions** as the Pages source in repository settings. Keep personal recordings, player images and private exports outside the published directory.

## Contributing

This is a personal project. Feel free to [fork it](https://github.com/trippuroskie/indoor-soccer-cv/fork) and adapt it to your own games. See [Contributing](CONTRIBUTING.md).

## License and credits

My original code is released under the [MIT License](LICENSE). Third-party code, models and match footage retain their own terms.

- The local pipeline uses [Ultralytics YOLO](https://www.ultralytics.com/license), available under AGPL-3.0 or an enterprise license. Review those terms before distributing or deploying a combined application. The MIT license here does not relicense Ultralytics or its weights.
- The [TAPNext implementation](src/tapnext/) comes from [Google DeepMind](https://github.com/google-deepmind/tapnet) under [Apache 2.0](src/tapnext/LICENSE). Imports were adapted for this package.
- The temporal ball detector follows [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) by Tarashima et al., BMVC 2023. See the [NTT Communications license](docs/WASB-LICENSE.md).
- The footage in the example frame and the two annotated excerpts belongs to its original rights holders and is excluded from the MIT license. The full recordings and separate player photos are not included.
