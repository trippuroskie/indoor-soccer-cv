// A looping clock for the bundled telemetry. Local matches use the real video clock.
class ReplayClock extends EventTarget {
  paused = true;
  duration = 1;
  offset = 0;
  rate = 1;

  get currentTime() {
    const elapsed = this.paused ? 0 : (performance.now() - this.start) / 1000;
    return (this.offset + elapsed * this.rate) % this.duration;
  }

  set currentTime(t) {
    this.offset = t;
    this.start = performance.now();
    this.dispatchEvent(new Event("seeked"));
  }

  get playbackRate() { return this.rate; }
  set playbackRate(rate) {
    this.currentTime = this.currentTime;
    this.rate = rate;
  }

  async play() {
    if (!this.paused) return;
    this.start = performance.now();
    this.paused = false;
    this.dispatchEvent(new Event("play"));
  }

  pause() {
    this.offset = this.currentTime;
    this.paused = true;
    this.dispatchEvent(new Event("pause"));
  }
}

// Draw directly from pitch coordinates in metres. Gaps stay empty and estimated
// ball positions have a dashed ring. No match footage is required for playback.
function drawReplay(canvas, data, index, focus) {
  const {ctx, w, h} = sizeCanvas(canvas);
  const {length_m: length, width_m: width} = data.summary.pitch;
  const scale = Math.min(w / (length + 4), (h - (w < 580 ? 36 : 60)) / (width + 1));
  const left = (w - length * scale) / 2;
  const top = (h - width * scale) / 2 + 8;
  const frame = data.frames[index];
  const radius = Math.max(7, Math.min(17, scale * 0.78));
  const circle = (x, y, r) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
  };

  ctx.fillStyle = "#071822";
  ctx.fillRect(0, 0, w, h);
  ctx.save();
  ctx.translate(left, top);
  ctx.scale(scale, scale);
  for (let i = 0; i < 10; i++) {
    ctx.fillStyle = i % 2 ? "#10504a" : "#104a46";
    ctx.fillRect(i * length / 10, 0, length / 10 + 0.01, width);
  }
  ctx.lineWidth = 1.6 / scale;
  ctx.strokeStyle = "#98dfc8aa";
  ctx.strokeRect(0, 0, length, width);
  ctx.beginPath();
  ctx.moveTo(length / 2, 0);
  ctx.lineTo(length / 2, width);
  ctx.stroke();
  circle(length / 2, width / 2, 3);
  ctx.stroke();
  for (const side of [0, length]) {
    const sign = side ? -1 : 1;
    ctx.strokeRect(side, width / 2 - 5, 5.5 * sign, 10);
    ctx.strokeRect(side, width / 2 - 1.6, -0.75 * sign, 3.2);
    ctx.fillStyle = "#afe7d7";
    circle(side + 4 * sign, width / 2, 0.1);
    ctx.fill();
  }
  // Keep the ball trail short and break it at missed detections.
  ctx.lineCap = "round";
  ctx.lineWidth = 3 / scale;
  for (let i = index; i > 0 && frame.t - data.frames[i].t < 0.6; i--) {
    const a = data.frames[i].b, b = data.frames[i-1].b;
    if (!a || !b) break;
    ctx.globalAlpha = 0.9 * (1 - (frame.t - data.frames[i].t) / 0.6);
    ctx.strokeStyle = "#fff";
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }
  ctx.restore();

  const dots = [];
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "bold " + Math.round(radius * 0.85) + "px system-ui";
  for (const [id, code, team, px, py] of frame.p) {
    const x = left + px * scale, y = top + py * scale;
    dots.push({id, x, y, r: radius + 5});
    if (id === focus) {
      circle(x, y, radius + 4);
      ctx.strokeStyle = COL_F;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    circle(x, y, radius);
    ctx.fillStyle = team === 0 ? "#355ad3" : "#c8421c";
    ctx.fill();
    ctx.strokeStyle = team === 0 ? "#b9ccff" : "#ffbf98";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.fillText(code, x, y, radius * 1.8);
  }
  if (frame.b) {
    const [px, py, estimated] = frame.b;
    const x = left + px * scale, y = top + py * scale;
    circle(x, y, radius * 0.46);
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.strokeStyle = "#08152b";
    ctx.lineWidth = 2;
    ctx.stroke();
    circle(x, y, radius * 0.8);
    ctx.strokeStyle = "#fff";
    if (estimated) ctx.setLineDash([3, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  return dots;
}
