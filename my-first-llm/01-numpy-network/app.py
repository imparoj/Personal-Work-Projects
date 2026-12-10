"""A local web page where you draw a digit and your trained network guesses it.

Run:  python app.py        then open  http://localhost:8000
Needs mnist_weights.npz, which `python train.py` creates.

Runs only on your computer (bound to 127.0.0.1). No login, nothing sent anywhere.
Uses only Python's standard library plus NumPy.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from network import TwoLayerNet

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "mnist_weights.npz"
PORT = 8000

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Digit recognizer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font-family: -apple-system, system-ui, sans-serif; max-width: 640px; margin: 24px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 1.3rem; }
  .row { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
  canvas { border: 2px solid #333; border-radius: 6px; background: #000; touch-action: none; cursor: crosshair; }
  button { font-size: 1rem; padding: 8px 14px; margin-top: 10px; }
  #guess { font-size: 4rem; font-weight: 700; line-height: 1; margin: 0 0 8px; }
  .bar { display: flex; align-items: center; gap: 8px; margin: 3px 0; font-variant-numeric: tabular-nums; }
  .bar span.label { width: 14px; }
  .bar .fill { height: 14px; background: #4a7bd0; border-radius: 3px; min-width: 1px; }
  .bar.top .fill { background: #2a9d4b; }
  p.hint { color: #666; font-size: .9rem; }
</style></head>
<body>
<h1>Draw a digit (0-9)</h1>
<p class="hint">Draw one big digit with your mouse or finger. The guess updates as you draw.</p>
<div class="row">
  <div>
    <canvas id="c" width="280" height="280"></canvas><br>
    <button id="clear">Clear</button>
  </div>
  <div style="flex:1; min-width:220px">
    <div id="guess">?</div>
    <div id="bars"></div>
  </div>
</div>
<script>
const c = document.getElementById('c'), ctx = c.getContext('2d');
ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 280, 280);
ctx.strokeStyle = '#fff'; ctx.lineWidth = 22; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
let drawing = false, last = null, timer = null;
function pos(e) { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * 280 / r.width, (e.clientY - r.top) * 280 / r.height]; }
c.addEventListener('pointerdown', e => { drawing = true; last = pos(e); c.setPointerCapture(e.pointerId);
  ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(last[0] + 0.1, last[1]); ctx.stroke(); });
c.addEventListener('pointermove', e => { if (!drawing) return; const p = pos(e);
  ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...p); ctx.stroke(); last = p;
  clearTimeout(timer); timer = setTimeout(predict, 120); });
c.addEventListener('pointerup', () => { drawing = false; predict(); });
document.getElementById('clear').onclick = () => { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 280, 280);
  document.getElementById('guess').textContent = '?'; document.getElementById('bars').innerHTML = ''; };

function pixels() {  // shrink 280x280 -> 28x28 by averaging 10x10 blocks
  const d = ctx.getImageData(0, 0, 280, 280).data, out = new Array(784).fill(0);
  for (let y = 0; y < 280; y++) for (let x = 0; x < 280; x++)
    out[Math.floor(y / 10) * 28 + Math.floor(x / 10)] += d[(y * 280 + x) * 4] / 255 / 100;
  return out;
}
async function predict() {
  const r = await fetch('/predict', { method: 'POST', body: JSON.stringify({ pixels: pixels() }) });
  const { probs, guess } = await r.json();
  document.getElementById('guess').textContent = guess;
  document.getElementById('bars').innerHTML = probs.map((p, i) =>
    `<div class="bar ${i === guess ? 'top' : ''}"><span class="label">${i}</span>` +
    `<div class="fill" style="width:${Math.round(p * 200)}px"></div><span>${(p * 100).toFixed(1)}%</span></div>`).join('');
}
</script></body></html>
"""


def center_like_mnist(img):
    """MNIST digits are centered by center of mass; do the same to hand-drawn input."""
    total = img.sum()
    if total < 1e-3:
        return img
    ys, xs = np.mgrid[0:28, 0:28]
    cy, cx = (img * ys).sum() / total, (img * xs).sum() / total
    return np.roll(img, (int(round(13.5 - cy)), int(round(13.5 - cx))), axis=(0, 1))


net = TwoLayerNet()


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        else:
            self._send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path != "/predict":
            return self._send(b"not found", "text/plain", 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 100_000:
                raise ValueError("body too large")
            px = np.array(json.loads(self.rfile.read(length))["pixels"], dtype=np.float32)
            if px.shape != (784,):
                raise ValueError("expected 784 pixels")
        except Exception as err:
            return self._send(json.dumps({"error": str(err)}).encode(), "application/json", 400)
        img = center_like_mnist(np.clip(px, 0, 1).reshape(28, 28)).reshape(1, 784)
        probs = net.softmax(net.forward(img))[0]
        out = {"probs": [float(p) for p in probs], "guess": int(probs.argmax())}
        self._send(json.dumps(out).encode(), "application/json")

    def log_message(self, *args):  # keep the terminal quiet
        pass


def main():
    if not WEIGHTS.exists():
        sys.exit("No trained weights found. Run `python train.py` first.")
    net.load(WEIGHTS)
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
