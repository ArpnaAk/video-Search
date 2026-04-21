"""
Results persistence and HTML report generation.
"""

import json
import csv
import time
import base64
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def save_results_json(results: list[dict], output_dir: str = "results") -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"results_{ts}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved: {path}")
    return str(path)


def save_results_csv(results: list[dict], output_dir: str = "results") -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"results_{ts}.csv"
    if not results:
        return str(path)
    fieldnames = ["query", "timestamp", "timestamp_sec", "score", "frame_path", "video_path"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    logger.info(f"CSV saved: {path}")
    return str(path)


def _img_to_b64(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return ""


def render_html_report(results: list[dict], query: str, latency_ms: float, output_dir: str = "results") -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"report_{ts}.html"

    cards = ""
    for r in results:
        b64 = _img_to_b64(r["frame_path"])
        img_html = f'<img src="data:image/jpeg;base64,{b64}" alt="frame"/>' if b64 else "<div class='no-img'>No thumbnail</div>"
        score_pct = min(100, max(0, int(r["score"] * 100)))
        cards += f"""
        <div class="card">
          {img_html}
          <div class="info">
            <span class="ts">⏱ {r['timestamp']}</span>
            <div class="score-bar"><div class="score-fill" style="width:{score_pct}%"></div></div>
            <span class="score-label">Score: {r['score']:.3f}</span>
            <span class="video">{Path(r['video_path']).name}</span>
          </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>VideoSearch Results</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background: #0f0f14; color: #eee; margin: 0; padding: 20px; }}
  h1 {{ color: #7c6af7; }}
  .meta {{ color: #888; margin-bottom: 20px; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 16px; }}
  .card {{ background: #1a1a24; border-radius: 10px; overflow: hidden; width: 300px; box-shadow: 0 4px 12px #0006; }}
  .card img {{ width: 100%; height: 170px; object-fit: cover; }}
  .no-img {{ width: 100%; height: 170px; background: #222; display:flex; align-items:center; justify-content:center; color:#555; }}
  .info {{ padding: 10px 12px; }}
  .ts {{ font-size: 1.1em; font-weight: bold; color: #a78bfa; }}
  .score-bar {{ background: #333; border-radius: 4px; height: 6px; margin: 8px 0 4px; }}
  .score-fill {{ background: linear-gradient(90deg, #7c6af7, #a78bfa); height: 100%; border-radius: 4px; }}
  .score-label {{ font-size: 0.8em; color: #888; }}
  .video {{ display: block; font-size: 0.75em; color: #555; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
</style>
</head>
<body>
  <h1>🎬 VideoSearch Results</h1>
  <div class="meta">
    Query: <strong>"{query}"</strong> &nbsp;|&nbsp;
    {len(results)} results &nbsp;|&nbsp;
    Latency: {latency_ms:.1f}ms &nbsp;|&nbsp;
    {ts}
  </div>
  <div class="grid">{cards}</div>
</body>
</html>"""

    with open(path, "w") as f:
        f.write(html)
    logger.info(f"HTML report: {path}")
    return str(path)
