"""Index a streamed cash-game video: one record per sampled frame.

Step 1 of collecting stream hands (see test_data/README.md).  Dumps a frame
every --every seconds, runs macOS text recognition on each, and stores what
the broadcast graphics say (pot, board cards showing, every text box).  The
next step, stream_hands.py, turns this into per-hand evidence sheets.

    python scripts/stream_index.py data/raw/streams/kpc/VIDEO.mp4

Needs: pip install ocrmac imageio-ffmpeg pillow   (macOS only)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

# Board cards sit in a fixed row above the pot bar (fractions of width/height).
BOARD_X0, BOARD_PITCH, BOARD_W = 533 / 1280, 44 / 1280, 40 / 1280
BOARD_Y0, BOARD_Y1 = 590 / 720, 636 / 720


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def dump_frames(video: Path, out: Path, every: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.jpg")):
        return
    subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-i", str(video), "-vf", f"fps=1/{every}",
                    "-q:v", "3", str(out / "f_%06d.jpg")], check=True)


def board_count(img: Image.Image) -> int:
    """How many board cards are showing: white card faces in the fixed slots."""
    w, h = img.size
    g = np.asarray(img.convert("L"), dtype=np.uint8)
    y0, y1 = int(BOARD_Y0 * h), int(BOARD_Y1 * h)
    n = 0
    for k in range(5):
        x0 = int((BOARD_X0 + k * BOARD_PITCH) * w)
        x1 = x0 + int(BOARD_W * w)
        if (g[y0:y1, x0:x1] > 215).mean() > 0.55:
            n += 1
        else:
            break
    return n


def read_frame(path: str) -> dict:
    from ocrmac import ocrmac
    img = Image.open(path).convert("RGB")
    res = ocrmac.OCR(img, recognition_level="accurate", language_preference=["en-US"]).recognize()
    boxes = [[t, round(x, 4), round(1 - y - h, 4), round(w, 4), round(h, 4)] for t, _, (x, y, w, h) in res]
    pot, bar = None, False
    for t, x, y, w, h in boxes:
        if y > 0.88 and "BLINDS" in t.upper():
            bar = True
        if y > 0.88 and 0.40 < x + w / 2 < 0.60 and re.fullmatch(r"[\d,\.]+[KM]?", t.strip()):
            pot = t.strip()
    return {"frame": Path(path).name, "pot": pot, "bar": bar, "board": board_count(img), "boxes": boxes}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--every", type=float, default=2.0, help="seconds between sampled frames")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    out = a.out or ROOT / "data" / "interim" / "streams" / a.video.stem
    frames = out / "frames"
    dump_frames(a.video, frames, a.every)
    paths = sorted(str(p) for p in frames.glob("*.jpg"))
    print(f"{len(paths)} frames")
    with Pool(a.workers) as pool, open(out / "index.jsonl", "w") as f:
        for i, rec in enumerate(pool.imap(read_frame, paths, chunksize=8)):
            rec["t"] = round(i * a.every, 1)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(i, rec["pot"], rec["board"], flush=True)
    print("wrote", out / "index.jsonl")


if __name__ == "__main__":
    main()
