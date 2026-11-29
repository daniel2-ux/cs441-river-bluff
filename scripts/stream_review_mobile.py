"""Build the phone version of the stream-hand review page.

    python scripts/stream_review_mobile.py [--out DIR]     # default: test_data/streams/mobile

Writes a folder that can be published as one web page:

    kpc-review.html   the page (copy of scripts/stream_review_mobile.html)
    rows.json         one record per river bet
    evidence/...      the frames the page shows

Same rows as scripts/stream_review.py.  The page keeps each tick in the browser
and, when it is opened as a published Claude artifact, also in that artifact's
shared store, so a check made on a phone shows up on the computer.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stream_review import STREAMS, collect_rows  # noqa: E402

AUDIT_LINE = re.compile(r"^\s*(agree|DISAGREE|no caption)\s+(\S+) .*? (\w{4}): typed cards make [\w ]+"
                        r"(?:; broadcast says '(.*)')?$")


def caption_audit() -> dict[tuple[str, str], tuple[str, str]]:
    """(hand id, hole cards) -> (agree / DISAGREE / no caption, caption text), from stream_audit.py."""
    files = sorted(str(p) for p in STREAMS.glob("*.txt"))
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "stream_audit.py"), *files],
                         capture_output=True, text=True)
    out = {}
    for line in res.stdout.splitlines():
        m = AUDIT_LINE.match(line)
        if m:
            out[(m.group(2), m.group(3))] = (m.group(1), m.group(4) or "")
    return out


def session_label(stem: str) -> str:
    m = re.fullmatch(r"kpc_s(\d)g(\d)(?:p(\d))?", stem)
    if not m:
        return stem
    return f"S{m.group(1)} Game {m.group(2)}" + (f" Part {m.group(3)}" if m.group(3) else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=STREAMS / "mobile")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    audit = caption_audit()
    records, images = [], set()
    for r in collect_rows():
        stem = Path(r["file"]).stem
        parts = [p.strip() for p in r["note"].split(",")]
        size = [0, 0]
        if r["img"]:
            images.add(r["img"])
            size = list(Image.open(STREAMS / r["img"]).size)
        status, caption = audit.get((r["id"], r["hole"]), ("no caption", ""))
        remarks = [ln.split("#", 1)[1].strip() for ln in r["typed"].splitlines()
                   if "#" in ln and not ln.lower().startswith("source:")]
        records.append({
            "key": f"{r['id']}.{r['k']}", "id": r["id"], "num": r["id"].rsplit("-", 1)[-1], "k": r["k"],
            "file": r["file"], "session": session_label(stem), "time": parts[1] if len(parts) > 1 else "",
            "link": r["link"], "img": r["img"] or "", "w": size[0], "h": size[1], "own_frame": r["own_frame"],
            "pos": r["pos"], "name": r["name"].replace("_", " "), "hole": r["hole"], "board": r["board_cards"],
            "added": round(r["added"]), "bet_to": round(r["bet_to"]), "pot": round(r["pot_before"]),
            "is_raise": r["is_raise"], "hs": None if r["hs_value"] is None else round(r["hs_value"], 2),
            "audit": status, "caption": caption, "remarks": remarks, "typed": r["typed"],
        })

    with open(a.out / "rows.json", "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n]\n")
    for rel in sorted(images):
        dst = a.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STREAMS / rel, dst)
    shutil.copyfile(ROOT / "scripts" / "stream_review_mobile.html", a.out / "kpc-review.html")
    (a.out / "files.json").write_text(json.dumps(["rows.json", *sorted(images)]))
    n_cap = sum(x["audit"] == "agree" for x in records)
    print(f"{len(records)} river bets, {len(images)} frames, {n_cap} bettors' cards confirmed by a caption -> {a.out}")


if __name__ == "__main__":
    main()
