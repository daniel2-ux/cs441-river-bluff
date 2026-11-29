"""Build the page a person uses to check the stream hands against the video.

    python scripts/stream_review.py            # writes test_data/streams/review.html

One row per river bet: the evidence frame (hole cards, board, bet as the
broadcast showed them) next to what was typed, with a link to the moment in the
video.  Ticks and notes are kept in the browser; "Copy report" lists them.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from riverbluff.handstrength import hand_strength  # noqa: E402
from riverbluff.handtext import parse_text  # noqa: E402
from riverbluff.phh import validate_with_pokerkit  # noqa: E402
from riverbluff.replay import replay  # noqa: E402

STREAMS = ROOT / "test_data" / "streams"
SUIT = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}


# Frames chosen by hand, shown one above the other.  Two hands the index did not flag (typed from the
# frames), and two whose automatic frame misled the people checking:
#   s5g3 h005   no BET label was ever shown; the bet is the pot going 4,800 -> 21,800 before the fold
#   s7g2p2 h037 the broadcast first showed ELTON BET 2K, took it back and replayed the river as
#               ELTON CHECK, MC BET 2K, JEFF CALL 2K, ELTON FOLD; the automatic frame was the retracted one
MANUAL_FRAMES = {"kpc-s5g1-h053": ["f_005917.jpg"], "kpc-s5g3-h073": ["f_007724.jpg"],
                 "kpc-s5g3-h005": ["f_001272.jpg", "f_001275.jpg"], "kpc-s7g2p2-h037": ["f_002610.jpg"]}
_HANDS_CACHE: dict[str, list] = {}


def _save_evidence(frames: Path | list[Path], dst: Path, label: str) -> None:
    from stream_hands import evidence
    frames = frames if isinstance(frames, list) else [frames]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    for fr in frames:
        evidence(fr, dst, label)
        im = Image.open(dst).convert("RGB")
        im.thumbnail((1000, 1000))
        tiles.append(im)
    sheet = Image.new("RGB", (max(t.width for t in tiles), sum(t.height for t in tiles)), "black")
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height
    sheet.save(dst, quality=80)


def raise_frame(video_id: str, source_note: str, name: str, k: int) -> Path | None:
    """Frame in which the k-th river bettor's bet or raise label is on screen (k >= 1)."""
    import difflib
    import json
    from stream_hands import AGGR, rows, split_hands
    base = ROOT / "data" / "interim" / "streams" / video_id
    tm = re.search(r"(\d+):(\d\d):(\d\d)", source_note)
    if not tm or not (base / "index.jsonl").exists():
        return None
    if video_id not in _HANDS_CACHE:
        _HANDS_CACHE[video_id] = split_hands([json.loads(l) for l in open(base / "index.jsonl")])
    t0 = int(tm.group(1)) * 3600 + int(tm.group(2)) * 60 + int(tm.group(3))
    hand = min(_HANDS_CACHE[video_id], key=lambda hd: abs(hd[0]["t"] - t0))
    if abs(hand[0]["t"] - t0) > 30:
        return None
    want = name.replace("_", " ").upper()
    seen, order, shown = set(), [], 0
    for r in hand:
        shown = max(shown, r["board"])
        if shown < 5:
            continue
        for p in rows(r["boxes"]):
            key = (p["name"], p["act"])
            if p["act"] and AGGR.match(p["act"]) and key not in seen:
                seen.add(key)
                order.append((p["name"], r))
    hits = [r for n, r in order if difflib.SequenceMatcher(None, n, want).ratio() >= 0.75]
    if len(order) > k and difflib.SequenceMatcher(None, order[k][0], want).ratio() >= 0.75:
        return base / "frames" / order[k][1]["frame"]
    return base / "frames" / hits[-1]["frame"] if hits else None


def pretty(cards: str) -> str:
    out = []
    for i in range(0, len(cards), 2):
        r, s = cards[i], cards[i + 1]
        cls = "red" if s in "hd" else "blk"
        out.append(f'<span class="card {cls}">{"10" if r == "T" else r}{SUIT.get(s, s)}</span>')
    return "".join(out)


def blocks(text: str) -> dict[str, str]:
    """hand id -> the typed lines of that hand."""
    out, cur, name = {}, [], None
    for line in text.splitlines():
        if line.lower().startswith("hand:"):
            if name:
                out[name] = "\n".join(cur).strip()
            name, cur = line.split(":", 1)[1].strip(), []
        if name and not line.startswith("#"):
            cur.append(line)
    if name:
        out[name] = "\n".join(cur).strip()
    return out


def collect_rows() -> list[dict]:
    """One record per river bet of every typed stream file (also used by stream_review_mobile.py)."""
    rows = []
    for path in sorted(STREAMS.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        vid = re.search(r"watch\?v=([\w-]{11})", text)
        typed = blocks(text)
        hands, _ = parse_text(text)
        for h in hands:
            if validate_with_pokerkit(h):
                continue
            num = re.search(r"(h\d{3})$", h["id"])
            img_rel = None
            if vid and num:
                folder = ROOT / "data" / "interim" / "streams" / vid.group(1) / "hands"
                src = next((folder / f"{num.group(1)}_{tag}.jpg" for tag in "bca"
                            if (folder / f"{num.group(1)}_{tag}.jpg").exists()), folder / "none")
                dst = STREAMS / "evidence" / path.stem / f"{num.group(1)}.jpg"
                manual = [folder.parent / "frames" / f for f in MANUAL_FRAMES.get(h["id"], [])]
                if not dst.exists() and manual and all(f.exists() for f in manual):
                    _save_evidence(manual, dst, f"{num.group(1)} river bet (frame chosen by hand)")
                if not dst.exists() and src.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    im = Image.open(src)
                    im.thumbnail((1000, 1000))
                    im.save(dst, quality=80)
                if dst.exists():
                    img_rel = dst.relative_to(STREAMS).as_posix()
            link = re.search(r"https?://\S+", h.get("source_note", ""))
            for k, e in enumerate(replay(h).events):
                who = h["labels"][e["seat"]]
                name = h["players"][e["seat"]]
                known = bool(e["hole"]) and "?" not in e["hole"]
                hs = hand_strength(e["hole"], e["board"])[0] if known else None
                img_k, own_frame = img_rel, k == 0
                if k and vid and num:
                    dst_k = STREAMS / "evidence" / path.stem / f"{num.group(1)}_k{k}.jpg"
                    if not dst_k.exists():
                        fr = raise_frame(vid.group(1), h.get("source_note", ""), name, k)
                        if fr is not None and fr.exists():
                            _save_evidence(fr, dst_k, f"{num.group(1)} river action {k + 1}: {name}")
                    if dst_k.exists():
                        img_k, own_frame = dst_k.relative_to(STREAMS).as_posix(), True
                rows.append({
                    "key": f"{h['id']}#{k}", "id": h["id"], "file": path.name, "img": img_k, "own_frame": own_frame,
                    "link": link.group(0) if link else "", "typed": typed.get(h["id"], ""),
                    "who": f"{who} ({name})" if name != who else who,
                    "cards": pretty(e["hole"]) if known else "<b>cards missing</b>",
                    "board": pretty(e["board"]),
                    "bet": f"{e['added_bb'] * e['bb']:,.0f} into {e['pot_before_bb'] * e['bb']:,.0f}",
                    "hs": "" if hs is None else f"{hs:.2f}",
                    "label": "" if hs is None else ("bluff" if hs < 0.5 else "not a bluff"),
                    # plain values for the phone page
                    "k": k, "pos": who, "name": name, "hole": e["hole"] if known else "", "board_cards": e["board"],
                    "added": e["added_bb"] * e["bb"], "bet_to": e["bet_to_bb"] * e["bb"],
                    "pot_before": e["pot_before_bb"] * e["bb"], "is_raise": e["prev_bet_bb"] > 0,
                    "hs_value": hs, "note": h.get("source_note", ""), "video_id": vid.group(1) if vid else "",
                })
    return rows


def main() -> None:
    rows = collect_rows()
    body = []
    for r in rows:
        img = f'<a href="{r["img"]}" target="_blank"><img loading="lazy" src="{r["img"]}"></a>' if r["img"] else \
            '<div class="noimg">no evidence frame on this computer</div>'
        vlink = f'<a href="{html.escape(r["link"])}" target="_blank">open the video at this hand</a>' if r["link"] else ""
        body.append(f'''<section data-key="{html.escape(r["key"])}">
<div class="pic">{img}</div>
<div class="info">
<h2>{html.escape(r["id"])} <small>{html.escape(r["file"])}</small></h2>
<p class="claim"><b>{html.escape(r["who"])}</b> bets {r["bet"]} holding {r["cards"]} on {r["board"]}</p>
<p class="hs">hand strength {r["hs"]} &rarr; <b>{r["label"]}</b> (at HS &lt; 0.5) &nbsp; {vlink}</p>
<pre>{html.escape(r["typed"])}</pre>
<div class="check">
<label><input type="radio" name="{html.escape(r["key"])}" value="ok"> matches the video</label>
<label><input type="radio" name="{html.escape(r["key"])}" value="wrong"> something is wrong</label>
<input type="text" placeholder="what is wrong / who checked" class="note">
</div></div></section>''')
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stream hands to check</title>
<style>
:root{{color-scheme:light dark;--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e1e0d9;--ok:#1baf7a;--bad:#e34948;--panel:#f4f3ee}}
@media(prefers-color-scheme:dark){{:root{{--bg:#151514;--ink:#f2f1ec;--ink2:#b3b1a8;--line:#33322e;--panel:#1f1e1c}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,"Helvetica Neue",Arial,sans-serif}}
header{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}}
header h1{{font-size:17px;margin:0}} header span{{color:var(--ink2)}}
button{{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink);cursor:pointer}}
main{{max-width:1500px;margin:0 auto;padding:8px 24px 60px}}
.how{{color:var(--ink2);max-width:75ch}}
section{{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:24px;padding:24px 0;border-bottom:1px solid var(--line)}}
@media(max-width:900px){{section{{grid-template-columns:1fr}}}}
section.ok{{border-left:4px solid var(--ok);padding-left:16px}} section.wrong{{border-left:4px solid var(--bad);padding-left:16px}}
img{{width:100%;border-radius:6px;display:block}} .noimg{{padding:40px;background:var(--panel);border-radius:6px;color:var(--ink2)}}
h2{{font-size:16px;margin:0 0 6px}} h2 small{{font-weight:400;color:var(--ink2)}}
.claim{{font-size:17px;margin:6px 0}} .hs{{margin:4px 0 10px;color:var(--ink2)}}
.card{{display:inline-block;background:#fff;color:#111;border:1px solid #c3c2b7;border-radius:4px;padding:0 5px;margin:0 2px;font-weight:600}}
.card.red{{color:#c8102e}}
pre{{background:var(--panel);padding:12px;border-radius:6px;overflow-x:auto;font:12.5px/1.5 ui-monospace,Menlo,monospace;white-space:pre-wrap;word-break:break-word}}
.check{{display:flex;gap:16px;flex-wrap:wrap;align-items:center}} .note{{flex:1;min-width:220px;font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}}
</style>
<header><h1>Stream hands to check</h1><span id="count"></span><button id="copy">Copy report</button></header>
<main>
<p class="how">Each row is one river bet read from the broadcast graphics. Compare the picture (and, if in doubt, the video)
with the line in large type: the right player, their two hole cards, the five board cards, and the bet size.
Tick one of the two options. Ticks and notes stay in this browser; "Copy report" puts them on the clipboard so they can be
pasted into the team chat or saved.</p>
{"".join(body)}
</main>
<script>
const K="riverbluff-review";const st=JSON.parse(localStorage.getItem(K)||"{{}}");
const secs=[...document.querySelectorAll("section")];
function paint(){{let ok=0,bad=0;secs.forEach(s=>{{const v=st[s.dataset.key]||{{}};s.className=v.state||"";
 if(v.state==="ok")ok++;if(v.state==="wrong")bad++;}});
 document.getElementById("count").textContent=`${{secs.length}} river bets · ${{ok}} confirmed · ${{bad}} flagged · ${{secs.length-ok-bad}} to check`;}}
secs.forEach(s=>{{const k=s.dataset.key,v=st[k]||{{}};
 s.querySelectorAll("input[type=radio]").forEach(r=>{{r.checked=v.state===r.value;r.onchange=()=>{{st[k]={{...(st[k]||{{}}),state:r.value}};localStorage.setItem(K,JSON.stringify(st));paint();}};}});
 const n=s.querySelector(".note");n.value=v.note||"";n.oninput=()=>{{st[k]={{...(st[k]||{{}}),note:n.value}};localStorage.setItem(K,JSON.stringify(st));}};}});
document.getElementById("copy").onclick=()=>{{const lines=secs.map(s=>{{const v=st[s.dataset.key]||{{}};return `${{s.dataset.key}}\\t${{v.state||"unchecked"}}\\t${{v.note||""}}`;}});
 navigator.clipboard.writeText(lines.join("\\n"));document.getElementById("copy").textContent="Copied";}};
paint();
</script></html>'''
    out = STREAMS / "review.html"
    out.write_text(page, encoding="utf-8")
    print(f"{len(rows)} river bets -> {out}")


if __name__ == "__main__":
    main()
