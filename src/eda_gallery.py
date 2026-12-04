"""Photo gallery for the EDA -> data/eda_gallery.html (self-contained; stays in data/, never pushed).   python src/eda_gallery.py

Shows one busy camera across the day, one example of every image problem the scan finds, and what YOLO draws at conf 0.15.
"""
from __future__ import annotations

import base64
import html
import io

import numpy as np
from PIL import Image, ImageDraw

from common import RAW_DIR, ROOT, open_catalog

CAMERA = "112"  # busiest camera in the data
DATE = "2026-08-28"
HOURS = [(7, "morning rush"), (13, "midday"), (17, "evening peak"), (20, "night")]
WIDTH = 560
COCO = {2: ("car", "#2a6fb0"), 3: ("motorcycle", "#e08a1e"), 5: ("bus", "#3a9d6e"), 7: ("truck", "#c8493b")}


def thumb_b64(im: Image.Image) -> str:
    im = im.convert("RGB")
    im = im.resize((WIDTH, int(im.height * WIDTH / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def card(im: Image.Image, title: str, note: str) -> str:
    return (f'<figure><img src="data:image/jpeg;base64,{thumb_b64(im)}"><figcaption><b>{html.escape(title)}</b><br>'
            f'<span>{html.escape(note)}</span></figcaption></figure>')


def main() -> None:
    con = open_catalog().connection
    cards, sections = [], []

    # ---- one camera across the day
    for hour, label in HOURS:
        r = con.sql(
            f"""SELECT b.source_file, strftime(b.captured_at, '%H:%M') AS t, l.light_regime, d.n_vehicles
                FROM bkk.bronze.cctv_images b JOIN bkk.silver.image_features f USING (image_id)
                JOIN bkk.silver.light_regime l USING (image_id) JOIN bkk.silver.detections d USING (image_id)
                JOIN bkk.silver.image_scan s USING (image_id)
                WHERE b.camera_id = '{CAMERA}' AND strftime(b.captured_at, '%Y-%m-%d') = '{DATE}'
                  AND CAST(strftime(b.captured_at, '%H') AS INT) = {hour} AND NOT f.is_frozen AND s.reason IS NULL
                ORDER BY b.captured_at LIMIT 1"""
        ).df().iloc[0]
        with Image.open(RAW_DIR / r["source_file"]) as im:
            cards.append(card(im, f"{label} - {r['t']}", f"{r['light_regime']}, YOLO counts {int(r['n_vehicles'])} vehicles"))
    sections.append(("Camera %s on %s" % (CAMERA, DATE), "\n".join(cards)))

    # ---- one example per image problem
    cards = []
    notes = {"test_card": "colour-bar test card", "glitch_green": "green glitch frame", "glitch_gray": "grey glitch frame", "unreadable": "too blurred or flat to read"}
    for reason, note in notes.items():
        r = con.sql(f"SELECT b.source_file, b.camera_id FROM bkk.silver.image_scan s JOIN bkk.bronze.cctv_images b USING (image_id) WHERE s.reason = '{reason}' ORDER BY b.image_id LIMIT 1").df()
        if len(r):
            with Image.open(RAW_DIR / r["source_file"].iloc[0]) as im:
                cards.append(card(im, reason, f"{note} (camera {r['camera_id'].iloc[0]})"))
    sections.append(("Images the scan sets aside", "\n".join(cards)))

    # ---- what YOLO draws
    from ultralytics import YOLO, settings

    models = ROOT / "data" / "models"
    settings.update({"weights_dir": str(models)})
    model = YOLO(str(models / "yolov8m.pt"))
    device = 0 if __import__("torch").cuda.is_available() else "cpu"
    cards = []
    for hour, label in [(17, "evening peak"), (20, "night")]:
        r = con.sql(
            f"""SELECT b.source_file FROM bkk.bronze.cctv_images b JOIN bkk.silver.image_features f USING (image_id)
                JOIN bkk.silver.image_scan s USING (image_id)
                WHERE b.camera_id = '{CAMERA}' AND strftime(b.captured_at, '%Y-%m-%d') = '{DATE}'
                  AND CAST(strftime(b.captured_at, '%H') AS INT) = {hour} AND NOT f.is_frozen AND s.reason IS NULL
                ORDER BY b.captured_at LIMIT 1"""
        ).df().iloc[0]
        with Image.open(RAW_DIR / r["source_file"]) as im:
            rgb = im.convert("RGB")
        res = model.predict(np.asarray(rgb)[:, :, ::-1].copy(), imgsz=640, conf=0.15, classes=list(COCO), device=device, half=device != "cpu", verbose=False)[0]
        draw = ImageDraw.Draw(rgb)
        for xyxy, c, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()):
            draw.rectangle(list(map(float, xyxy)), outline=COCO[int(c)][1], width=2)
            draw.text((xyxy[0] + 2, max(0, xyxy[1] - 11)), f"{cf:.2f}", fill=COCO[int(c)][1])
        cards.append(card(rgb, f"YOLO at conf 0.15 - {label}", f"{len(res.boxes)} boxes (blue car, orange motorcycle, green bus, red truck)"))
    sections.append(("What the detector sees", "\n".join(cards)))

    body = "\n".join(f"<h2>{html.escape(t)}</h2><div class=row>{c}</div>" for t, c in sections)
    page = f"""<!doctype html><meta charset=utf-8><title>EDA photo gallery</title>
<style>body{{font:15px system-ui;margin:24px;max-width:1300px}}.row{{display:flex;flex-wrap:wrap;gap:14px}}
figure{{margin:0;width:{WIDTH}px}}img{{width:100%;border-radius:4px}}figcaption span{{color:#555}}h2{{margin-top:32px}}</style>
<h1>Bangkok CCTV: photo gallery for the EDA</h1><p>Camera images are public BMA CCTV frames; this file stays on this computer (data/ is not under version control).</p>{body}"""
    out = ROOT / "data" / "eda_gallery.html"
    out.write_text(page, encoding="utf-8")
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
