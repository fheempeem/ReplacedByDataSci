"""Readable camera place names for the dashboard (display layer only; gold tables keep the raw file-name labels).

Why: the labels in the data come from image file names. They are cut at 27-28 characters, use '-' instead of spaces,
and some carry internal codes (TF-KP-03-, BR-05-01-).  The BMA page has the full Thai name for 79 of the 100 cameras
(reference/bma_camera_coordinates.csv, column `code`); the other 21 are cleaned by rule or by the small table below.

Rules: BMA full name when there is one -> drop internal codes -> '-' to space for file-name labels ->
cameras that would still share a name get the short travel direction (from BMA) or, failing that, the camera number.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "bma_camera_coordinates.csv"

# The 21 cameras with no BMA row. Their file names are cut mid-word or carry a '-' that is a space; each entry is the
# file-name label with the cut fragment dropped (nothing is guessed that the file name does not already say).
MANUAL = {
    "26": "แยกบุคคโล ด้านถนนเจริญนคร",
    "32": "แยกบางยี่เรือ ด้านถนนเทอดไท",
    "178": "สะพานลอยหน้าโรงพยาบาลพญาไท",
    "179": "สะพานลอยหน้าโรงพยาบาลพญาไท",
    "194": "สะพานลอยใกล้ปากซอยคอนแวนต์",
    "196": "สะพานลอยหน้าแมคโคร",
    "230": "ปากซอยระนอง 2 ถนนพระรามที่ 5",
    "411": "แนวถนนพระอาทิตย์ 2",
    "412": "แนวถนนพระอาทิตย์ 2",
    "413": "แนวถนนตะนาว 1",
    "1060": "หน้าโรงเรียนสายปัญญา",
    "1063": "ตรงข้ามพระตำหนักจิตรลดารโหฐาน",
    "1195": "แยกบุคคโล (ถนนมไหสวรรค์ ขาเข้า)",
    "1070": "สะพานลอยใกล้ซอยพหลโยธิน 18/2 ถนนพหลโยธิน",  # BMA's own name is cut at 38 characters
}

CODE = re.compile(r"^(?:[A-Z]{1,3}\d?(?:-[A-Z]?\d+|-[A-Z]{1,3}){1,3})[\s-]+")  # TF-KP-03-, BR-05-01-, TF2-JJ-S66-02-


def _strip_code(s: str) -> str:
    return CODE.sub("", s).strip()


def _short_direction(thai: str) -> str:
    """'รถมาจากแยกรัชโยธิน มุ่งหน้าไปแยกรัชดา-ลาดพร้าว' -> 'จากแยกรัชโยธิน → แยกรัชดา-ลาดพร้าว'."""
    s = thai.strip()
    s = re.sub(r"^(ด้านขวา)?รถ", "", s).strip()
    s = re.sub(r"^มาจาก", "จาก", s)
    s = re.sub(r"มุ่งหน้าไป|มุ่งไปหน้าไป|มุ่งหน้าไปยัง", " → ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def display_names(profile: pd.DataFrame) -> dict[str, str]:
    """camera_id -> readable name, for every camera in `profile` (needs camera_id and name_th)."""
    ref = pd.read_csv(REFERENCE, encoding="utf-8-sig", dtype=str).set_index("camera_id") if REFERENCE.exists() else None
    base, extra = {}, {}
    for cid, raw in zip(profile["camera_id"].astype(str), profile["name_th"].astype(str)):
        if cid in MANUAL:
            base[cid] = MANUAL[cid]
        elif ref is not None and cid in ref.index and isinstance(ref.at[cid, "code"], str):
            base[cid] = re.sub(r"\s+", " ", _strip_code(ref.at[cid, "code"]))
        else:
            base[cid] = re.sub(r"\s+", " ", _strip_code(raw).replace("-", " ")).strip()
        if ref is not None and cid in ref.index and isinstance(ref.at[cid, "name_th"], str):
            extra[cid] = ref.at[cid, "name_th"]

    out = dict(base)
    ids_by_name: dict[str, list[str]] = {}
    for cid, n in base.items():
        ids_by_name.setdefault(n, []).append(cid)
    for n, ids in ids_by_name.items():
        if len(ids) < 2:
            continue
        tags = {}
        for cid in ids:
            d = _short_direction(extra.get(cid, ""))
            d = _strip_code(d).removeprefix(n).strip()  # some BMA 'name_th' values repeat the place name
            tags[cid] = "" if d in ("", "0") else d
        for cid in ids:
            unique = tags[cid] and list(tags.values()).count(tags[cid]) == 1
            out[cid] = f"{n} · {tags[cid]}" if unique else f"{n} (กล้อง {cid})"
    return out


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    prof = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "export" / "camera_profile.parquet")
    for c, n in display_names(prof).items():
        print(f"{c:>5}  {n}")
