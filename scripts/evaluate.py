"""Calibrate MATCH_THRESHOLD from labelled data.

Needs sample_data/ground_truth.csv (columns: filename,person_id). Only photos that contain exactly ONE
stored face and are listed in the CSV are used, so each face has an unambiguous label.
Writes docs/evaluation.md.
"""
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sqlalchemy import select

from app.db.models import Face, Image, ImageFace
from app.db.session import SessionLocal

GT = Path(os.getenv("GROUND_TRUTH", "sample_data/ground_truth.csv"))
OUT = Path(os.getenv("EVAL_OUT", "docs/evaluation.md"))


def main() -> int:
    if not GT.exists():
        print(f"No ground truth at {GT}.\nCreate a CSV with header `filename,person_id` (one row per photo "
              "that shows one labelled person), then re-run. Nothing to evaluate; exiting cleanly.")
        return 0
    labels = {}
    with GT.open() as f:
        for row in csv.DictReader(f):
            labels[Path(row["filename"]).name] = row["person_id"]

    per_image = defaultdict(list)
    with SessionLocal() as db:
        rows = db.execute(select(Image.path, Face.embedding).join(ImageFace, ImageFace.image_id == Image.id)
                          .join(Face, Face.id == ImageFace.face_id)).all()
    for path, emb in rows:
        per_image[Path(path).name].append(np.asarray(emb, dtype=np.float32))
    items = [(labels[n], e[0]) for n, e in per_image.items() if n in labels and len(e) == 1]
    if len(items) < 4 or len({p for p, _ in items}) < 2:
        print("Need at least 4 labelled single-face photos from 2+ people. Found", len(items))
        return 0

    people = [p for p, _ in items]
    x = np.vstack([e for _, e in items])
    sim = x @ x.T
    iu = np.triu_indices(len(items), k=1)
    s = sim[iu]
    same = np.array([people[i] == people[j] for i, j in zip(*iu)])
    if not same.any() or same.all():
        print("Need both same-person and different-person pairs.")
        return 0

    lines = ["# Threshold evaluation", "",
             f"Photos used: {len(items)} ({len(set(people))} people). Pairs: {len(s)} "
             f"({int(same.sum())} same, {int((~same).sum())} different).", "",
             f"Mean similarity same-person: **{s[same].mean():.3f}**; different-person: **{s[~same].mean():.3f}**.", "",
             "| threshold | precision | recall | F1 |", "|---|---|---|---|"]
    best = (-1.0, 0.0)
    for t in np.arange(0.20, 0.701, 0.05):
        pred = s >= t
        tp, fp, fn = int((pred & same).sum()), int((pred & ~same).sum()), int((~pred & same).sum())
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        lines.append(f"| {t:.2f} | {p:.3f} | {r:.3f} | {f1:.3f} |")
        if f1 > best[0]:
            best = (f1, float(t))
    lines += ["", f"**Recommended MATCH_THRESHOLD: {best[1]:.2f}** (best F1 {best[0]:.3f}). "
              "Small samples give noisy estimates; recalibrate on real event data."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
