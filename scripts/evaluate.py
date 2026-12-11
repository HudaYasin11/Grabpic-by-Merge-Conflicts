"""Calibrate MATCH_THRESHOLD from labelled data.

Needs sample_data/ground_truth.csv (columns: filename,person_id). Only photos that contain exactly ONE
stored face and are listed in the CSV are used, so each face has an unambiguous label.
Pass `--synthetic` to generate a deterministic synthetic calibration baseline when no real dataset is loaded.
Writes docs/evaluation.md.
"""
import argparse
import csv
import hashlib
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


def _synthetic_items() -> list[tuple[str, np.ndarray]]:
    """Deterministic synthetic baseline (5 people x 4 noisy views) for threshold sanity checks."""
    items: list[tuple[str, np.ndarray]] = []
    for p_idx, person in enumerate(("alice", "bob", "carol", "dave", "erin")):
        seed = int(hashlib.sha256(person.encode()).hexdigest()[:8], 16)
        base = np.random.default_rng(seed).normal(size=512).astype(np.float32)
        base /= np.linalg.norm(base)
        for v_idx, cos_target in enumerate((0.92, 0.78, 0.65, 0.52)):
            noise = np.random.default_rng(seed + v_idx + 1).normal(size=512).astype(np.float32)
            noise -= float(noise @ base) * base
            noise /= np.linalg.norm(noise)
            vec = (cos_target * base + np.sqrt(1.0 - cos_target**2) * noise).astype(np.float32)
            items.append((person, vec))
    return items


def evaluate_items(items: list[tuple[str, np.ndarray]], source_note: str) -> int:
    people = [p for p, _ in items]
    x = np.vstack([e for _, e in items])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
    sim = x @ x.T
    iu = np.triu_indices(len(items), k=1)
    s = sim[iu]
    same = np.array([people[i] == people[j] for i, j in zip(*iu)])
    if not same.any() or same.all():
        print("Need both same-person and different-person pairs.")
        return 0

    lines = [
        "# Threshold evaluation",
        "",
        f"Source: {source_note}",
        "",
        f"Photos used: {len(items)} ({len(set(people))} people). Pairs: {len(s)} "
        f"({int(same.sum())} same, {int((~same).sum())} different).",
        "",
        f"Mean similarity same-person: **{s[same].mean():.3f}**; different-person: **{s[~same].mean():.3f}**.",
        "",
        "| threshold | precision | recall | F1 |",
        "|---|---|---|---|",
    ]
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
    lines += [
        "",
        f"**Recommended MATCH_THRESHOLD: {best[1]:.2f}** (best F1 {best[0]:.3f}). "
        "Recalibrate on real consented event photos before production use.",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate MATCH_THRESHOLD.")
    parser.add_argument("--event-id", default="default", help="Event ID to evaluate from DB")
    parser.add_argument("--synthetic", action="store_true", help="Run deterministic synthetic calibration baseline")
    args = parser.parse_args(argv)

    if args.synthetic:
        return evaluate_items(_synthetic_items(), "synthetic controlled embeddings (`--synthetic`); replace with real consented event photos.")

    if not GT.exists():
        print(f"No ground truth at {GT}.\nCreate a CSV with header `filename,person_id` (one row per photo "
              "that shows one labelled person), then re-run (or pass `--synthetic`).")
        return 0
    labels = {}
    with GT.open() as f:
        for row in csv.DictReader(f):
            if row.get("filename") and row.get("person_id"):
                labels[Path(row["filename"]).name] = row["person_id"]
    if not labels:
        print(f"{GT} has no labelled rows yet. Populate `filename,person_id` rows or pass `--synthetic`.")
        return 0

    per_image = defaultdict(list)
    with SessionLocal() as db:
        rows = db.execute(
            select(Image.path, Face.embedding)
            .join(ImageFace, ImageFace.image_id == Image.id)
            .join(Face, Face.id == ImageFace.face_id)
            .where(Image.event_id == args.event_id)
        ).all()
    for path, emb in rows:
        per_image[Path(path).name].append(np.asarray(emb, dtype=np.float32))
    items = [(labels[n], e[0]) for n, e in per_image.items() if n in labels and len(e) == 1]
    if len(items) < 4 or len({p for p, _ in items}) < 2:
        print("Need at least 4 labelled single-face photos from 2+ people. Found", len(items))
        return 0
    return evaluate_items(items, f"DB event `{args.event_id}` using `{GT}`")


if __name__ == "__main__":
    sys.exit(main())
