"""Build the nested LaboroTomato training split from the official COCO annotations."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def _partition(weights, n):
    """Assign whole blocks by decreasing size, breaking ties by block name."""
    totals = [0] * n
    assignment = {}
    for block in sorted(weights, key=lambda k: (weights[k], k), reverse=True):
        index = totals.index(min(totals))
        assignment[block] = index
        totals[index] += weights[block]
    return assignment


def _records(root: Path):
    data = json.loads((root / "annotations" / "train.json").read_text("utf-8-sig"))
    # Merge the two fruit sizes at each grade.
    grades = {"green": 0, "half_ripened": 1, "fully_ripened": 2}
    stages = {c["id"]: grades[c["name"].split("_", 1)[1]] for c in data["categories"]}
    annotations = defaultdict(list)
    for ann in data["annotations"]:
        annotations[ann["image_id"]].append(ann)

    rows = []
    positions, fruit_counts = Counter(), Counter()
    for i, info in enumerate(sorted(data["images"], key=lambda im: im["file_name"])):
        name = info["file_name"]
        if Path(name).name != name:
            raise ValueError(f"Expected a LaboroTomato image filename, got {name!r}")
        family = Path(name).stem.count("_")
        group = f"{family}_{positions[family] // 16}"
        positions[family] += 1
        w, h = info["width"], info["height"]
        scale = 640 / max(w, h)
        width, height = round(w * scale), round(h * scale)
        objects = []
        for ann in annotations[info["id"]]:
            if ann.get("iscrowd") or len(ann["segmentation"]) != 1:
                raise ValueError(f"Expected one polygon for annotation {ann['id']}")
            poly = np.asarray(ann["segmentation"][0]).reshape(-1, 2) / [w, h]
            poly = poly.clip(0, 1)
            x, y, bw, bh = ann["bbox"]
            xyxy = np.array([x, y, x + bw, y + bh]) * ([width / w, height / h] * 2)
            objects.append(dict(stage=stages[ann["category_id"]], xyxy=xyxy.tolist(),
                                polygon=(poly * [width, height]).ravel().tolist()))
        fruit_counts[group] += len(objects)
        rows.append(dict(id=i, group=group, source=str(root / "train" / name),
                         raw_size=(w, h), width=width, height=height, objects=objects))

    # Detector folds balance fruit counts. Within each held-out fold, color
    # partitions balance image counts, keeping the same contiguous blocks intact.
    folds = _partition(fruit_counts, 5)
    for f in range(5):
        held = [row for row in rows if folds[row["group"]] == f]
        parts = _partition(Counter(row["group"] for row in held), 3)
        for row in held:
            row.update(fold=f, part=parts[row["group"]])
    return rows


def prepare(root: Path, output: Path, fold: int):
    """Export a detector fold and return its training and held-out records."""
    if fold not in range(5):
        raise ValueError("fold must be an integer from 0 to 4")
    root, output = Path(root).resolve(), Path(output).resolve()
    rows = _records(root)
    splits = {"train": [], "val": []}
    for row in rows:
        role = "val" if row["fold"] == fold else "train"
        splits[role].append(row)

    for role, records in splits.items():
        images, labels = output / "images" / role, output / "labels" / role
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for row in records:
            target = images / f"fruit{row['id']:04d}.png"
            size = (row["width"], row["height"])
            with Image.open(row["source"]) as raw:
                row["transpose"] = raw.size != row["raw_size"] and raw.getexif().get(274) in (5, 6, 7, 8)
                image = ImageOps.exif_transpose(raw) if row["transpose"] else raw
                if image.size != row["raw_size"]:
                    raise ValueError(f"Image dimensions disagree with annotations for {row['source']}")
                image.convert("RGB").resize(size, Image.Resampling.BILINEAR).save(target, compress_level=1)
            lines = []
            for obj in row["objects"]:
                poly = np.asarray(obj["polygon"]).reshape(-1, 2) / size
                lines.append(str(obj["stage"]) + " " + " ".join(f"{v:.9f}" for v in poly.ravel()))
            (labels / f"{target.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
            row["file"] = str(target)

    (output / "tomato.yaml").write_text(
        f"path: {json.dumps(output.as_posix())}\ntrain: images/train\nval: images/val\n"
        "nc: 3\nnames: [green, half, full]\n", encoding="utf8"
    )
    return splits["train"], splits["val"]
