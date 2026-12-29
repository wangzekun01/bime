"""Held-out color training and single-image BiME inference."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import box_iou, nms
from ultralytics import YOLO

from .color import features, fit_heads, samples
from .detectors import region_model
from .score import score


def _yolo(folder):
    path = folder / "yolo11n/weights/last.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return YOLO(str(path), task="segment")


def _region(folder, kind, device):
    net = region_model(kind, pretrained=False)
    state = torch.load(folder / f"{kind}.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    if kind == "mask":
        net.roi_heads.score_thresh = 0.05
        net.roi_heads.nms_thresh = 0.90
        net.roi_heads.detections_per_img = 300
    return net.eval().to(device)


def _tensor(rgb, device):
    return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).to(device).float() / 255


def _class_scores(table, scores, labels):
    """Recover each selected anchor's grade scores by its class and confidence."""
    vectors = np.eye(3)[labels] * scores[:, None]
    for grade in range(3):
        rows = np.flatnonzero(labels == grade)
        if not len(rows):
            continue
        values, first, counts = np.unique(table[:, grade], return_index=True, return_counts=True)
        pos = np.searchsorted(values, scores[rows]).clip(max=len(values) - 1)
        unique = (values[pos] == scores[rows]) & (counts[pos] == 1)
        # Ambiguous matches keep only their known top-grade confidence.
        vectors[rows[unique]] = table[first[pos[unique]]]
    return vectors


def _proposals(model, thumb, device, limit=300, grades=False):
    # Capture the class channels before Ultralytics reduces them to the winner.
    raw = []
    if grades:
        def capture(module, inputs, output):
            raw.append(output[0][0, 4:7].T.clone())
        handle = model.model.model[-1].register_forward_hook(capture)
    try:
        pred = model.predict(cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR), device=device,
                             imgsz=640, rect=True, retina_masks=True, conf=0.05,
                             iou=0.90, max_det=limit, agnostic_nms=True,
                             half=False, verbose=False, save=False)[0]
    finally:
        if grades:
            handle.remove()
    keep = nms(pred.boxes.xyxy, pred.boxes.conf, 0.90)
    boxes = pred.boxes.xyxy[keep].cpu().numpy()
    masks = (pred.masks.data[keep].bool().cpu().numpy() if pred.masks is not None
             else np.empty((0, *thumb.shape[:2]), dtype=bool))
    if not grades:
        return boxes, masks
    scores = pred.boxes.conf[keep].cpu().numpy()
    labels = pred.boxes.cls[keep].long().cpu().numpy()
    post = _class_scores(raw[-1].cpu().numpy(), scores, labels) if len(boxes) else np.empty((0, 3))
    return boxes, masks, scores, post


@torch.inference_mode()
def _color_samples(rows, output, device, fold):
    yolo = _yolo(output)
    mask = _region(output, "mask", device)
    groups = []
    for row in rows:
        with Image.open(row["source"]) as image:
            if row["transpose"]:
                image = ImageOps.exif_transpose(image)
            rgb = np.asarray(image.convert("RGB"))
        with Image.open(row["file"]) as image:
            thumb = np.asarray(image.convert("RGB"))
        boxes, masks = _proposals(yolo, thumb, device, limit=600 if fold == 3 else 300)
        pred = mask([_tensor(thumb, device)])[0]
        keep = nms(pred["boxes"], pred["scores"], 0.90)
        aux_boxes = pred["boxes"][keep].cpu().numpy()
        aux_masks = (pred["masks"][keep, 0] > 0.5).cpu().numpy()
        # Each segmenter contributes one unit of weight per matched fruit.
        for boxes_i, masks_i in ((boxes, masks), (aux_boxes, aux_masks)):
            x = features(rgb, boxes_i, masks_i)
            groups.append((row["part"], samples(boxes_i, x, row["objects"])))
    return groups


def fit_color(rows, output, device, fold):
    """Use out-of-fold proposals and leave one group out of each color fit."""
    groups = _color_samples(rows, output, device, fold)
    heads = [fit_heads([data for part, data in groups if part != held]).tolist()
             for held in range(3)]
    (output / "color.json").write_text(json.dumps(heads), encoding="utf8")


def _retain(boxes, masks, scores):
    """Greedy suppression with joint box and mask overlap."""
    overlap = box_iou(torch.from_numpy(boxes), torch.from_numpy(boxes)).numpy()
    masks = masks[:, ::4, ::4].reshape(len(scores), -1).astype(np.float32)
    area = masks.sum(axis=1)
    inter = masks @ masks.T
    miou = inter / np.maximum(1, area[:, None] + area[None, :] - inter)
    duplicate = (overlap > 0.65) | (miou > 0.60) | ((overlap > 0.42) & (miou > 0.36))
    blocked = np.zeros(len(scores), dtype=bool)
    keep = np.zeros_like(blocked)
    for i in np.argsort(-scores, kind="stable"):
        if not blocked[i]:
            keep[i] = True
            blocked |= duplicate[i]
    return keep


def _region_scores(model, thumb, boxes, device):
    """Classify the retained boxes without moving them or proposing new ones."""
    images, _ = model.transform([_tensor(thumb, device)], None)
    maps = model.backbone(images.tensors)
    rois = resize_boxes(torch.as_tensor(boxes, device=device), thumb.shape[:2], images.image_sizes[0])
    head = model.roi_heads
    pooled = head.box_roi_pool(maps, [rois], images.image_sizes)
    logits = head.box_predictor.cls_score(head.box_head(pooled))
    return logits.softmax(dim=1)[:, 1:4].cpu().numpy().astype(float)


@torch.inference_mode()
def predict(image, folder, part=0, device="cpu"):
    """Return boxes in oriented image coordinates and the retained grade scores."""
    folder = Path(folder)
    coefficients = json.loads((folder / "color.json").read_text("utf8"))[part]
    with Image.open(image) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
    width, height = rgb.size
    scale = 640 / max(rgb.size)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    thumb = np.asarray(rgb.resize(size, Image.Resampling.BILINEAR))
    boxes, masks, conf, post = _proposals(_yolo(folder), thumb, device, grades=True)
    if not len(boxes):
        return []
    keep = _retain(boxes, masks, conf)
    boxes, masks, conf, post = boxes[keep], masks[keep], conf[keep], post[keep]
    z = _region_scores(_region(folder, "faster", device), thumb, boxes, device)
    x = features(np.asarray(rgb), boxes, masks).astype(float)
    matrix = np.column_stack((np.zeros(len(boxes)), conf, post[:, 0], post[:, 1:].sum(1),
                              z.sum(1), z[:, 1:].sum(1), x[:, 2] * x[:, 11], x,
                              np.full(len(boxes), z.dtype.itemsize)))
    scores, active = score(matrix, coefficients)
    boxes = boxes * np.tile([width / size[0], height / size[1]], 2)
    names = ("unripe", "semi-ripe", "fully ripe")
    return [{"xyxy": box.tolist(), "scores": {names[j]: float(row[j]) for j in np.flatnonzero(use)}}
            for box, row, use in zip(boxes, scores, active)]
