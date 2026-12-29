"""Color measurements and supervised boundary fitting for BiME."""

import cv2
import numpy as np


_HUE_LIMITS = (4, 7, 10, 14, 19, 24, 29, 34, 40, 50, 60)
_Y, _X = np.mgrid[-23.5:24, -23.5:24]
_CENTER = _X**2 + _Y**2 < 17**2


def _channel_gains(rgb):
    thumb = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA)
    pixels = thumb.reshape(-1, 3).astype(float)
    value = pixels.max(axis=1)
    neutral = (value >= 50) & (value < 245) & (value - pixels.min(axis=1) <= 0.25 * value)
    if neutral.sum() < 64:
        return np.ones(3, dtype=np.float32)
    gray = np.median(pixels[neutral], axis=0)
    return np.clip(gray.mean() / np.maximum(gray, 1.0), 0.8, 1.25).astype(np.float32)


def _patch(image, box, interpolation):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1, y1 = np.clip(x1, 0, w - 1), np.clip(y1, 0, h - 1)
    x2, y2 = np.clip(x2, x1 + 1, w), np.clip(y2, y1 + 1, h)
    return cv2.resize(image[y1:y2, x1:x2], (48, 48), interpolation=interpolation)


def features(rgb, boxes, masks):
    """Return the 16 color features for each proposal, in model input order.

    Use the oriented original RGB image (uint8). Boxes are xyxy in the
    coordinate system of the N x H x W predicted masks, which can be smaller.
    """
    boxes = np.asarray(boxes)
    masks = np.asarray(masks)
    if masks.ndim != 3 or boxes.shape != (len(masks), 4):
        raise ValueError("Expected N x 4 boxes and N x H x W masks.")
    if not len(boxes):
        return np.empty((0, 16), dtype=np.float32)
    height, width = rgb.shape[:2]
    _, mh, mw = masks.shape
    scale = np.tile([width / mw, height / mh], 2)
    pixels = []
    regions = []
    for box, mask in zip(boxes, masks):
        pixels.append(_patch(rgb, box * scale, cv2.INTER_LINEAR))
        region = _patch(mask.astype(np.uint8, copy=False), box, cv2.INTER_NEAREST) > 0
        regions.append(region if region.sum() >= 12 else _CENTER)

    rgb48 = np.stack(pixels).reshape(len(boxes), -1, 3)
    fruit = np.stack(regions).reshape(len(boxes), -1)
    corrected = np.rint(rgb48.astype(np.float32) * _channel_gains(rgb))
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    hue, sat, value = cv2.cvtColor(corrected, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    distance = np.minimum(hue, 180 - hue)
    valid = fruit & (sat >= 40) & (value >= 32)
    count = valid.sum(axis=1)
    denom = np.maximum(count, 1)
    cumulative = [((distance <= t) & valid).sum(axis=1) / denom for t in _HUE_LIMITS]

    def mean(x):
        return (x * valid).sum(axis=1) / denom

    red, green, blue = (corrected.astype(float) / 255).transpose(2, 0, 1)
    rg = (red - green) / (red + green + 0.05)
    gb = (green - blue) / (green + blue + 0.05)
    mu = mean(rg)
    sd = np.sqrt(np.maximum(mean(rg * rg) - mu * mu, 0))
    return np.column_stack([
        *cumulative, count / fruit.sum(axis=1), mu, sd, mean(sat / 255.0), mean(gb)
    ]).astype(np.float32)


def samples(boxes, X, objects):
    """Match proposals for one image and one segmenter, before deduplication."""
    boxes = np.asarray(boxes)
    X = np.asarray(X)
    if X.shape != (len(boxes), 16):
        raise ValueError("Each box requires a 16-element color vector.")
    if not objects or not len(boxes):
        return X[:0], np.empty(0, dtype=int), np.empty(0, dtype=float)
    gt = np.asarray([obj["xyxy"] for obj in objects])
    grades = np.asarray([obj["stage"] for obj in objects], dtype=int)
    lo = np.maximum(boxes[:, None, :2], gt[None, :, :2])
    hi = np.minimum(boxes[:, None, 2:], gt[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=-1)
    box_area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=-1)
    gt_area = (gt[:, 2:] - gt[:, :2]).prod(axis=-1)
    union = box_area[:, None] + gt_area[None, :] - intersection
    iou = intersection / np.maximum(union, 1e-8)
    keep = iou.max(axis=1) >= 0.5
    matched = iou[keep].argmax(axis=1)
    # A fruit has unit weight within each segmenter regardless of proposal count.
    weight = 1.0 / np.bincount(matched, minlength=len(gt))[matched]
    return X[keep], grades[matched], weight


def fit_heads(samples_list):
    """Fit c and 1-v on the color training partition, returning two rows of
    16 coefficients followed by an intercept, as used by score().
    """
    from sklearn.linear_model import LogisticRegression

    if not samples_list:
        raise ValueError("Color fitting requires matched training proposals.")
    features_list, labels_list, weights_list = zip(*samples_list)
    X = np.vstack(features_list).astype(float)
    grades = np.concatenate(labels_list)
    weights = np.concatenate(weights_list)

    def fit(keep, positive):
        y = positive[keep].astype(int)
        w = weights[keep]
        mass = np.bincount(y, weights=w, minlength=2)
        if np.any(mass == 0):
            raise ValueError("Both classes must be present at each ripeness boundary.")
        balanced = w * mass.sum() / (2 * mass[y])
        model = LogisticRegression(C=1.0, max_iter=600, random_state=5439)
        model.fit(X[keep], y, sample_weight=balanced)
        return np.concatenate((model.coef_[0], model.intercept_))

    lower = fit(grades >= 0, grades >= 1)
    full = fit(grades >= 1, grades == 2)
    return np.stack((lower, full))
