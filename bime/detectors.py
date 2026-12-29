"""Train the BiME detectors and the auxiliary mask model on LaboroTomato."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import detection
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms.functional import pil_to_tensor


SEED = 5439


def train_yolo(data: Path, output: Path, device: str, epochs: int = 40):
    """Train YOLO11n-seg and retain the final epoch for this fold."""
    from ultralytics import YOLO

    if epochs < 1:
        raise ValueError("epochs must be positive")
    target = output / "yolo11n" / "weights" / "last.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolo11n-seg.pt", task="segment")
    with TemporaryDirectory(dir=output.resolve()) as work:
        model.train(
            data=str(data.resolve()), project=work, name="yolo11n", exist_ok=True,
            device=device, epochs=epochs, patience=0, imgsz=640, batch=16,
            workers=4, cache=False, optimizer="AdamW", lr0=0.001, lrf=0.05,
            cos_lr=True, warmup_epochs=2.0, weight_decay=0.0005, seed=SEED,
            deterministic=True, pretrained=True, amp=False, plots=False, save=True,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.12, scale=0.25, translate=0.08,
            mosaic=0.5, close_mosaic=8, fliplr=0.5, overlap_mask=False,
            mask_ratio=2, verbose=False,
        )
        (Path(work) / "yolo11n" / "weights" / "last.pt").replace(target)
    return target


def region_model(kind: str, pretrained: bool):
    """Use the same ResNet-50 FPN and frozen normalization when reloading weights."""
    if kind not in ("faster", "mask"):
        raise ValueError("kind must be 'faster' or 'mask'")
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3)
    if kind == "faster":
        model = detection.FasterRCNN(
            backbone, 91, min_size=640, max_size=640, box_score_thresh=0.001,
            box_nms_thresh=0.5, box_detections_per_img=300,
        )
        weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    else:
        model = detection.MaskRCNN(
            backbone, 91, min_size=640, max_size=640, box_score_thresh=0.01,
            box_nms_thresh=0.6, box_detections_per_img=100,
        )
        weights = detection.MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    if pretrained:
        model.load_state_dict(weights.get_state_dict(progress=True, check_hash=True))
    # COCO V1 uses zero epsilon. This setting is absent from the state dict.
    for layer in model.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 4)
    if kind == "mask":
        heads.mask_predictor = MaskRCNNPredictor(
            heads.mask_predictor.conv5_mask.in_channels, 256, 4
        )
    return model


class _FruitDataset(Dataset):
    def __init__(self, rows, masks):
        self.rows = rows
        self.masks = masks

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["file"]) as image:
            x = pil_to_tensor(image.convert("RGB"))
        height, width = x.shape[-2:]
        fruit = row["objects"]
        boxes = torch.tensor([obj["xyxy"] for obj in fruit], dtype=torch.float32).reshape(-1, 4)
        # Torchvision reserves label zero for background.
        labels = torch.tensor([obj["stage"] + 1 for obj in fruit], dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels}
        if self.masks:
            masks = np.empty((len(fruit), height, width), dtype=np.uint8)
            for j, obj in enumerate(fruit):
                mask = Image.new("L", (width, height))
                ImageDraw.Draw(mask).polygon(obj["polygon"], fill=1)
                masks[j] = np.asarray(mask)
            target["masks"] = torch.from_numpy(masks)
        if random.random() < 0.5:
            x = x.flip(-1)
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            if self.masks:
                target["masks"] = target["masks"].flip(-1)
        return x, target


def _collate(items):
    return tuple(zip(*items))


def train_region(rows, output: Path, kind: str, device: str, epochs: int = 12):
    """Fit Faster R-CNN for region scoring or Mask R-CNN for color training."""
    if epochs < 1 or not len(rows):
        raise ValueError("Training requires at least one epoch and one image")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    cuda = torch.device(device).type == "cuda"
    model = region_model(kind, pretrained=True).to(device)
    workers = (4 if kind == "mask" else 3) if cuda else 0
    loader = DataLoader(
        _FruitDataset(rows, masks=kind == "mask"), batch_size=4, shuffle=True,
        collate_fn=_collate, num_workers=workers, persistent_workers=workers > 0,
        pin_memory=cuda,
    )
    optimizer = torch.optim.SGD(
        (p for p in model.parameters() if p.requires_grad),
        lr=0.005, momentum=0.9, weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    model.train()
    for epoch in range(epochs):
        decay = 0.1 ** (int(epoch >= 8) + int(epoch >= 11))
        for j, (images, targets) in enumerate(loader):
            step = epoch * len(loader) + j + 1
            warmup = min(1.0, 0.01 + 0.99 * step / 126)
            for group in optimizer.param_groups:
                group["lr"] = 0.005 * warmup * decay
            x = [image.to(device, non_blocking=True).float() / 255 for image in images]
            y = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                loss = sum(model(x, y).values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {kind} loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{kind}.pth"
    torch.save(model.state_dict(), target)
    return target
