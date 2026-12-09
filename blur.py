# Face blur used by H3FeiHouFaceBlurAdapter.
# The blur math follows ComfyUI-FeiHou-Easy-H3 remake.py (Apache-2.0).
# This file does not import that package.

from __future__ import annotations

import hashlib
import logging
import os
from collections import OrderedDict

import torch

import folder_paths

LEVEL_DIVISORS = {1: 40.0, 2: 26.0, 3: 18.0, 4: 13.0, 5: 9.0}
AUTO_RATIOS = ((0.04, 0.0), (0.07, 1.0), (0.10, 2.0), (0.14, 3.0), (0.18, 4.0), (0.22, 5.0))
FACE_DETECTOR = "face_yolov8m.pt"
MAX_GAP = 12
_FACE_BOXES: OrderedDict = OrderedDict()
_FACE_BOX_LIMIT = 20000
_DETECTOR_CACHE: dict[str, object] = {}


def parse_face_blur(value):
    """None when off, an int level 1-5, or "auto"."""
    text = str(value if value is not None else "").strip().lower().replace("档", "").replace("级", "")
    if text in {"", "0", "关", "off", "none", "no", "false", "不模糊", "无"}:
        return None
    if text in {"自动", "auto"}:
        return "auto"
    if text.isdigit() and 1 <= int(text) <= 5:
        return int(text)
    raise ValueError(f"脸部模糊只能是 关 / 自动 / 1–5 档，得到「{value}」")


def level_divisor(level: float) -> float:
    if level < 0.5:
        return 0.0
    low = max(1, min(5, int(level)))
    high = min(5, low + 1)
    frac = min(1.0, max(0.0, level - low))
    strength = (1 - frac) / LEVEL_DIVISORS[low] + frac / LEVEL_DIVISORS[high]
    return 1.0 / strength


def auto_level(box, frame_height: int) -> float:
    ratio = (box[3] - box[1]) / max(1, frame_height)
    if ratio <= AUTO_RATIOS[0][0]:
        return 0.0
    for (r0, l0), (r1, l1) in zip(AUTO_RATIOS, AUTO_RATIOS[1:]):
        if ratio <= r1:
            return l0 + (l1 - l0) * (ratio - r0) / (r1 - r0)
    return AUTO_RATIOS[-1][1]


def _frame_key(frame: torch.Tensor, detector: str) -> bytes:
    thumb = torch.nn.functional.interpolate(frame[..., :3].movedim(-1, 0)[None].float(), size=(32, 32), mode="area")
    coarse = (thumb.clamp(0, 1) * 31).round().to(torch.uint8)
    return hashlib.sha1(coarse.numpy().tobytes() + detector.encode("utf-8")).digest()


def _load_detector(name: str):
    if name in _DETECTOR_CACHE:
        return _DETECTOR_CACHE[name]
    path = None
    for key in ("ultralytics_bbox", "ultralytics"):
        try:
            path = folder_paths.get_full_path(key, name)
        except Exception:
            path = None
        if path:
            break
    if path is None:
        base = getattr(folder_paths, "models_dir", "models")
        for sub in ("ultralytics/bbox", "ultralytics", "ultralytics/segm"):
            cand = os.path.join(base, *sub.split("/"), name)
            if os.path.exists(cand):
                path = cand
                break
    if path is None:
        raise FileNotFoundError(
            f"找不到人脸检测模型 {name}，请放到 models/ultralytics/bbox/。"
        )
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("人脸模糊需要安装 ultralytics。") from exc
    model = YOLO(path)
    _DETECTOR_CACHE[name] = model
    return model


def all_face_boxes(frames: torch.Tensor, detector: str = FACE_DETECTOR, confidence: float = 0.3, batch: int = 16) -> list:
    height, width = int(frames.shape[1]), int(frames.shape[2])
    keys = [_frame_key(frame, detector) for frame in frames]
    todo, queued = [], set()
    for i, key in enumerate(keys):
        if key not in _FACE_BOXES and key not in queued:
            queued.add(key)
            todo.append(i)
    if todo:
        model = _load_detector(detector)
        for begin in range(0, len(todo), batch):
            chunk = todo[begin:begin + batch]
            images = [(frames[i, ..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()[..., ::-1].copy()
                      for i in chunk]
            for i, result in zip(chunk, model.predict(images, conf=confidence, verbose=False)):
                found = sorted(result.boxes.xyxy.cpu().tolist(), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
                _FACE_BOXES[keys[i]] = tuple((x1 / width, y1 / height, x2 / width, y2 / height)
                                             for x1, y1, x2, y2 in found)
                if len(_FACE_BOXES) > _FACE_BOX_LIMIT:
                    _FACE_BOXES.popitem(last=False)
    out = []
    for key in keys:
        boxes = _FACE_BOXES.get(key) or ()
        out.append([(b[0] * width, b[1] * height, b[2] * width, b[3] * height) for b in boxes])
    return out


def face_boxes(frames: torch.Tensor, detector: str = FACE_DETECTOR, confidence: float = 0.3, batch: int = 16) -> list:
    return [boxes[0] if boxes else None for boxes in all_face_boxes(frames, detector, confidence, batch)]


def _smooth_boxes(boxes: list) -> list:
    found = [i for i, box in enumerate(boxes) if box is not None]
    if not found:
        return list(boxes)
    filled = []
    for i, box in enumerate(boxes):
        nearest = min(found, key=lambda j: abs(j - i))
        filled.append(box if box is not None else (boxes[nearest] if abs(nearest - i) <= MAX_GAP else None))
    out = []
    for i, box in enumerate(filled):
        if box is None:
            out.append(None)
            continue
        near = torch.tensor([b for b in filled[max(0, i - 2):i + 3] if b is not None], dtype=torch.float64)
        out.append(tuple(near.median(dim=0).values.tolist()))
    return out


def _gaussian(image: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(sigma * 3))
    x = torch.arange(-radius, radius + 1, dtype=image.dtype)
    kernel = torch.exp(-(x * x) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = image.shape[0]
    padded = torch.nn.functional.pad(image[None], (radius, radius, radius, radius), mode="replicate")
    out = torch.nn.functional.conv2d(padded, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    out = torch.nn.functional.conv2d(out, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)
    return out[0]


def blur_face(frame: torch.Tensor, box, divisor: float) -> torch.Tensor:
    if divisor <= 0:
        return frame
    x1, y1, x2, y2 = box
    height, width = int(frame.shape[0]), int(frame.shape[1])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ax, ay = bw * 0.62, bh * 0.68
    sigma = max(1.5, bw / divisor)
    feather = max(1.0, bw * 0.06)
    margin = 3 * sigma + 3 * feather
    left, right = max(0, int(cx - ax - margin)), min(width, int(cx + ax + margin) + 1)
    top, bottom = max(0, int(cy - ay - margin)), min(height, int(cy + ay + margin) + 1)
    if right - left < 2 or bottom - top < 2:
        return frame
    region = frame[top:bottom, left:right, :3].float()
    soft = _gaussian(region.movedim(-1, 0), sigma).movedim(0, -1)
    ys = torch.arange(top, bottom, dtype=torch.float32)[:, None]
    xs = torch.arange(left, right, dtype=torch.float32)[None, :]
    distance = torch.sqrt(((xs - cx) / ax) ** 2 + ((ys - cy) / ay) ** 2)
    inside = (1 - distance) * torch.sqrt(torch.tensor(ax * ay, dtype=torch.float32))
    mask = (0.5 * (1 + torch.erf(inside / (feather * 2 ** 0.5))))[..., None]
    out = frame.clone()
    out[top:bottom, left:right, :3] = (region * (1 - mask) + soft * mask).to(frame.dtype)
    return out


def blur_plan(boxes: list, setting, frame_height: int) -> list:
    if setting in (None, 0):
        return [0.0] * len(boxes)
    if setting == "auto":
        raw = [auto_level(box, frame_height) if box is not None else 0.0 for box in boxes]
        levels = [sum(raw[max(0, i - 4):i + 5]) / len(raw[max(0, i - 4):i + 5]) for i in range(len(raw))]
    else:
        levels = [float(setting)] * len(boxes)
    return [level_divisor(level) if box is not None else 0.0 for level, box in zip(levels, boxes)]


def blur_faces(frames: torch.Tensor, setting, detector: str = FACE_DETECTOR) -> torch.Tensor:
    """Blur the largest face in each frame. setting is None, 1-5, or "auto"."""
    if setting in (None, 0) or int(frames.shape[0]) == 0:
        return frames
    track = _smooth_boxes(face_boxes(frames, detector))
    if all(box is None for box in track):
        logging.warning("人脸模糊：这一批 %d 帧没有检测到人脸，画面保持原样", int(frames.shape[0]))
        return frames
    height = int(frames.shape[1])
    plan = blur_plan(track, setting, height)
    out = []
    for frame, box, divisor in zip(frames, track, plan):
        out.append(blur_face(frame, box, divisor) if box is not None else frame)
    return torch.stack(out)
