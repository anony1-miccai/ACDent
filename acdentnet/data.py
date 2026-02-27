from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .config import Config


class HeatmapDentalDataset(Dataset):
    def __init__(self, keys: List[str], data_dict: Dict[str, dict], img_dir: Path, cfg: Config):
        self.keys = keys
        self.data = data_dict
        self.img_dir = img_dir
        self.cfg = cfg
        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.keys)

    def _generate_heatmap(self, pts: List[List[float]]) -> np.ndarray:
        heatmaps = np.zeros((self.cfg.num_kps, self.cfg.heatmap_size, self.cfg.heatmap_size), dtype=np.float32)
        sigma = 3
        xx, yy = np.meshgrid(np.arange(self.cfg.heatmap_size), np.arange(self.cfg.heatmap_size))
        for i, (x, y) in enumerate(pts):
            if x < 0 or y < 0:
                continue
            hx = int(x * self.cfg.heatmap_size / self.cfg.img_size)
            hy = int(y * self.cfg.heatmap_size / self.cfg.img_size)
            heatmaps[i] = np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * sigma**2))
        return heatmaps

    def __getitem__(self, idx: int):
        key = self.keys[idx]
        item = self.data[key]

        img_path = self.img_dir / f"{key}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image not found or unreadable: {img_path}")
        h, w = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        lines = item["lines"]
        pts = []
        for line in lines:
            pts.append(line[0])
            pts.append(line[1])
        while len(pts) < self.cfg.num_kps:
            pts.append([-1, -1])
        pts = pts[: self.cfg.num_kps]

        img = cv2.resize(img, (self.cfg.img_size, self.cfg.img_size))
        sx = self.cfg.img_size / w
        sy = self.cfg.img_size / h
        scaled_pts = []
        for x, y in pts:
            if x < 0:
                scaled_pts.append([-1, -1])
            else:
                scaled_pts.append([x * sx, y * sy])

        heatmaps = self._generate_heatmap(scaled_pts)
        return (
            self.normalize(img),
            torch.tensor(heatmaps, dtype=torch.float32),
            torch.tensor(scaled_pts, dtype=torch.float32),
            key,
        )


def find_train_assets(fold_root: Path) -> Tuple[Path, Path]:
    aug_img_dir = fold_root / "train_augmented" / "images"
    aug_ann = fold_root / "train_annotations_augmented.json"
    if aug_img_dir.exists() and aug_ann.exists():
        return aug_img_dir, aug_ann
    return fold_root / "train" / "images", fold_root / "train_annotations.json"


def infer_arch(entry: dict) -> str:
    arch = str(entry.get("arch", "")).strip().lower()
    if arch in {"maxilla", "mandible"}:
        return arch
    lines = entry.get("lines", [])
    return "maxilla" if len(lines) <= 3 else "mandible"


def load_json(path: Path) -> Dict[str, dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
