from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    img_size: int = 512
    heatmap_size: int = 128
    num_kps: int = 14

    batch_size: int = 8
    epochs: int = 300
    lr: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 20
    softargmax_temp: float = 12.0

    coord_loss_w: float = 0.02
    length_loss_w: float = 0.01
    arc_side_loss_w: float = 0.008
    arc_center_align_w: float = 0.005
    arc_contrast_w: float = 0.004
    arc_margin_px_default: float = 12.0

    default_split_root: Path = Path("split_dataset_512")
    default_save_root: Path = Path("results")

    def to_dict(self) -> dict:
        out = asdict(self)
        out["default_split_root"] = str(self.default_split_root)
        out["default_save_root"] = str(self.default_save_root)
        return out


DEFAULT_CONFIG = Config()
