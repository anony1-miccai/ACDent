from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config


def decode_heatmap(hm: torch.Tensor, num_kps: int) -> List[List[float]]:
    hm_np = hm.cpu().numpy()
    coords = []
    for i in range(num_kps):
        y, x = np.unravel_index(np.argmax(hm_np[i]), hm_np[i].shape)
        coords.append([float(x), float(y)])
    return coords


def softargmax_coords(
    logits: torch.Tensor,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    cfg: Config,
) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits.view(logits.size(0), logits.size(1), -1) * cfg.softargmax_temp, dim=2).view_as(logits)
    coord_x = (probs * grid_x).sum(dim=(2, 3)) * cfg.img_size / cfg.heatmap_size
    coord_y = (probs * grid_y).sum(dim=(2, 3)) * cfg.img_size / cfg.heatmap_size
    return coord_x, coord_y


def line_len(p1: List[float], p2: List[float]) -> float:
    return float(np.linalg.norm(np.array(p1, dtype=np.float32) - np.array(p2, dtype=np.float32)))


def arc_losses(
    coord_x: torch.Tensor,
    gt_pts: torch.Tensor,
    arc_margin_px: float,
    img_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    side_order_loss = torch.tensor(0.0, device=coord_x.device)
    center_align_loss = torch.tensor(0.0, device=coord_x.device)
    contrast_loss = torch.tensor(0.0, device=coord_x.device)

    max_mask = (gt_pts[:, :, 0] >= 0).sum(dim=1) == 6
    if max_mask.any():
        pred_arcs = torch.stack([0.5 * (coord_x[:, 2] + coord_x[:, 3]), 0.5 * (coord_x[:, 4] + coord_x[:, 5])], dim=1)
        gt_arcs = torch.stack([0.5 * (gt_pts[:, 2, 0] + gt_pts[:, 3, 0]), 0.5 * (gt_pts[:, 4, 0] + gt_pts[:, 5, 0])], dim=1)
        pred_sorted, _ = torch.sort(pred_arcs, dim=1)
        gt_sorted, _ = torch.sort(gt_arcs, dim=1)
        lpx, rpx = pred_sorted[:, 0], pred_sorted[:, 1]
        lgx, rgx = gt_sorted[:, 0], gt_sorted[:, 1]

        side = F.relu(lpx - rpx + arc_margin_px)
        align = F.smooth_l1_loss(lpx, lgx, reduction="none") + F.smooth_l1_loss(rpx, rgx, reduction="none")
        d_l_own = torch.abs(lpx - lgx)
        d_l_other = torch.abs(lpx - rgx)
        d_r_own = torch.abs(rpx - rgx)
        d_r_other = torch.abs(rpx - lgx)
        contrast = F.relu(d_l_own + arc_margin_px - d_l_other) + F.relu(d_r_own + arc_margin_px - d_r_other)

        side_order_loss = side_order_loss + (side * max_mask).sum() / (max_mask.sum() + 1e-6)
        center_align_loss = center_align_loss + (align * max_mask).sum() / (max_mask.sum() + 1e-6)
        contrast_loss = contrast_loss + (contrast * max_mask).sum() / (max_mask.sum() + 1e-6)

    man_mask = (gt_pts[:, :, 0] >= 0).sum(dim=1) == 14
    if man_mask.any():
        pred_arcs = torch.stack(
            [0.5 * (coord_x[:, 10] + coord_x[:, 11]), 0.5 * (coord_x[:, 12] + coord_x[:, 13])],
            dim=1,
        )
        gt_arcs = torch.stack(
            [0.5 * (gt_pts[:, 10, 0] + gt_pts[:, 11, 0]), 0.5 * (gt_pts[:, 12, 0] + gt_pts[:, 13, 0])],
            dim=1,
        )
        pred_sorted, _ = torch.sort(pred_arcs, dim=1)
        gt_sorted, _ = torch.sort(gt_arcs, dim=1)
        lpx, rpx = pred_sorted[:, 0], pred_sorted[:, 1]
        lgx, rgx = gt_sorted[:, 0], gt_sorted[:, 1]

        side = F.relu(lpx - rpx + arc_margin_px)
        align = F.smooth_l1_loss(lpx, lgx, reduction="none") + F.smooth_l1_loss(rpx, rgx, reduction="none")
        d_l_own = torch.abs(lpx - lgx)
        d_l_other = torch.abs(lpx - rgx)
        d_r_own = torch.abs(rpx - rgx)
        d_r_other = torch.abs(rpx - lgx)
        contrast = F.relu(d_l_own + arc_margin_px - d_l_other) + F.relu(d_r_own + arc_margin_px - d_r_other)

        side_order_loss = side_order_loss + (side * man_mask).sum() / (man_mask.sum() + 1e-6)
        center_align_loss = center_align_loss + (align * man_mask).sum() / (man_mask.sum() + 1e-6)
        contrast_loss = contrast_loss + (contrast * man_mask).sum() / (man_mask.sum() + 1e-6)

    side_order_loss = side_order_loss / img_size
    center_align_loss = center_align_loss / img_size
    contrast_loss = contrast_loss / img_size
    return side_order_loss, center_align_loss, contrast_loss


def estimate_arc_margin_px(train_data: Dict[str, dict], default_margin: float = 12.0) -> float:
    gaps_max = []
    gaps_man = []
    for item in train_data.values():
        lines = item.get("lines", [])
        if len(lines) == 3:
            a, b = lines[1], lines[2]
            bucket = gaps_max
        elif len(lines) == 7:
            a, b = lines[5], lines[6]
            bucket = gaps_man
        else:
            continue
        ax = 0.5 * (a[0][0] + a[1][0])
        bx = 0.5 * (b[0][0] + b[1][0])
        bucket.append(abs(ax - bx))

    pools = []
    if gaps_max:
        pools.append(float(np.percentile(np.array(gaps_max, dtype=np.float32), 10)))
    if gaps_man:
        pools.append(float(np.percentile(np.array(gaps_man, dtype=np.float32), 10)))
    if not pools:
        return default_margin

    p10_min = min(pools)
    margin = 0.12 * p10_min
    return float(np.clip(margin, 6.0, 14.0))
