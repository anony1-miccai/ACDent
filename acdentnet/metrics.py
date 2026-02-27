from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .geometry import decode_heatmap, line_len


def evaluate(model: nn.Module, loader: DataLoader, pred_json_path: Path, cfg: Config, device: torch.device) -> Dict[str, float]:
    model.eval()
    predictions = {}
    line_errors_px = {"scale": [], "incisor_sum": [], "left_arc": [], "right_arc": []}
    line_errors_mm = {"scale": [], "incisor_sum": [], "left_arc": [], "right_arc": []}

    with torch.no_grad():
        for imgs, _, gt_pts, keys in tqdm(loader, leave=False):
            imgs = imgs.to(device)
            preds = model(imgs)
            for i in range(len(imgs)):
                pred_coords = decode_heatmap(preds[i], cfg.num_kps)
                pred_pts = [[x * cfg.img_size / cfg.heatmap_size, y * cfg.img_size / cfg.heatmap_size] for x, y in pred_coords]
                gt = gt_pts[i].numpy()
                valid_kps = int(np.sum(gt[:, 0] >= 0))

                scale_pred = line_len(pred_pts[0], pred_pts[1])
                scale_gt = line_len(gt[0], gt[1])
                scale_err_px = abs(scale_pred - scale_gt)
                line_errors_px["scale"].append(scale_err_px)
                px_to_mm = 5.0 / scale_gt if scale_gt > 1e-6 else None
                if px_to_mm is not None:
                    line_errors_mm["scale"].append(scale_err_px * px_to_mm)

                if valid_kps == 6:
                    pred_arcs, gt_arcs = [], []
                    for li in [1, 2]:
                        p1, p2 = pred_pts[2 * li], pred_pts[2 * li + 1]
                        g1, g2 = gt[2 * li], gt[2 * li + 1]
                        pred_arcs.append(((p1[0] + p2[0]) / 2.0, line_len(p1, p2)))
                        gt_arcs.append(((g1[0] + g2[0]) / 2.0, line_len(g1, g2)))
                    pred_arcs.sort(key=lambda x: x[0])
                    gt_arcs.sort(key=lambda x: x[0])
                    left_err_px = abs(pred_arcs[0][1] - gt_arcs[0][1])
                    right_err_px = abs(pred_arcs[1][1] - gt_arcs[1][1])
                    line_errors_px["left_arc"].append(left_err_px)
                    line_errors_px["right_arc"].append(right_err_px)
                    if px_to_mm is not None:
                        line_errors_mm["left_arc"].append(left_err_px * px_to_mm)
                        line_errors_mm["right_arc"].append(right_err_px * px_to_mm)
                else:
                    pred_inc_sum = 0.0
                    gt_inc_sum = 0.0
                    for li in [1, 2, 3, 4]:
                        pred_inc_sum += line_len(pred_pts[2 * li], pred_pts[2 * li + 1])
                        gt_inc_sum += line_len(gt[2 * li], gt[2 * li + 1])
                    inc_err_px = abs(pred_inc_sum - gt_inc_sum)
                    line_errors_px["incisor_sum"].append(inc_err_px)
                    if px_to_mm is not None:
                        line_errors_mm["incisor_sum"].append(inc_err_px * px_to_mm)

                    pred_arcs, gt_arcs = [], []
                    for li in [5, 6]:
                        p1, p2 = pred_pts[2 * li], pred_pts[2 * li + 1]
                        g1, g2 = gt[2 * li], gt[2 * li + 1]
                        pred_arcs.append(((p1[0] + p2[0]) / 2.0, line_len(p1, p2)))
                        gt_arcs.append(((g1[0] + g2[0]) / 2.0, line_len(g1, g2)))
                    pred_arcs.sort(key=lambda x: x[0])
                    gt_arcs.sort(key=lambda x: x[0])
                    left_err_px = abs(pred_arcs[0][1] - gt_arcs[0][1])
                    right_err_px = abs(pred_arcs[1][1] - gt_arcs[1][1])
                    line_errors_px["left_arc"].append(left_err_px)
                    line_errors_px["right_arc"].append(right_err_px)
                    if px_to_mm is not None:
                        line_errors_mm["left_arc"].append(left_err_px * px_to_mm)
                        line_errors_mm["right_arc"].append(right_err_px * px_to_mm)

                predictions[keys[i]] = {"predicted_keypoints": pred_pts}

    with pred_json_path.open("w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)

    means: Dict[str, float] = {}
    for k, vals in line_errors_px.items():
        if vals:
            means[f"{k}_px"] = float(np.mean(vals))
    for k, vals in line_errors_mm.items():
        if vals:
            means[f"{k}_mm"] = float(np.mean(vals))
    if all(x in means for x in ["incisor_sum_px", "left_arc_px", "right_arc_px"]):
        means["sum_incisor_left_right_px"] = means["incisor_sum_px"] + means["left_arc_px"] + means["right_arc_px"]
    if all(x in means for x in ["incisor_sum_mm", "left_arc_mm", "right_arc_mm"]):
        means["sum_incisor_left_right_mm"] = means["incisor_sum_mm"] + means["left_arc_mm"] + means["right_arc_mm"]
    return means
