from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import Config, DEFAULT_CONFIG
from .data import HeatmapDentalDataset, find_train_assets, infer_arch, load_json
from .geometry import arc_losses, estimate_arc_margin_px, softargmax_coords
from .metrics import evaluate
from .model import HeatmapNet
from .plotting import plot_loss_curves


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_fold(
    fold_name: str,
    fold_root: Path,
    save_root: Path,
    seed: int,
    cfg: Config,
    device: torch.device,
) -> Dict[str, float]:
    train_img_dir, train_ann_file = find_train_assets(fold_root)
    test_img_dir = fold_root / "test" / "images"
    test_ann_file = fold_root / "test_annotations.json"
    if not train_img_dir.exists() or not train_ann_file.exists() or not test_img_dir.exists() or not test_ann_file.exists():
        raise FileNotFoundError(f"Fold assets missing for {fold_name}: {fold_root}")

    train_data = load_json(train_ann_file)
    test_data = load_json(test_ann_file)
    arc_margin_px = estimate_arc_margin_px(train_data, cfg.arc_margin_px_default)
    print(f"[{fold_name}] Data-derived ARC_MARGIN_PX={arc_margin_px:.2f}")

    train_keys = list(train_data.keys())
    test_keys = list(test_data.keys())
    train_ds = HeatmapDentalDataset(train_keys, train_data, train_img_dir, cfg)
    test_ds = HeatmapDentalDataset(test_keys, test_data, test_img_dir, cfg)

    arch_labels = [infer_arch(train_data[k]) for k in train_keys]
    count_max = max(1, sum(1 for a in arch_labels if a == "maxilla"))
    count_man = max(1, sum(1 for a in arch_labels if a == "mandible"))
    weights = [1.0 / (count_max if a == "maxilla" else count_man) for a in arch_labels]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )
    print(f"[{fold_name}] Train arch counts: maxilla={count_max}, mandible={count_man}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size)

    fold_save = save_root / fold_name
    fold_save.mkdir(parents=True, exist_ok=True)
    log_csv = fold_save / "training_log.csv"
    best_model_path = fold_save / "heatmap_best.pth"
    last_model_path = fold_save / "heatmap_last.pth"
    pred_json_path = fold_save / "test_predictions.json"
    config_json = fold_save / "run_config.json"

    with config_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "fold": fold_name,
                "seed": seed,
                "device": str(device),
                "train_samples": len(train_ds),
                "test_samples": len(test_ds),
                "train_maxilla_count": count_max,
                "train_mandible_count": count_man,
                "arc_margin_px": arc_margin_px,
                **cfg.to_dict(),
            },
            f,
            indent=2,
        )

    with log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "learning_rate"])

    model = HeatmapNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val = float("inf")
    patience_counter = 0

    grid_y, grid_x = torch.meshgrid(
        torch.arange(cfg.heatmap_size, device=device),
        torch.arange(cfg.heatmap_size, device=device),
        indexing="ij",
    )
    grid_x = grid_x.float()
    grid_y = grid_y.float()

    for epoch in range(cfg.epochs):
        model.train()
        train_loss = 0.0
        for imgs, heatmaps, gt_pts, _ in train_loader:
            imgs = imgs.to(device)
            heatmaps = heatmaps.to(device)
            gt_pts = gt_pts.to(device)
            optimizer.zero_grad()

            preds = model(imgs)
            diff = (preds - heatmaps) ** 2
            valid_mask = (heatmaps.sum(dim=(2, 3)) > 0).float().unsqueeze(2).unsqueeze(3).expand_as(diff)
            heatmap_loss = (diff * valid_mask).sum() / (valid_mask.sum() + 1e-6)

            coord_x, coord_y = softargmax_coords(preds, grid_x, grid_y, cfg)
            pred_xy = torch.stack([coord_x, coord_y], dim=2)
            valid_kp = gt_pts[:, :, 0] >= 0
            coord_res = F.smooth_l1_loss(pred_xy, gt_pts, reduction="none").sum(dim=2) / cfg.img_size
            coord_loss = (coord_res * valid_kp.float()).sum() / (valid_kp.sum() + 1e-6)

            length_loss = torch.tensor(0.0, device=device)
            line_count = torch.tensor(0.0, device=device)
            for j in range(0, cfg.num_kps, 2):
                valid_line = gt_pts[:, j, 0] >= 0
                if not valid_line.any():
                    continue
                pred_len = torch.sqrt((coord_x[:, j] - coord_x[:, j + 1]) ** 2 + (coord_y[:, j] - coord_y[:, j + 1]) ** 2 + 1e-6)
                gt_len = torch.sqrt(
                    (gt_pts[:, j, 0] - gt_pts[:, j + 1, 0]) ** 2 + (gt_pts[:, j, 1] - gt_pts[:, j + 1, 1]) ** 2 + 1e-6
                )
                length_loss = length_loss + ((((pred_len - gt_len) / cfg.img_size) ** 2) * valid_line.float()).sum()
                line_count = line_count + valid_line.float().sum()
            length_loss = length_loss / (line_count + 1e-6)

            side_order_loss, center_align_loss, contrast_loss = arc_losses(coord_x, gt_pts, arc_margin_px, cfg.img_size)

            loss = (
                heatmap_loss
                + cfg.coord_loss_w * coord_loss
                + cfg.length_loss_w * length_loss
                + cfg.arc_side_loss_w * side_order_loss
                + cfg.arc_center_align_w * center_align_loss
                + cfg.arc_contrast_w * contrast_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, heatmaps, _, _ in test_loader:
                imgs = imgs.to(device)
                heatmaps = heatmaps.to(device)
                preds = model(imgs)
                diff = (preds - heatmaps) ** 2
                valid_mask = (heatmaps.sum(dim=(2, 3)) > 0).float().unsqueeze(2).unsqueeze(3).expand_as(diff)
                val_loss += ((diff * valid_mask).sum() / (valid_mask.sum() + 1e-6)).item()
        val_loss /= max(1, len(test_loader))

        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"[{fold_name}] Epoch {epoch:03d} | Train {train_loss:.6f} | Val {val_loss:.6f}")
        with log_csv.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, lr_now])

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
        if patience_counter >= cfg.patience:
            print(f"[{fold_name}] Early stopping")
            break

    torch.save(model.state_dict(), last_model_path)
    best_model = HeatmapNet(cfg).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))
    metrics = evaluate(best_model, test_loader, pred_json_path, cfg, device)
    metrics["best_val_loss"] = float(best_val)
    metrics["fold"] = fold_name
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ACDentNet k-fold heatmap training")
    parser.add_argument("--split-root", type=Path, default=DEFAULT_CONFIG.default_split_root)
    parser.add_argument("--save-root", type=Path, default=DEFAULT_CONFIG.default_save_root)
    parser.add_argument("--k-folds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DEFAULT_CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed)

    run_name = args.run_name if args.run_name else f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_root = args.save_root / run_name
    run_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for i in range(1, args.k_folds + 1):
        fold_name = f"fold_{i}"
        fold_root = args.split_root / fold_name
        print(f"\n========== Training {fold_name} ==========")
        metrics = train_one_fold(fold_name, fold_root, run_root, args.seed + i, cfg, device)
        summary_rows.append(metrics)
        print(f"[{fold_name}] Metrics: {metrics}")

    summary_csv = run_root / "kfold_summary.csv"
    fields = [
        "fold",
        "best_val_loss",
        "scale_px",
        "incisor_sum_px",
        "left_arc_px",
        "right_arc_px",
        "sum_incisor_left_right_px",
        "scale_mm",
        "incisor_sum_mm",
        "left_arc_mm",
        "right_arc_mm",
        "sum_incisor_left_right_mm",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: row.get(k, "") for k in fields})

    all_epochs_csv = run_root / "all_folds_training_log.csv"
    with all_epochs_csv.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(["fold", "epoch", "train_loss", "val_loss", "learning_rate"])
        for i in range(1, args.k_folds + 1):
            fold_name = f"fold_{i}"
            fold_log = run_root / fold_name / "training_log.csv"
            if not fold_log.exists():
                continue
            with fold_log.open("r", encoding="utf-8") as fin:
                reader = csv.DictReader(fin)
                for row in reader:
                    writer.writerow([fold_name, row.get("epoch", ""), row.get("train_loss", ""), row.get("val_loss", ""), row.get("learning_rate", "")])

    print("\n========== PER-FOLD RESULTS ==========")
    for row in summary_rows:
        print(
            f"{row.get('fold')}: "
            f"best_val={row.get('best_val_loss', float('nan')):.4f}, "
            f"scale_px={row.get('scale_px', float('nan')):.3f}, "
            f"incisor_sum_px={row.get('incisor_sum_px', float('nan')):.3f}, "
            f"left_arc_px={row.get('left_arc_px', float('nan')):.3f}, "
            f"right_arc_px={row.get('right_arc_px', float('nan')):.3f}, "
            f"sum3_px={row.get('sum_incisor_left_right_px', float('nan')):.3f}, "
            f"scale_mm={row.get('scale_mm', float('nan')):.3f}, "
            f"incisor_sum_mm={row.get('incisor_sum_mm', float('nan')):.3f}, "
            f"left_arc_mm={row.get('left_arc_mm', float('nan')):.3f}, "
            f"right_arc_mm={row.get('right_arc_mm', float('nan')):.3f}, "
            f"sum3_mm={row.get('sum_incisor_left_right_mm', float('nan')):.3f}"
        )
    print("======================================")

    loss_curve_png = run_root / "loss_curves.png"
    plot_loss_curves(all_epochs_csv, loss_curve_png)

    print("\nSaved k-fold summary")
    print("Saved all-epoch training logs")
    print("Saved loss curves")

    if summary_rows:
        has_sum3_mm = all(("sum_incisor_left_right_mm" in r and r["sum_incisor_left_right_mm"] != "") for r in summary_rows)
        if has_sum3_mm:
            best_row = min(summary_rows, key=lambda r: float(r["sum_incisor_left_right_mm"]))
            criterion = "sum_incisor_left_right_mm (lower is better)"
            criterion_value = float(best_row["sum_incisor_left_right_mm"])
        else:
            best_row = min(summary_rows, key=lambda r: float(r["best_val_loss"]))
            criterion = "best_val_loss (lower is better)"
            criterion_value = float(best_row["best_val_loss"])

        best_fold = str(best_row["fold"])
        src_model = run_root / best_fold / "heatmap_best.pth"
        dst_model = run_root / "best_model_overall.pth"
        if src_model.exists():
            shutil.copy2(src_model, dst_model)

        best_meta = {
            "best_fold": best_fold,
            "selection_criterion": criterion,
            "criterion_value": criterion_value,
        }
        best_json = run_root / "best_model_overall.json"
        with best_json.open("w", encoding="utf-8") as f:
            json.dump(best_meta, f, indent=2)

        print(f"Saved overall best model (from {best_fold}, {criterion}={criterion_value:.6f})")
        print("Saved best-model metadata")

    fold_artifacts = []
    for i in range(1, args.k_folds + 1):
        fold_name = f"fold_{i}"
        fold_dir = run_root / fold_name
        fold_artifacts.append(
            {
                "fold": fold_name,
                "has_training_log": (fold_dir / "training_log.csv").exists(),
                "has_config": (fold_dir / "run_config.json").exists(),
                "has_test_predictions": (fold_dir / "test_predictions.json").exists(),
            }
        )

    artifacts_manifest = {
        "k_folds": args.k_folds,
        "run_name": run_name,
        "contains_summary": summary_csv.exists(),
        "contains_all_epoch_logs": all_epochs_csv.exists(),
        "contains_loss_curves": loss_curve_png.exists(),
        "contains_best_model_metadata": (run_root / "best_model_overall.json").exists(),
        "contains_best_model_weights": (run_root / "best_model_overall.pth").exists(),
        "fold_artifacts": fold_artifacts,
    }
    artifacts_json = run_root / "run_artifacts.json"
    with artifacts_json.open("w", encoding="utf-8") as f:
        json.dump(artifacts_manifest, f, indent=2)

    print("Saved artifact manifest")
    print("Run completed")


if __name__ == "__main__":
    main()
