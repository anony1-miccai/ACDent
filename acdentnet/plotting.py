from __future__ import annotations

import csv
from pathlib import Path


def plot_loss_curves(all_epochs_csv: Path, out_png: Path) -> None:
    rows = []
    with all_epochs_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append(
                    {
                        "fold": row.get("fold", ""),
                        "epoch": int(row.get("epoch", 0)),
                        "train_loss": float(row.get("train_loss", "nan")),
                        "val_loss": float(row.get("val_loss", "nan")),
                    }
                )
            except (TypeError, ValueError):
                continue

    if not rows:
        return

    import matplotlib.pyplot as plt

    fold_names = sorted({r["fold"] for r in rows if r["fold"]})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)

    for fold in fold_names:
        fold_rows = sorted((r for r in rows if r["fold"] == fold), key=lambda r: r["epoch"])
        if not fold_rows:
            continue
        epochs = [r["epoch"] for r in fold_rows]
        train_vals = [r["train_loss"] for r in fold_rows]
        val_vals = [r["val_loss"] for r in fold_rows]
        axes[0].plot(epochs, train_vals, linewidth=2, label=fold)
        axes[1].plot(epochs, val_vals, linewidth=2, label=fold)

    axes[0].set_title("Train Loss")
    axes[1].set_title("Validation Loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)

    if len(fold_names) <= 8:
        axes[0].legend(loc="best")
        axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
