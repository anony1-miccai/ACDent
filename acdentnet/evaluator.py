from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable

import torch
from torch.utils.data import DataLoader

from .config import DEFAULT_CONFIG
from .data import HeatmapDentalDataset, load_json
from .metrics import evaluate
from .model import HeatmapNet


def _extract_state_dict(ckpt: object) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            value = ckpt.get(key)
            if isinstance(value, dict):
                return {k: v for k, v in value.items() if isinstance(k, str) and torch.is_tensor(v)}
        if all(isinstance(k, str) for k in ckpt.keys()):
            filtered = {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
            if filtered:
                return filtered
    raise ValueError("Unsupported checkpoint format")


def _strip_prefix(state: Dict[str, torch.Tensor], prefixes: Iterable[str]) -> Dict[str, torch.Tensor]:
    out = dict(state)
    for prefix in prefixes:
        if any(k.startswith(prefix) for k in out.keys()):
            out = {k[len(prefix) :] if k.startswith(prefix) else k: v for k, v in out.items()}
    return out


def load_checkpoint(model: HeatmapNet, checkpoint: Path, device: torch.device) -> None:
    raw = torch.load(checkpoint, map_location=device)
    state = _extract_state_dict(raw)
    candidates = [
        state,
        _strip_prefix(state, ("module.",)),
        _strip_prefix(state, ("net.",)),
        _strip_prefix(state, ("model.",)),
        _strip_prefix(state, ("module.", "net.")),
        _strip_prefix(state, ("module.", "model.")),
        _strip_prefix(state, ("net.", "module.")),
        _strip_prefix(state, ("model.", "module.")),
    ]
    last_err = None
    for cand in candidates:
        try:
            model.load_state_dict(cand, strict=True)
            return
        except RuntimeError as err:
            last_err = err
    model_state = model.state_dict()
    for cand in candidates:
        subset = {k: v for k, v in cand.items() if k in model_state and model_state[k].shape == v.shape}
        if len(subset) < max(1, int(0.5 * len(model_state))):
            continue
        model.load_state_dict(subset, strict=False)
        return
    if last_err is not None:
        raise last_err
    raise RuntimeError("Failed to load checkpoint")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an ACDentNet model on test data")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_CONFIG.default_split_root)
    parser.add_argument("--fold-name", type=str, default="fold_1")
    parser.add_argument("--test-img-dir", type=Path, default=None)
    parser.add_argument("--test-ann-file", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.batch_size)
    parser.add_argument("--pred-json", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DEFAULT_CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.test_img_dir is not None and args.test_ann_file is not None:
        test_img_dir = args.test_img_dir
        test_ann_file = args.test_ann_file
    else:
        fold_root = args.split_root / args.fold_name
        test_img_dir = fold_root / "test" / "images"
        test_ann_file = fold_root / "test_annotations.json"

    if not args.weights.exists():
        raise FileNotFoundError("Model weights file not found")
    if not test_img_dir.exists() or not test_ann_file.exists():
        raise FileNotFoundError("Test assets missing")

    test_data = load_json(test_ann_file)
    test_keys = list(test_data.keys())
    test_ds = HeatmapDentalDataset(test_keys, test_data, test_img_dir, cfg)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = HeatmapNet(cfg).to(device)
    load_checkpoint(model, args.weights, device)

    pred_json = args.pred_json if args.pred_json else Path("predictions.json")
    metrics = evaluate(model, test_loader, pred_json, cfg, device)

    print(json.dumps(metrics, indent=2))

    if args.metrics_json is not None:
        with args.metrics_json.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
