from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import cv2
import gradio as gr
import numpy as np
import torch
from torchvision import transforms

from acdentnet.config import DEFAULT_CONFIG
from acdentnet.evaluator import load_checkpoint
from acdentnet.geometry import decode_heatmap, line_len
from acdentnet.model import HeatmapNet

CFG = DEFAULT_CONFIG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
_MODEL_CACHE: Dict[str, HeatmapNet] = {}
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
INFER_DIR = ASSETS_DIR / "inference"
BEST_OVERALL_CHECKPOINT = str(ASSETS_DIR / "checkpoints" / "best_model_overall.pth")
ARCH_DEFAULT_CHECKPOINTS = {
    "maxilla": BEST_OVERALL_CHECKPOINT,
    "mandible": BEST_OVERALL_CHECKPOINT,
}
DEFAULT_CHECKPOINT = ARCH_DEFAULT_CHECKPOINTS["mandible"]
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 7860
SHARE = True


def get_model(checkpoint):
    checkpoint = str(Path(checkpoint).expanduser().resolve())
    if checkpoint in _MODEL_CACHE:
        return _MODEL_CACHE[checkpoint]
    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError("Model weights file not found")
    model = HeatmapNet(CFG).to(DEVICE)
    load_checkpoint(model, ckpt_path, DEVICE)
    model.eval()
    _MODEL_CACHE[checkpoint] = model
    return model


def moyers_per_side_mm(lower_incisor_sum_mm, gender):
    table = {
        "male": {
            19.5: 20.44,
            20.0: 20.77,
            20.5: 21.11,
            21.0: 21.44,
            21.5: 21.78,
            22.0: 22.11,
            22.5: 22.44,
            23.0: 22.78,
            23.5: 23.11,
            24.0: 23.45,
            24.5: 23.78,
            25.0: 24.12,
            25.5: 24.45,
        },
        "female": {
            19.5: 20.39,
            20.0: 20.72,
            20.5: 21.05,
            21.0: 21.37,
            21.5: 21.70,
            22.0: 22.02,
            22.5: 22.35,
            23.0: 22.68,
            23.5: 23.00,
            24.0: 23.33,
            24.5: 23.65,
            25.0: 23.98,
            25.5: 24.31,
        },
    }
    g = table.get(str(gender).lower(), table["male"])
    predicted_key = round(10.5 + (lower_incisor_sum_mm / 2.0), 1)
    closest_key = min(g.keys(), key=lambda k: abs(predicted_key - k))
    return float(g[closest_key])


def discrepancy_analysis(lower_incisor_sum_mm, arc_lines_mm, arch, gender):
    lower_incisor_sum_mm = float(lower_incisor_sum_mm)
    left_available_mm = float(arc_lines_mm[0])
    right_available_mm = float(arc_lines_mm[1])
    if arch == "maxilla":
        tanaka_predicted_per_side_mm = float((lower_incisor_sum_mm / 2.0) + 11.0)
    else:
        tanaka_predicted_per_side_mm = float((lower_incisor_sum_mm / 2.0) + 10.5)
    moyers_predicted_per_side_mm = moyers_per_side_mm(lower_incisor_sum_mm, gender)
    tanaka_left_mm = float(left_available_mm - tanaka_predicted_per_side_mm)
    tanaka_right_mm = float(right_available_mm - tanaka_predicted_per_side_mm)
    moyers_left_mm = float(left_available_mm - moyers_predicted_per_side_mm)
    moyers_right_mm = float(right_available_mm - moyers_predicted_per_side_mm)
    return {
        "lower_incisor_sum_mm": lower_incisor_sum_mm,
        "left_available_mm": left_available_mm,
        "right_available_mm": right_available_mm,
        "tanaka_predicted_per_side_mm": tanaka_predicted_per_side_mm,
        "tanaka_left_discrepancy_mm": tanaka_left_mm,
        "tanaka_right_discrepancy_mm": tanaka_right_mm,
        "tanaka_mean_discrepancy_mm": float((tanaka_left_mm + tanaka_right_mm) / 2.0),
        "moyers_predicted_per_side_mm": moyers_predicted_per_side_mm,
        "moyers_left_discrepancy_mm": moyers_left_mm,
        "moyers_right_discrepancy_mm": moyers_right_mm,
        "moyers_mean_discrepancy_mm": float((moyers_left_mm + moyers_right_mm) / 2.0),
        "gender": gender,
    }


def infer_lines(image_rgb, checkpoint, arch, gender):
    model = get_model(checkpoint)

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    resized_bgr = cv2.resize(image_bgr, (CFG.img_size, CFG.img_size))
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    x = _TRANSFORM(resized_rgb).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model(x)[0]

    coords_hm = decode_heatmap(pred, CFG.num_kps)
    points = [[px * CFG.img_size / CFG.heatmap_size, py * CFG.img_size / CFG.heatmap_size] for px, py in coords_hm]

    def make_line(name, i1, i2):
        p1 = points[i1]
        p2 = points[i2]
        return {
            "name": name,
            "x1": float(p1[0]),
            "y1": float(p1[1]),
            "x2": float(p2[0]),
            "y2": float(p2[1]),
            "length_px": float(line_len(p1, p2)),
        }

    if arch == "maxilla":
        scale_line = make_line("scale", 0, 1)
        arc_a = make_line("left_arc", 2, 3)
        arc_b = make_line("right_arc", 4, 5)
        arc_pair = sorted([arc_a, arc_b], key=lambda d: 0.5 * (d["x1"] + d["x2"]))
        arc_pair[0]["name"] = "left_arc"
        arc_pair[1]["name"] = "right_arc"
        lines = [scale_line, arc_pair[0], arc_pair[1]]
    else:
        scale_line = make_line("scale", 0, 1)
        inc_lines = [
            make_line("incisor_1", 2, 3),
            make_line("incisor_2", 4, 5),
            make_line("incisor_3", 6, 7),
            make_line("incisor_4", 8, 9),
        ]
        arc_a = make_line("left_arc", 10, 11)
        arc_b = make_line("right_arc", 12, 13)
        arc_pair = sorted([arc_a, arc_b], key=lambda d: 0.5 * (d["x1"] + d["x2"]))
        arc_pair[0]["name"] = "left_arc"
        arc_pair[1]["name"] = "right_arc"
        lines = [scale_line, *inc_lines, arc_pair[0], arc_pair[1]]

    scale_px = lines[0]["length_px"]
    px_to_mm = 5.0 / scale_px if scale_px > 1e-6 else None
    if px_to_mm is not None:
        for item in lines:
            item["length_mm"] = float(item["length_px"] * px_to_mm)

    canvas = resized_bgr.copy()
    colors = [(255, 255, 0), (0, 255, 0), (0, 200, 255), (255, 0, 0), (255, 0, 255), (0, 0, 255), (255, 128, 0)]

    for idx, item in enumerate(lines):
        p1 = (int(item["x1"]), int(item["y1"]))
        p2 = (int(item["x2"]), int(item["y2"]))
        color = colors[idx % len(colors)]
        cv2.line(canvas, p1, p2, color, 2)
        cv2.circle(canvas, p1, 4, (0, 0, 255), -1)
        cv2.circle(canvas, p2, 4, (0, 0, 255), -1)
        mx = int((p1[0] + p2[0]) / 2)
        my = int((p1[1] + p2[1]) / 2)
        cv2.putText(canvas, f"{item['name']}: {item['length_px']:.1f}px", (mx + 4, my - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    overlay_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    payload = {
        "resized_shape": [CFG.img_size, CFG.img_size],
        "arch": arch,
        "lines": lines,
    }
    return overlay_rgb, lines, payload


def run_ui(mandible_image, maxilla_image, gender):
    if mandible_image is None or maxilla_image is None:
        raise gr.Error("Please upload both mandible and maxilla images")
    mandible_ckpt = ARCH_DEFAULT_CHECKPOINTS["mandible"]
    maxilla_ckpt = ARCH_DEFAULT_CHECKPOINTS["maxilla"]
    mandible_overlay, mandible_lines, mandible_payload = infer_lines(mandible_image, mandible_ckpt, "mandible", gender)
    maxilla_overlay, maxilla_lines, maxilla_payload = infer_lines(maxilla_image, maxilla_ckpt, "maxilla", gender)
    lower_incisor_sum_mm = float(sum(mandible_lines[i]["length_mm"] for i in [1, 2, 3, 4]))
    mandible_disc = discrepancy_analysis(lower_incisor_sum_mm, [mandible_lines[5]["length_mm"], mandible_lines[6]["length_mm"]], "mandible", gender)
    maxilla_disc = discrepancy_analysis(lower_incisor_sum_mm, [maxilla_lines[1]["length_mm"], maxilla_lines[2]["length_mm"]], "maxilla", gender)
    combined_payload = {
        "mandible": {**mandible_payload, "tooth_discrepancy": mandible_disc},
        "maxilla": {**maxilla_payload, "tooth_discrepancy": maxilla_disc},
    }
    INFER_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(INFER_DIR / "latest_mandible_overlay.png"), cv2.cvtColor(mandible_overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(INFER_DIR / "latest_maxilla_overlay.png"), cv2.cvtColor(maxilla_overlay, cv2.COLOR_RGB2BGR))
    with (INFER_DIR / "latest_combined_lines.json").open("w", encoding="utf-8") as f:
        json.dump(combined_payload, f, indent=2)
    table_lines = []
    table_lines.append("Mandible Lines")
    for item in mandible_lines:
        table_lines.append(
            f"{item['name']}: ({item['x1']:.2f}, {item['y1']:.2f}) -> ({item['x2']:.2f}, {item['y2']:.2f}) | "
            f"{item['length_px']:.4f}px | {item.get('length_mm', float('nan')):.4f}mm"
        )
    table_lines.append("")
    table_lines.append("Maxilla Lines")
    for item in maxilla_lines:
        table_lines.append(
            f"{item['name']}: ({item['x1']:.2f}, {item['y1']:.2f}) -> ({item['x2']:.2f}, {item['y2']:.2f}) | "
            f"{item['length_px']:.4f}px | {item.get('length_mm', float('nan')):.4f}mm"
        )
    table_lines.append("")
    table_lines.append("Discrepancy Analysis (Mandible)")
    table_lines.append(f"Lower incisor sum: {mandible_disc['lower_incisor_sum_mm']:.4f} mm")
    table_lines.append(f"Tanaka-Johnson discrepancy (mean): {mandible_disc['tanaka_mean_discrepancy_mm']:.4f} mm")
    table_lines.append(f"Moyers discrepancy (mean): {mandible_disc['moyers_mean_discrepancy_mm']:.4f} mm")
    table_lines.append("")
    table_lines.append("Discrepancy Analysis (Maxilla)")
    table_lines.append(f"Lower incisor sum (from mandible): {maxilla_disc['lower_incisor_sum_mm']:.4f} mm")
    table_lines.append(f"Tanaka-Johnson discrepancy (mean): {maxilla_disc['tanaka_mean_discrepancy_mm']:.4f} mm")
    table_lines.append(f"Moyers discrepancy (mean): {maxilla_disc['moyers_mean_discrepancy_mm']:.4f} mm")
    return mandible_overlay, maxilla_overlay, "\n".join(table_lines), json.dumps(combined_payload, indent=2)


def build_demo(default_checkpoint):
    with gr.Blocks(title="ACDentNet") as demo:
        gr.Markdown("# ACDentNet Dual-Arch Line Measurement")
        with gr.Row():
            mandible_in = gr.Image(type="numpy", label="Mandible Image")
            maxilla_in = gr.Image(type="numpy", label="Maxilla Image")
        with gr.Row():
            mandible_out = gr.Image(type="numpy", label="Mandible Overlay (512x512)")
            maxilla_out = gr.Image(type="numpy", label="Maxilla Overlay (512x512)")
        gender_box = gr.Radio(choices=["Male", "Female"], value="Male", label="Gender")
        run_btn = gr.Button("Run Inference")
        table_out = gr.Textbox(label="Measurements and Discrepancy", lines=20)
        json_out = gr.Textbox(label="Output JSON", lines=24)
        run_btn.click(
            fn=run_ui,
            inputs=[mandible_in, maxilla_in, gender_box],
            outputs=[mandible_out, maxilla_out, table_out, json_out],
            api_name=False,
            show_api=False,
        )
    return demo


def main() -> None:
    demo = build_demo(DEFAULT_CHECKPOINT)
    demo.launch(server_name=SERVER_HOST, server_port=SERVER_PORT, share=SHARE, show_api=False)


if __name__ == "__main__":
    main()
