"""Draw the M1.2 training / diagnostics figure with Pillow (no plotting dependency).

Reads the JSON produced by train_m1_2.py and writes:
    reports/m1_2_training_curves.png

Run from the project root:
    .venv\\Scripts\\python.exe -m experiments.m1_toy.plot_m1_2
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from .config import REPORTS_DIR
from .make_preview import ACCENT, AMBER, BG_BOTTOM, BG_TOP, CARD, CARD_EDGE, MUTED, TEXT, _load_font


WIDTH, HEIGHT = 1400, 1040
MARGIN, GAP, PANEL_W, PANEL_H = 40, 24, 648, 400
TOP_ROW, BOTTOM_ROW = 140, 562
PINK = (244, 114, 182)
BLUE = (125, 211, 252)
GRID = (38, 65, 91)
SOFT = (166, 190, 213)


def _load_json(name: str) -> dict:
    return json.loads((REPORTS_DIR / name).read_text(encoding="utf-8"))


def _panel(draw: ImageDraw.ImageDraw, x: int, y: int, title: str, subtitle: str) -> tuple[int, int, int, int]:
    draw.rounded_rectangle((x, y, x + PANEL_W, y + PANEL_H), radius=22, fill=(13, 30, 49), outline=CARD_EDGE, width=1)
    draw.text((x + 24, y + 17), title, font=_load_font(22, bold=True), fill=TEXT)
    draw.text((x + 24, y + 49), subtitle, font=_load_font(14), fill=MUTED)
    return x + 76, y + 112, x + PANEL_W - 28, y + PANEL_H - 56


def _x_positions(epochs: list[int], left: int, right: int) -> list[float]:
    first, last = epochs[0], epochs[-1]
    return [left + (epoch - first) / (last - first) * (right - left) for epoch in epochs]


def _draw_axes_and_x_ticks(
    draw: ImageDraw.ImageDraw,
    epochs: list[int],
    left: int,
    right: int,
    top: int,
    bottom: int,
) -> None:
    xs = _x_positions(epochs, left, right)
    tick_epochs = [epochs[0], 5, 10, 15, epochs[-1]]
    tick_font = _load_font(13)
    for tick in tick_epochs:
        if tick not in epochs:
            continue
        x = xs[epochs.index(tick)]
        draw.line((x, top, x, bottom), fill=GRID, width=1)
        draw.text((x, bottom + 21), str(tick), font=tick_font, fill=MUTED, anchor="mm")
    draw.text((right, bottom + 43), "epoch", font=tick_font, fill=MUTED, anchor="rm")


def _dashed_segment(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    fill: tuple[int, int, int],
    width: int = 2,
    dash: float = 9.0,
    gap: float = 6.0,
) -> None:
    x0, y0 = start
    x1, y1 = end
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if length == 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    position = 0.0
    while position < length:
        end_position = min(position + dash, length)
        draw.line(
            (x0 + ux * position, y0 + uy * position, x0 + ux * end_position, y0 + uy * end_position),
            fill=fill,
            width=width,
        )
        position += dash + gap


def _legend_item(draw: ImageDraw.ImageDraw, x: int, y: int, color: tuple[int, int, int], label: str, dashed: bool = False) -> None:
    if dashed:
        _dashed_segment(draw, (x, y), (x + 24, y), color, width=3, dash=5, gap=4)
    else:
        draw.line((x, y, x + 24, y), fill=color, width=3)
    draw.text((x + 32, y), label, font=_load_font(14), fill=SOFT, anchor="lm")


def _draw_loss_panel(draw: ImageDraw.ImageDraw, x: int, y: int, main: dict) -> None:
    history = main["history"][1:]
    epochs = [row["epoch"] for row in history]
    left, top, right, bottom = _panel(
        draw,
        x,
        y,
        "潜空间预测误差（越低越好）",
        "主指标：验证集单步 normalized latent MSE。纵轴为对数刻度；灰虚线为状态不变参考。",
    )
    _legend_item(draw, x + 24, y + 83, ACCENT, f"train 预测损失（末轮 {history[-1]['train_pred_loss']:.5f}）")
    _legend_item(draw, x + 332, y + 83, AMBER, f"validation（末轮 {history[-1]['val_loss']:.5f}）")
    _legend_item(draw, x + 24, y + 102, (148, 163, 184), "状态不变参考 persistence", dashed=True)

    import math

    log_min, log_max = math.log10(0.0003), math.log10(0.4)
    ticks = [0.0005, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]

    def y_map(value: float) -> float:
        return bottom - (math.log10(value) - log_min) / (log_max - log_min) * (bottom - top)

    for tick in ticks:
        y_pos = y_map(tick)
        draw.line((left, y_pos, right, y_pos), fill=GRID, width=1)
        label = f"{tick:g}" if tick >= 0.001 else "0.0005"
        draw.text((left - 10, y_pos), label, font=_load_font(13), fill=MUTED, anchor="rm")
    _draw_axes_and_x_ticks(draw, epochs, left, right, top, bottom)
    draw.line((left, bottom, right, bottom), fill=CARD_EDGE, width=1)

    xs = _x_positions(epochs, left, right)
    series = [
        ("train_pred_loss", ACCENT, False),
        ("val_loss", AMBER, False),
        ("persistence_loss", (148, 163, 184), True),
    ]
    for key, color, dashed in series:
        points = [(xs[i], y_map(row[key])) for i, row in enumerate(history)]
        for i in range(len(points) - 1):
            if dashed:
                _dashed_segment(draw, points[i], points[i + 1], color, width=2)
            else:
                draw.line((*points[i], *points[i + 1]), fill=color, width=3)
        draw.ellipse((points[-1][0] - 4, points[-1][1] - 4, points[-1][0] + 4, points[-1][1] + 4), fill=color)
        draw.ellipse((points[0][0] - 3, points[0][1] - 3, points[0][0] + 3, points[0][1] + 3), fill=color)


def _draw_action_panel(draw: ImageDraw.ImageDraw, x: int, y: int, main: dict, ablation: dict) -> None:
    history_main = main["history"][1:]
    history_ablation = ablation["history"][1:]
    epochs = [row["epoch"] for row in history_main]
    left, top, right, bottom = _panel(
        draw,
        x,
        y,
        "动作真的被模型用上了吗？",
        "只统计物块真的移动的验证转移：四个候选动作中，真动作的预测是否最接近真实下一步。",
    )
    main_final = history_main[-1]["action_top1_accuracy_when_moved"]
    ablation_final = history_ablation[-1]["action_top1_accuracy_when_moved"]
    _legend_item(draw, x + 24, y + 83, ACCENT, f"动作条件主模型（末轮 {main_final * 100:.1f}%）")
    _legend_item(draw, x + 340, y + 83, PINK, f"去掉方差正则消融（末轮 {ablation_final * 100:.1f}%）")
    def y_map(value: float) -> float:
        return bottom - value * (bottom - top)

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y_pos = y_map(tick)
        draw.line((left, y_pos, right, y_pos), fill=GRID, width=1)
        draw.text((left - 10, y_pos), f"{tick * 100:.0f}%", font=_load_font(13), fill=MUTED, anchor="rm")
    # Chance is 25% among four actions.
    chance_y = y_map(0.25)
    _dashed_segment(draw, (left, chance_y), (right, chance_y), (107, 114, 128), width=2, dash=7, gap=6)
    draw.text((right - 8, chance_y - 11), "随机猜 = 25%", font=_load_font(13), fill=(148, 163, 184), anchor="rm")
    _draw_axes_and_x_ticks(draw, epochs, left, right, top, bottom)
    draw.line((left, bottom, right, bottom), fill=CARD_EDGE, width=1)

    xs = _x_positions(epochs, left, right)
    for history, color in [(history_main, ACCENT), (history_ablation, PINK)]:
        points = [(xs[i], y_map(row["action_top1_accuracy_when_moved"])) for i, row in enumerate(history)]
        for i in range(len(points) - 1):
            draw.line((*points[i], *points[i + 1]), fill=color, width=3)
        draw.ellipse((points[-1][0] - 4, points[-1][1] - 4, points[-1][0] + 4, points[-1][1] + 4), fill=color)
        draw.ellipse((points[0][0] - 3, points[0][1] - 3, points[0][0] + 3, points[0][1] + 3), fill=color)


def _draw_probe_panel(draw: ImageDraw.ImageDraw, x: int, y: int, main: dict, ablation: dict) -> None:
    left, top, right, bottom = _panel(
        draw,
        x,
        y,
        "潜表征保留了位置信息吗？",
        "训练一个只在 train 潜变量上拟合的线性探针，在 validation 上解码 (row,col)/7；误差越小越好。",
    )
    values = [
        ("主模型\n方差权重=0.1", main["final_diagnostics"]["position_probe_mse"], ACCENT),
        ("无方差正则\n消融", ablation["final_diagnostics"]["position_probe_mse"], PINK),
        ("只猜均值\n参考", main["final_diagnostics"]["position_mean_baseline_mse"], (100, 116, 139)),
    ]
    y_max = 0.12
    for tick in [0.0, 0.03, 0.06, 0.09, 0.12]:
        y_pos = bottom - tick / y_max * (bottom - top)
        draw.line((left, y_pos, right, y_pos), fill=GRID, width=1)
        draw.text((left - 10, y_pos), f"{tick:.2f}", font=_load_font(13), fill=MUTED, anchor="rm")

    slot = (right - left) / 3
    bar_width = 112
    for i, (label, value, color) in enumerate(values):
        center = left + slot * (i + 0.5)
        bar_top = bottom - value / y_max * (bottom - top)
        draw.rounded_rectangle((center - bar_width / 2, bar_top, center + bar_width / 2, bottom), radius=9, fill=color)
        draw.text((center, bar_top - 17), f"{value:.5f}", font=_load_font(18, bold=True), fill=TEXT, anchor="mm")
        draw.multiline_text((center, bottom + 42), label, font=_load_font(14), fill=SOFT, anchor="mm", align="center", spacing=4)

    draw.line((left, bottom, right, bottom), fill=CARD_EDGE, width=1)


def _draw_summary_panel(draw: ImageDraw.ImageDraw, x: int, y: int, main: dict, overfit: dict) -> None:
    draw.rounded_rectangle((x, y, x + PANEL_W, y + PANEL_H), radius=22, fill=(13, 30, 49), outline=CARD_EDGE, width=1)
    draw.text((x + 24, y + 17), "M1.2 健康检查：不是 M1 验收", font=_load_font(22, bold=True), fill=TEXT)
    draw.text((x + 24, y + 49), "单种子 pipeline 检查；正式对比与 3-seed 门槛留在 M1.3。", font=_load_font(14), fill=MUTED)
    final = main["final"]
    diagnostics = main["final_diagnostics"]
    ratio = final["persistence_loss"] / final["val_loss"]
    overfit_initial = overfit["history"][0]["val_loss"]
    overfit_final = overfit["final"]["val_loss"]
    bullets = [
        (ACCENT, f"训练链路可学习：64 样本过拟合 {overfit_initial:.4f} → {overfit_final:.6f}"),
        (ACCENT, f"验证损失：{final['val_loss']:.5f} < 状态不变参考 {final['persistence_loss']:.5f}（{ratio:.2f}× 更低）"),
        (ACCENT, f"动作 top-1（移动样本）：{final['action_top1_accuracy_when_moved'] * 100:.1f}%（随机 25%）"),
        (ACCENT, f"无坍缩：online std {final['online_std']:.3f} / 有效秩 {final['online_effective_rank']:.2f}"),
        (ACCENT, f"位置线性探针 MSE {diagnostics['position_probe_mse']:.5f}（均值基线 {diagnostics['position_mean_baseline_mse']:.5f}）"),
    ]
    y_cursor = y + 92
    for color, text in bullets:
        draw.ellipse((x + 26, y_cursor - 4, x + 34, y_cursor + 4), fill=color)
        draw.text((x + 46, y_cursor), text, font=_load_font(16), fill=TEXT, anchor="lm")
        y_cursor += 36

    box = (x + 24, y + 304, x + PANEL_W - 24, y + 375)
    draw.rounded_rectangle(box, radius=14, fill=(15, 42, 48), outline=(39, 96, 88), width=1)
    draw.text((box[0] + 16, box[1] + 18), "下一步 M1.3：训练忽略动作基线，3 个种子正式对比后，才判定 M1 是否通过。", font=_load_font(15, bold=True), fill=ACCENT, anchor="lm")
    draw.text((box[0] + 16, box[1] + 45), "提醒：训练早期 loss 很低时表征还接近坍缩，不能只挑最低 loss 的那一轮。", font=_load_font(13), fill=SOFT, anchor="lm")


def main() -> int:
    main_metrics = _load_json("m1_2_seed0_metrics.json")
    ablation = _load_json("m1_2_ablation_no_var_metrics.json")
    overfit = _load_json("m1_2_overfit_64_metrics.json")

    canvas = Image.new("RGB", (WIDTH, HEIGHT))
    pixels = canvas.load()
    for row in range(HEIGHT):
        fraction = row / (HEIGHT - 1)
        color = tuple(int(BG_TOP[i] * (1 - fraction) + BG_BOTTOM[i] * fraction) for i in range(3))
        for col in range(WIDTH):
            pixels[col, row] = color
    draw = ImageDraw.Draw(canvas)

    # Header
    draw.rounded_rectangle((48, 36, 55, 112), radius=3, fill=ACCENT)
    draw.text((74, 27), "M1.2 训练曲线与潜表征诊断", font=_load_font(39, bold=True), fill=TEXT)
    subtitle = (
        f"seed 0 · {main_metrics['config']['epochs']} epochs · {main_metrics['train_transitions']:,} train transitions · "
        f"{main_metrics['eval_transitions']:,} val transitions · {main_metrics['device']} · "
        f"latent_dim={main_metrics['config']['latent_dim']} · var_weight={main_metrics['config']['var_weight']}"
    )
    draw.text((75, 83), subtitle, font=_load_font(17), fill=MUTED)
    badge = "M1.2 · 训练管线检查"
    font_badge = _load_font(15, bold=True)
    bbox = draw.textbbox((0, 0), badge, font=font_badge)
    bw = bbox[2] - bbox[0] + 34
    draw.rounded_rectangle((WIDTH - 48 - bw, 42, WIDTH - 48, 84), radius=21, fill=(18, 54, 55), outline=(61, 142, 131), width=1)
    draw.text((WIDTH - 48 - bw // 2, 63), badge, font=font_badge, fill=ACCENT, anchor="mm")

    _draw_loss_panel(draw, MARGIN, TOP_ROW, main_metrics)
    _draw_action_panel(draw, MARGIN + PANEL_W + GAP, TOP_ROW, main_metrics, ablation)
    _draw_probe_panel(draw, MARGIN, BOTTOM_ROW, main_metrics, ablation)
    _draw_summary_panel(draw, MARGIN + PANEL_W + GAP, BOTTOM_ROW, main_metrics, overfit)

    footer1 = "数据：reports/m1_2_seed0_metrics.json（主运行）· m1_2_ablation_no_var_metrics.json（消融）· m1_2_overfit_64_metrics.json（过拟合检查）"
    footer2 = "本图是单种子 M1.2 管线检查，不代表 M1 正式通过；早期 loss 很低可能与表征尚未发展同时出现。"
    draw.text((MARGIN + 4, 982), footer1, font=_load_font(13), fill=MUTED)
    draw.text((MARGIN + 4, 1005), footer2, font=_load_font(13), fill=(119, 144, 168))

    output = REPORTS_DIR / "m1_2_training_curves.png"
    canvas.save(output, format="PNG", optimize=True)
    print(f"Wrote {output.relative_to(REPORTS_DIR.parent)} ({canvas.width}x{canvas.height}, {output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
