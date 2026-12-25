"""Render visible previews of the M1.1 toy data.

The pictures are drawn directly from validation.npz, so they show the actual
stored frames (not a model prediction or a generated video).

Run from the project root after generate_data:
    .venv\\Scripts\\python.exe -m experiments.m1_toy.make_preview
"""

from __future__ import annotations

from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import ACTION_NAMES, DATA_DIR, DEFAULT_CONFIG, REPORTS_DIR, ToyWorldConfig

PREVIEW_TRAJECTORY_INDEX = 0  # validation[0], seed 9000
PREVIEW_STEPS = [0, 2, 4, 6, 8, 10, 12]

ARROWS = {"up": "↑", "down": "↓", "left": "←", "right": "→"}

BG_TOP = (6, 14, 27)
BG_BOTTOM = (10, 24, 40)
CARD = (17, 32, 51)
CARD_EDGE = (43, 67, 94)
TEXT = (235, 242, 250)
MUTED = (145, 167, 190)
ACCENT = (94, 234, 212)
AMBER = (251, 191, 36)
AMBER_LIGHT = (255, 243, 196)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        windows_fonts / ("msyhbd.ttc" if bold else "msyh.ttc"),
        windows_fonts / "msyh.ttc",
        windows_fonts / "segoeui.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _gradient_background(width: int, height: int) -> Image.Image:
    top = np.asarray(BG_TOP, dtype=np.float32)
    bottom = np.asarray(BG_BOTTOM, dtype=np.float32)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        fraction = y / max(1, height - 1)
        image[y, :, :] = (top * (1 - fraction) + bottom * fraction).astype(np.uint8)
    return Image.fromarray(image)


def _draw_world_tile(
    position: tuple[int, int],
    history: list[tuple[int, int]],
    config: ToyWorldConfig,
    tile_px: int = 160,
) -> Image.Image:
    """A human-friendly colored cell view (not the actual model input)."""
    cell = tile_px // config.grid_size
    tile = Image.new("RGB", (tile_px, tile_px), (8, 18, 32))
    draw = ImageDraw.Draw(tile)
    for row in range(config.grid_size):
        for col in range(config.grid_size):
            x0, y0 = col * cell + 1, row * cell + 1
            x1, y1 = (col + 1) * cell - 2, (row + 1) * cell - 2
            fill = (18, 36, 58) if (row + col) % 2 == 0 else (20, 40, 64)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=3, fill=fill)

    centers = [(int(c * cell + cell / 2), int(r * cell + cell / 2)) for r, c in history]
    if len(centers) > 1:
        overlay = Image.new("RGBA", tile.size, (0, 0, 0, 0))
        trail = ImageDraw.Draw(overlay)
        trail.line(centers, fill=(251, 191, 36, 95), width=3, joint="curve")
        for cx, cy in centers[:-1]:
            trail.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=(251, 191, 36, 120))
        tile = Image.alpha_composite(tile.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(tile)

    row, col = position
    x0, y0 = col * cell + 3, row * cell + 3
    x1, y1 = (col + 1) * cell - 4, (row + 1) * cell - 4
    draw.rounded_rectangle((x0, y0, x1, y1), radius=5, fill=AMBER, outline=AMBER_LIGHT, width=1)
    draw.ellipse((x0 + 4, y0 + 4, x0 + 8, y0 + 8), fill=AMBER_LIGHT)
    draw.rectangle((0, 0, tile_px - 1, tile_px - 1), outline=CARD_EDGE, width=1)
    return tile


def _draw_observation_tile(observation: np.ndarray, size: int = 160) -> Image.Image:
    """The actual stored uint8 observation, enlarged with nearest-neighbour."""
    tile = Image.fromarray(observation).resize((size, size), Image.Resampling.NEAREST).convert("RGB")
    ImageDraw.Draw(tile).rectangle((0, 0, size - 1, size - 1), outline=CARD_EDGE, width=1)
    return tile


def _load_validation() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = DATA_DIR / "validation.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `.venv\\Scripts\\python.exe -m experiments.m1_toy.generate_data` first."
        )
    data = np.load(path)
    return data["observations"], data["actions"], data["positions"], data["seeds"]


def make_contact_sheet(observations: np.ndarray, actions: np.ndarray, positions: np.ndarray, seed: int) -> Image.Image:
    config = DEFAULT_CONFIG
    width, height = 1400, 800
    canvas = _gradient_background(width, height)
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font(40, bold=True)
    subtitle_font = _load_font(19)
    section_font = _load_font(21, bold=True)
    label_font = _load_font(17, bold=True)
    small_font = _load_font(16)
    badge_font = _load_font(16, bold=True)
    footer_font = _load_font(16)

    # Header
    draw.rounded_rectangle((48, 38, 55, 114), radius=3, fill=ACCENT)
    draw.text((74, 30), "JEPA-Grasp · 玩具世界预览", font=title_font, fill=TEXT)
    draw.text((75, 86), f"M1.1 数据环境 · 验证轨迹 seed {seed} · 直接读取 validation.npz 的真实帧", font=subtitle_font, fill=MUTED)
    badge_text = "还不是训练好的 AI"
    badge_box = draw.textbbox((0, 0), badge_text, font=badge_font)
    badge_w = badge_box[2] - badge_box[0] + 32
    draw.rounded_rectangle((width - 48 - badge_w, 42, width - 48, 83), radius=20, fill=(28, 47, 56), outline=(60, 113, 118), width=1)
    draw.text((width - 48 - badge_w // 2, 62), badge_text, font=badge_font, fill=ACCENT, anchor="mm")

    tile = 160
    gap = 18
    count = len(PREVIEW_STEPS)
    grid_w = count * tile + (count - 1) * gap
    x_start = (width - grid_w) // 2
    frame_ys = 198
    obs_ys = 474

    draw.text((48, 126), "人看到的：8×8 世界（颜色是为了方便你看，不是模型输入）", font=section_font, fill=TEXT)
    draw.text((48, 403), "模型实际收到的输入：32×32 灰度观测（最近邻放大 5 倍，未做任何美化）", font=section_font, fill=TEXT)

    positions_tuples = [(int(r), int(c)) for r, c in positions]
    for slot, t in enumerate(PREVIEW_STEPS):
        x = x_start + slot * (tile + gap)
        label = f"t={t} · 起点" if t == 0 else f"t={t} · 上一动作 {ARROWS[ACTION_NAMES[int(actions[t - 1])]]}"
        draw.text((x + tile // 2, frame_ys - 23), label, font=label_font, fill=ACCENT, anchor="mm")
        canvas.paste(_draw_world_tile(positions_tuples[t], positions_tuples[: t + 1], config, tile), (x, frame_ys))
        pos_label = "物块 (%d, %d)" % positions_tuples[t]
        draw.text((x + tile // 2, frame_ys + tile + 17), pos_label, font=small_font, fill=MUTED, anchor="mm")
        draw.text((x + tile // 2, obs_ys - 23), f"t={t}", font=label_font, fill=MUTED, anchor="mm")
        canvas.paste(_draw_observation_tile(observations[t], tile), (x, obs_ys))

    arrows = " ".join(ARROWS[ACTION_NAMES[int(a)]] for a in actions)
    draw.text((48, 650), f"seed {seed} 的 12 个动作：{arrows}", font=footer_font, fill=AMBER_LIGHT)
    draw.text((48, 689), "观察图里白块=255、黑=0，每帧只有 4×4=16 个亮像素；它不是重建出来的，而是数据里本来就有的观测。", font=footer_font, fill=MUTED)

    banner = (48, 726, width - 48, 770)
    draw.rounded_rectangle(banner, radius=12, fill=(15, 40, 48), outline=(35, 85, 82), width=1)
    banner_text = "目前是 M1.1：只是规则环境和数据。M1.2 才会训练模型，之后才能看到模型的预测和误差。"
    draw.text((banner[0] + 22, (banner[1] + banner[3]) // 2), banner_text, font=footer_font, fill=ACCENT, anchor="lm")
    return canvas


def make_gif(observations: np.ndarray, actions: np.ndarray, positions: np.ndarray, seed: int) -> list[Image.Image]:
    width, height = 560, 626
    title_font = _load_font(27, bold=True)
    subtitle_font = _load_font(16)
    status_font = _load_font(20, bold=True)
    small_font = _load_font(15)
    obs_size = 384
    x0 = (width - obs_size) // 2
    y0 = 94
    frames: list[Image.Image] = []

    for t in range(observations.shape[0]):
        frame = _gradient_background(width, height)
        draw = ImageDraw.Draw(frame)
        draw.text((32, 22), "JEPA-Grasp · 玩具世界", font=title_font, fill=TEXT)
        draw.text((33, 62), "模型实际输入：32×32 uint8 灰度观测（放大 12 倍）", font=subtitle_font, fill=MUTED)
        obs_tile = Image.fromarray(observations[t]).resize((obs_size, obs_size), Image.Resampling.NEAREST).convert("RGB")
        frame.paste(obs_tile, (x0, y0))
        draw.rectangle((x0, y0, x0 + obs_size, y0 + obs_size), outline=CARD_EDGE, width=2)
        row, col = (int(v) for v in positions[t])
        draw.text((width // 2, 506), f"t={t:02d} · 物块位置 ({row}, {col})", font=status_font, fill=TEXT, anchor="mm")
        if t == 0:
            status = "起始帧，还没有执行动作"
        else:
            name = ACTION_NAMES[int(actions[t - 1])]
            previous = positions[t - 1]
            moved = not (previous[0] == positions[t][0] and previous[1] == positions[t][1])
            status = f"刚执行 {ARROWS[name]} {name}" + ("（撞墙，位置不变）" if not moved else "")
        draw.text((width // 2, 541), status, font=small_font, fill=AMBER_LIGHT, anchor="mm")
        draw.text((width // 2, 576), "M1.1 规则环境 · 不是模型预测", font=small_font, fill=MUTED, anchor="mm")
        frames.append(frame)
    return frames


def main() -> int:
    observations, actions, positions, seeds = _load_validation()
    index = PREVIEW_TRAJECTORY_INDEX
    seed = int(seeds[index])
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = REPORTS_DIR / "m1_1_preview.png"
    gif_path = REPORTS_DIR / "m1_1_preview.gif"

    sheet = make_contact_sheet(observations[index], actions[index], positions[index], seed)
    sheet.save(preview_path, format="PNG", optimize=True)
    frames = make_gif(observations[index], actions[index], positions[index], seed)
    frames[0].save(
        gif_path,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=650,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print("=== M1.1 preview assets written ===")
    print(f"Source: experiments/m1_toy/data/validation.npz index={index} seed={seed}")
    print(f"Contact sheet: {preview_path.relative_to(REPORTS_DIR.parent)} ({sheet.width}x{sheet.height}, {preview_path.stat().st_size} bytes)")
    print(f"Animated GIF : {gif_path.relative_to(REPORTS_DIR.parent)} ({frames[0].width}x{frames[0].height}, {len(frames)} frames, {gif_path.stat().st_size} bytes)")
    print("These are actual stored toy observations, not model predictions or generated video.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
