from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .render import RenderBuffers


def save_debug_frame(out_dir: Path, stem: str, buffers: RenderBuffers) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(buffers.rgb).save(out_dir / f"{stem}_rgb.png")
    Image.fromarray((buffers.mask.astype(np.uint8) * 255)).save(out_dir / f"{stem}_mask.png")

    depth_mm = np.rint(buffers.depth_m * 1000.0).astype(np.uint16)
    Image.fromarray(depth_mm).save(out_dir / f"{stem}_depth_mm.png")
    np.save(out_dir / f"{stem}_depth_m.npy", buffers.depth_m.astype(np.float32))

    depth_vis = colorize_depth(buffers.depth_m, buffers.mask)
    Image.fromarray(depth_vis).save(out_dir / f"{stem}_depth_vis.png")

    normal_vis = ((buffers.normal + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    normal_vis[~buffers.mask] = 0
    Image.fromarray(normal_vis).save(out_dir / f"{stem}_normal.png")

    fig, axs = plt.subplots(1, 4, figsize=(12, 3), dpi=140)
    axs[0].imshow(buffers.rgb)
    axs[0].set_title("RGB render")
    axs[1].imshow(depth_vis)
    axs[1].set_title("GT z-depth")
    axs[2].imshow(buffers.mask, cmap="gray")
    axs[2].set_title("Cube mask")
    axs[3].imshow(normal_vis)
    axs[3].set_title("Surface normal")
    for ax in axs:
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(out_dir / f"{stem}_debug_panel.png")
    plt.close(fig)


def colorize_depth(depth_m: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    valid = np.isfinite(depth_m)
    if mask is not None:
        valid &= mask
    if not np.any(valid):
        return np.zeros((*depth_m.shape, 3), dtype=np.uint8)
    lo, hi = np.percentile(depth_m[valid], [1, 99])
    if hi <= lo:
        hi = lo + 1e-6
    normalized = np.clip((depth_m - lo) / (hi - lo), 0.0, 1.0)
    cmap = plt.get_cmap("viridis")
    rgb = (cmap(normalized)[..., :3] * 255).astype(np.uint8)
    if mask is not None:
        rgb[~mask] = np.array([32, 32, 32], dtype=np.uint8)
    return rgb


def save_sequence_contact_sheet(out_dir: Path, stems: list[str], suffix: str = "debug_panel") -> None:
    if not stems:
        return
    images = [Image.open(out_dir / f"{stem}_{suffix}.png").convert("RGB") for stem in stems]
    width, height = images[0].size
    cols = min(3, len(images))
    rows = int(np.ceil(len(images) / cols))
    sheet = Image.new("RGB", (cols * width, rows * height), color=(24, 24, 24))
    for idx, image in enumerate(images):
        sheet.paste(image, ((idx % cols) * width, (idx // cols) * height))
    sheet.save(out_dir / f"contact_sheet_{suffix}.png")
