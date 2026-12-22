"""
IP Exp-8 — Image compression using DCT transform.

Part A: full-image DCT + reconstruction + MSE
Part B: 8x8 block DCT with high-frequency truncation + MSE
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def make_synthetic(h: int = 256, w: int = 256) -> np.ndarray:
    """Simple test pattern if no input image is provided."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = (
        40
        + 80 * (xx / w)
        + 60 * np.sin(2 * np.pi * xx / 32)
        + 40 * np.sin(2 * np.pi * yy / 24)
    )
    return np.clip(img, 0, 255).astype(np.uint8)


def load_gray(path: Path | None) -> np.ndarray:
    if path is None or not path.exists():
        print("No input image found — using synthetic test pattern.")
        return make_synthetic()
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    # crop to multiples of 8 for clean block DCT
    h, w = img.shape
    img = img[: h - h % 8, : w - w % 8]
    print(f"Loaded {path}  shape={img.shape}")
    return img


def mse(a: np.ndarray, b: np.ndarray) -> float:
    err = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(err**2))


def part_a_full_dct(img: np.ndarray, out: Path) -> np.ndarray:
    imf = np.float32(img) / 255.0
    dctim = cv2.dct(imf)
    dct_visual = np.log1p(np.abs(dctim))

    rec = cv2.idct(dctim)
    rec_u8 = np.uint8(np.clip(rec * 255.0, 0, 255))

    m = mse(img, rec_u8)
    print(f"Part A — full DCT reconstruction MSE: {m:.6f}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    axes[1].imshow(dct_visual, cmap="gray")
    axes[1].set_title("DCT (log magnitude)")
    axes[2].imshow(rec_u8, cmap="gray")
    axes[2].set_title(f"Reconstructed\nMSE={m:.4f}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    path = out / "part_a_full_dct.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved {path}")
    return rec_u8


def part_b_block_dct(img: np.ndarray, out: Path, keep: int = 5) -> np.ndarray:
    """8x8 block DCT; keep top-left keep x keep coefficients, zero the rest."""
    block = 8
    h, w = img.shape
    compressed = np.zeros_like(img, dtype=np.float32)

    for i in range(0, h, block):
        for j in range(0, w, block):
            patch = np.float32(img[i : i + block, j : j + block]) / 255.0
            if patch.shape != (block, block):
                continue
            D = cv2.dct(patch)
            # keep low-frequency top-left; zero high frequencies
            mask = np.zeros_like(D)
            k = max(1, min(keep, block))
            mask[:k, :k] = 1.0
            D = D * mask
            rec = cv2.idct(D)
            compressed[i : i + block, j : j + block] = rec

    compressed_u8 = np.uint8(np.clip(compressed * 255.0, 0, 255))
    m = mse(img, compressed_u8)
    print(f"Part B — 8x8 block DCT (keep {keep}x{keep}) MSE: {m:.6f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    axes[1].imshow(compressed_u8, cmap="gray")
    axes[1].set_title(f"Compressed (keep {keep}×{keep})\nMSE={m:.4f}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    path = out / "part_b_block_dct.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved {path}")
    return compressed_u8


def main() -> None:
    parser = argparse.ArgumentParser(description="IP Exp-8 DCT image compression")
    parser.add_argument("--image", type=str, default="data/input.png")
    parser.add_argument(
        "--keep",
        type=int,
        default=5,
        help="Keep top-left keep×keep DCT coeffs per 8×8 block",
    )
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = load_gray(Path(args.image))
    print(f"Image shape: {img.shape}, pixels: {img.size}")

    part_a_full_dct(img, out)
    part_b_block_dct(img, out, keep=args.keep)
    print("Done.")


if __name__ == "__main__":
    main()
