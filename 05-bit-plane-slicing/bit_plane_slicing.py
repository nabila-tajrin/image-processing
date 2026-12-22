"""
IP Exp-4 — Gray-level slicing + bit-plane slicing on an 8-bit image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def make_synthetic(h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = (
        30
        + 50 * (xx / w)
        + 40 * (yy / h)
        + 80 * ((xx // 32 + yy // 32) % 2)
        + 40 * np.sin(2 * np.pi * xx / 40)
    )
    return np.clip(img, 0, 255).astype(np.uint8)


def load_gray(path: Path | None) -> np.ndarray:
    if path is None or not path.exists():
        print("No input image — using synthetic pattern.")
        return make_synthetic()
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read: {path}")
    print(f"Loaded {path} shape={img.shape}")
    return img


def bit_planes(img: np.ndarray) -> list[np.ndarray]:
    """Return 8 planes; each pixel is 0 or 255 if that bit is set."""
    planes = []
    for b in range(8):
        plane = ((img >> b) & 1) * 255
        planes.append(plane.astype(np.uint8))
    return planes


def reconstruct_from_msb(img: np.ndarray, n_msb: int) -> np.ndarray:
    """Keep only the top n_msb bits (MSB side)."""
    n_msb = max(1, min(8, n_msb))
    mask = 0
    for b in range(8 - n_msb, 8):
        mask |= 1 << b
    return (img & mask).astype(np.uint8)


def gray_level_slice(
    img: np.ndarray, low: int, high: int, highlight: int = 255, background: int = 0
) -> np.ndarray:
    """Intensity band [low, high] -> highlight; others -> background (binary style)."""
    out = np.full_like(img, background)
    mask = (img >= low) & (img <= high)
    out[mask] = highlight
    return out


def gray_level_slice_preserve(
    img: np.ndarray, low: int, high: int, highlight: int = 255
) -> np.ndarray:
    """Band -> highlight; outside band keep original intensity."""
    out = img.copy()
    mask = (img >= low) & (img <= high)
    out[mask] = highlight
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="IP Exp-4 bit-plane + gray-level slicing")
    parser.add_argument("--image", type=str, default="data/input.png")
    parser.add_argument("--low", type=int, default=100, help="Gray-level slice low")
    parser.add_argument("--high", type=int, default=150, help="Gray-level slice high")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = load_gray(Path(args.image))

    # --- Bit planes ---
    planes = bit_planes(img)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(planes[i], cmap="gray")
        ax.set_title(f"Bit plane {i} ({'LSB' if i == 0 else 'MSB' if i == 7 else ''})")
        ax.axis("off")
    fig.suptitle("Bit-plane slicing (0 = LSB … 7 = MSB)")
    fig.tight_layout()
    p = out / "bit_planes.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"Saved {p}")

    # --- Gray-level slicing ---
    binary_style = gray_level_slice(img, args.low, args.high)
    preserve_style = gray_level_slice_preserve(img, args.low, args.high)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    axes[1].imshow(binary_style, cmap="gray")
    axes[1].set_title(f"Slice [{args.low},{args.high}] binary")
    axes[2].imshow(preserve_style, cmap="gray")
    axes[2].set_title(f"Slice [{args.low},{args.high}] preserve")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    p = out / "gray_level_slicing.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"Saved {p}")

    # --- MSB reconstructions ---
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.ravel()):
        n = i + 1
        rec = reconstruct_from_msb(img, n)
        ax.imshow(rec, cmap="gray")
        ax.set_title(f"Top {n} MSB plane(s)")
        ax.axis("off")
    fig.suptitle("Reconstruction from MSB bit planes")
    fig.tight_layout()
    p = out / "msb_reconstruction.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"Saved {p}")
    print("Done.")


if __name__ == "__main__":
    main()
