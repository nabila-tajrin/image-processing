"""
IP Exp-5 — Spatial smoothing: mean (box) blur vs median blur.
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
        40
        + 80 * (xx / w)
        + 50 * ((xx // 40 + yy // 40) % 2)
        + 30 * np.sin(2 * np.pi * xx / 25)
    )
    return np.clip(img, 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float = 0.02) -> np.ndarray:
    out = img.copy()
    n = int(amount * img.size)
    coords = (
        np.random.randint(0, img.shape[0], n),
        np.random.randint(0, img.shape[1], n),
    )
    out[coords] = 255
    coords = (
        np.random.randint(0, img.shape[0], n),
        np.random.randint(0, img.shape[1], n),
    )
    out[coords] = 0
    return out


def load_gray(path: Path | None) -> np.ndarray:
    if path is None or not path.exists():
        print("No input image — using synthetic pattern.")
        return make_synthetic()
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read: {path}")
    print(f"Loaded {path} shape={img.shape}")
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="IP Exp-5 mean vs median smoothing")
    parser.add_argument("--image", type=str, default="data/input.png")
    parser.add_argument(
        "--kernels",
        type=str,
        default="3,5,7",
        help="Comma-separated odd kernel sizes",
    )
    parser.add_argument(
        "--noise",
        action="store_true",
        help="Add salt-and-pepper noise before filtering",
    )
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    kernels = [int(k.strip()) for k in args.kernels.split(",") if k.strip()]
    for k in kernels:
        if k % 2 == 0 or k < 1:
            raise ValueError(f"Kernel sizes must be positive odd integers, got {k}")

    img = load_gray(Path(args.image))
    if args.noise:
        img = add_salt_pepper(img)
        print("Added salt-and-pepper noise")

    # Mean blur row
    mean_results = [(f"Mean {k}×{k}", cv2.blur(img, (k, k))) for k in kernels]
    # Median blur row
    median_results = [
        (f"Median {k}×{k}", cv2.medianBlur(img, k)) for k in kernels
    ]

    n = 1 + len(kernels)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6))

    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Input")
    axes[0, 0].axis("off")
    axes[1, 0].imshow(img, cmap="gray")
    axes[1, 0].set_title("Input")
    axes[1, 0].axis("off")

    for i, (title, im) in enumerate(mean_results, start=1):
        axes[0, i].imshow(im, cmap="gray")
        axes[0, i].set_title(title)
        axes[0, i].axis("off")

    for i, (title, im) in enumerate(median_results, start=1):
        axes[1, i].imshow(im, cmap="gray")
        axes[1, i].set_title(title)
        axes[1, i].axis("off")

    fig.suptitle("Smoothing filters — mean (top) vs median (bottom)")
    fig.tight_layout()
    path = out / "smoothing_comparison.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved {path}")

    # Save individual filtered images
    for title, im in mean_results + median_results:
        safe = title.lower().replace(" ", "_").replace("×", "x")
        cv2.imwrite(str(out / f"{safe}.png"), im)

    print("Done.")


if __name__ == "__main__":
    main()
