"""
IP Exp-6 — Laplacian high-pass kernels + high-boost filtering.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Correct Laplacian kernels (notebook had a typo on negative-4)
KERNELS = {
    "laplacian_+4": np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32),
    "laplacian_-4": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32),
    "laplacian_+8": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
    "laplacian_-8": np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32),
}


def make_synthetic(h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = (
        60
        + 70 * (xx / w)
        + 50 * ((xx // 32) % 2)
        + 40 * np.sin(2 * np.pi * xx / 28)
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


def to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def high_boost(img: np.ndarray, k: float, ksize: int = 9, sigma: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
    mask = img.astype(np.float32) - blurred.astype(np.float32)
    out = img.astype(np.float32) + k * mask
    return to_u8(out), to_u8(mask + 128)  # mask shifted for display


def main() -> None:
    parser = argparse.ArgumentParser(description="IP Exp-6 Laplacian + high-boost")
    parser.add_argument("--image", type=str, default="data/input.png")
    parser.add_argument("--k", type=float, default=1.5, help="High-boost factor")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = load_gray(Path(args.image))

    # --- Part A: Laplacian ---
    lap_results = {}
    for name, ker in KERNELS.items():
        resp = cv2.filter2D(img, ddepth=cv2.CV_32F, kernel=ker)
        # scale for display
        disp = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX)
        lap_results[name] = to_u8(disp)
        cv2.imwrite(str(out / f"{name}.png"), lap_results[name])

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")
    for ax, (name, im) in zip(axes[1:], lap_results.items()):
        ax.imshow(im, cmap="gray")
        ax.set_title(name.replace("laplacian_", ""))
        ax.axis("off")
    fig.suptitle("Laplacian high-pass kernels")
    fig.tight_layout()
    p = out / "laplacian_comparison.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"Saved {p}")

    # --- Part B: High-boost ---
    hb, mask_disp = high_boost(img, k=args.k)
    cv2.imwrite(str(out / "high_boost.png"), hb)
    cv2.imwrite(str(out / "high_pass_mask.png"), mask_disp)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    axes[1].imshow(mask_disp, cmap="gray")
    axes[1].set_title("High-pass mask (shifted)")
    axes[2].imshow(hb, cmap="gray")
    axes[2].set_title(f"High-boost (k={args.k})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    p = out / "high_boost_comparison.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"Saved {p}")
    print("Done.")


if __name__ == "__main__":
    main()
