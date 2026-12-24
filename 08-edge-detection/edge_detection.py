"""
IP Exp-7 — Edge detection: Sobel, Prewitt, Roberts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
ROBERTS_X = np.array([[1, 0], [0, -1]], dtype=np.float32)
ROBERTS_Y = np.array([[0, 1], [-1, 0]], dtype=np.float32)


def make_synthetic(h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w), dtype=np.float32)
    img[40:120, 40:120] = 200
    img[140:220, 140:220] = 160
    img += 30 * (xx / w)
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


def add_gaussian_noise(img: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def sobel_edges(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=ksize)
    return cv2.magnitude(gx, gy)


def prewitt_edges(img: np.ndarray) -> np.ndarray:
    gx = cv2.filter2D(img.astype(np.float32), cv2.CV_64F, PREWITT_X)
    gy = cv2.filter2D(img.astype(np.float32), cv2.CV_64F, PREWITT_Y)
    return cv2.magnitude(gx, gy)


def roberts_edges(img: np.ndarray) -> np.ndarray:
    gx = ndimage.convolve(img.astype(np.float64), ROBERTS_X)
    gy = ndimage.convolve(img.astype(np.float64), ROBERTS_Y)
    return np.hypot(gx, gy)


def to_u8(mag: np.ndarray) -> np.ndarray:
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="IP Exp-7 edge detection")
    parser.add_argument("--image", type=str, default="data/input.png")
    parser.add_argument("--noise", action="store_true", help="Add Gaussian noise")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = load_gray(Path(args.image))
    if args.noise:
        img = add_gaussian_noise(img)
        print("Added Gaussian noise")

    sobel = sobel_edges(img, 3)
    prewitt = prewitt_edges(img)
    roberts = roberts_edges(img)
    sobel5 = sobel_edges(img, 5)

    for name, arr in [
        ("sobel_3x3", sobel),
        ("prewitt", prewitt),
        ("roberts", roberts),
        ("sobel_5x5", sobel5),
    ]:
        cv2.imwrite(str(out / f"{name}.png"), to_u8(arr))

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Original")
    axes[0, 1].imshow(to_u8(sobel), cmap="gray")
    axes[0, 1].set_title("Sobel")
    axes[1, 0].imshow(to_u8(prewitt), cmap="gray")
    axes[1, 0].set_title("Prewitt")
    axes[1, 1].imshow(to_u8(roberts), cmap="gray")
    axes[1, 1].set_title("Roberts")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Edge detection comparison")
    fig.tight_layout()
    p = out / "edge_comparison.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"Saved {p}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(to_u8(sobel), cmap="gray")
    axes[0].set_title("Sobel 3×3")
    axes[1].imshow(to_u8(sobel5), cmap="gray")
    axes[1].set_title("Sobel 5×5")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    p = out / "sobel_kernel_sizes.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"Saved {p}")
    print("Done.")


if __name__ == "__main__":
    main()
