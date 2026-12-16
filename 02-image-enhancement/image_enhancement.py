"""
IP_2 / Exp-2 — Image enhancement techniques on an 8-bit grayscale image.

Techniques: negative, brightness, threshold, gamma (power-law), log, inverse log.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def negative(img: np.ndarray) -> np.ndarray:
    return (255 - img).astype(np.uint8)


def brightness(img: np.ndarray, delta: int) -> np.ndarray:
    return cv2.add(img, delta)


def threshold_binary(img: np.ndarray, thresh: int = 128) -> np.ndarray:
    _, out = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)
    return out


def gamma_transform(img: np.ndarray, gamma: float) -> np.ndarray:
    """Power-law: output = 255 * (I/255)^gamma"""
    norm = img.astype(np.float32) / 255.0
    out = np.power(norm, gamma) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def log_transform(img: np.ndarray) -> np.ndarray:
    c = 255.0 / np.log(1 + 255)
    out = c * np.log1p(img.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


def inverse_log_transform(img: np.ndarray) -> np.ndarray:
    """Inverse of the log curve used above (exp form)."""
    c = 255.0 / np.log(1 + 255)
    # y = exp(r / c) - 1  mapped over 0..255 domain of r
    out = np.expm1(img.astype(np.float32) / c)
    # scale to 0..255 for display
    out = out / out.max() * 255.0 if out.max() > 0 else out
    return np.clip(out, 0, 255).astype(np.uint8)


def save_side_by_side(
    original: np.ndarray,
    results: list[tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    n = 1 + len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.5))
    if n == 1:
        axes = [axes]
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")
    for ax, (title, im) in zip(axes[1:], results):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_transfer_curves(out_path: Path) -> None:
    r = np.arange(0, 256, dtype=np.float32)
    c = 255.0 / np.log(1 + 255)
    y_log = c * np.log1p(r)
    y_inv = np.expm1(r / c)
    y_inv = y_inv / y_inv.max() * 255.0

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(r, y_log, label="Log", color="m")
    ax.plot(r, y_inv, label="Inverse log (scaled)", color="r")
    for g in (0.4, 1.0, 2.2):
        ax.plot(r, 255 * (r / 255) ** g, label=f"Gamma={g}", alpha=0.8)
    ax.set_xlabel("Input intensity r")
    ax.set_ylabel("Output s")
    ax.set_title("Point-operation transfer curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Image enhancement (IP Exp-2)")
    parser.add_argument(
        "--image",
        type=str,
        default="data/input.png",
        help="Path to 8-bit grayscale (or color) image",
    )
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--threshold", type=int, default=128)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = load_gray(Path(args.image))
    print(f"Loaded {args.image}  shape={img.shape}  dtype={img.dtype}")

    neg = negative(img)
    bright = brightness(img, 50)
    dark = brightness(img, -50)
    thresh = threshold_binary(img, args.threshold)
    g_low = gamma_transform(img, 0.4)
    g_high = gamma_transform(img, 2.2)
    log_img = log_transform(img)
    inv_log = inverse_log_transform(img)

    # Save individual results
    for name, arr in [
        ("01_original", img),
        ("02_negative", neg),
        ("03_brighter", bright),
        ("04_darker", dark),
        ("05_threshold", thresh),
        ("06_gamma_0.4", g_low),
        ("07_gamma_2.2", g_high),
        ("08_log", log_img),
        ("09_inverse_log", inv_log),
    ]:
        path = out / f"{name}.png"
        cv2.imwrite(str(path), arr)
        print(f"Saved {path}")

    save_side_by_side(
        img,
        [
            ("Negative", neg),
            ("Brighter +50", bright),
            ("Darker -50", dark),
            ("Threshold", thresh),
        ],
        out / "panel_basic.png",
    )
    save_side_by_side(
        img,
        [
            ("Gamma 0.4", g_low),
            ("Gamma 2.2", g_high),
            ("Log", log_img),
            ("Inverse log", inv_log),
        ],
        out / "panel_nonlinear.png",
    )
    plot_transfer_curves(out / "transfer_curves.png")
    print("Done.")


if __name__ == "__main__":
    main()
