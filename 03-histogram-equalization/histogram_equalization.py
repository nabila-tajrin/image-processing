"""
ip_3 / Exp-3 — Histogram equalization on grayscale images.

Place sample images in data/ (bird-dark.jpeg, bird-img.jpeg, dollar.jpg)
or pass paths with --image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent

DEFAULT_SAMPLES = [
    "bird-dark.jpeg",
    "bird-img.jpeg",
    "dollar.jpg",
]


def resolve_default_images(data_dir: Path) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    found: list[Path] = []
    missing: list[str] = []
    for name in DEFAULT_SAMPLES:
        path = data_dir / name
        if path.exists():
            found.append(path)
        else:
            missing.append(name)
    if missing:
        print(
            "Missing sample image(s) in data/: "
            + ", ".join(missing)
            + "\nCopy bird-dark.jpeg, bird-img.jpeg, dollar.jpg into data/ "
            "or pass --image <path>."
        )
    if not found and missing:
        raise SystemExit(
            "No sample images found. Add files under data/ or use --image."
        )
    return found


def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def calc_hist(img: np.ndarray) -> np.ndarray:
    return cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()


def equalize_and_plot(img: np.ndarray, name: str, out_dir: Path) -> np.ndarray:
    out_dir.mkdir(parents=True, exist_ok=True)
    eq = cv2.equalizeHist(img)
    hist_o = calc_hist(img)
    hist_e = calc_hist(eq)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(eq, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Equalized")
    axes[0, 1].axis("off")
    axes[1, 0].plot(hist_o, color="steelblue")
    axes[1, 0].set_title("Original histogram")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].set_xlabel("Intensity")
    axes[1, 0].set_ylabel("Count")
    axes[1, 1].plot(hist_e, color="darkorange")
    axes[1, 1].set_title("Equalized histogram")
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].set_xlabel("Intensity")
    axes[1, 1].set_ylabel("Count")
    fig.suptitle(name)
    fig.tight_layout()
    panel_path = out_dir / "panel.png"
    fig.savefig(panel_path, dpi=130)
    plt.close(fig)
    print(f"Saved {panel_path}")
    cv2.imwrite(str(out_dir / "original.png"), img)
    cv2.imwrite(str(out_dir / "equalized.png"), eq)
    return eq


def main() -> None:
    parser = argparse.ArgumentParser(description="Histogram equalization (IP Exp-3)")
    parser.add_argument("--image", action="append", dest="images", help="Image path(s)")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    if args.images:
        paths = [Path(p) for p in args.images]
    else:
        paths = resolve_default_images(ROOT / "data")

    root_out = Path(args.output_dir)
    for path in paths:
        img = load_gray(path)
        print(f"Loaded {path}  shape={img.shape}")
        equalize_and_plot(img, path.name, root_out / path.stem)
    print("Done.")


if __name__ == "__main__":
    main()
