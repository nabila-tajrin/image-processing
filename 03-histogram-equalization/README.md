# Exp-3 — Histogram Equalization

Improve contrast on dark / bright / low-contrast grayscale images using **histogram equalization** (`cv2.equalizeHist`).

From assignment notebook **ip_3** (Histogram Equalization).

## What it does

1. Load a grayscale image  
2. Plot the image and its histogram  
3. Equalize with `cv2.equalizeHist`  
4. Plot equalized image + histogram side by side  

## Sample images (included)

On first run the script writes these into `data/`:

| File | Description |
|------|-------------|
| `bird-dark.jpeg` | Darker bird on a rock / reflection |
| `bird-img.jpeg` | Seagull in flight |
| `dollar.jpg` | US dollar note (fine texture) |

These are the lab sample photos (`bird-dark`, `bird-img`, `dollar`) shipped as compressed payloads and extracted automatically.

## Run

```bash
cd 03-histogram-equalization
pip install -r requirements.txt

# all three sample images
python histogram_equalization.py

# one image
python histogram_equalization.py --image data/bird-dark.jpeg
```

Outputs under `outputs/<image_stem>/` (panel + original/equalized PNGs).
