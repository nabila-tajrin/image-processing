# Exp-3 — Histogram Equalization

Improve contrast on dark / bright / low-contrast grayscale images using **histogram equalization** (`cv2.equalizeHist`).

From assignment notebook **ip_3** (Histogram Equalization).

## What it does

1. Load a grayscale image  
2. Plot the image and its histogram  
3. Equalize with `cv2.equalizeHist`  
4. Plot equalized image + histogram side by side  

## Data

```text
data/
  dark.png      # optional examples
  bright.png
  gray.png
```

Or pass any image path with `--image`.

## Run

```bash
cd 03-histogram-equalization
pip install -r requirements.txt
python histogram_equalization.py --image data/dark.png
# multiple images:
python histogram_equalization.py --image data/dark.png --image data/bright.png
```

Outputs under `outputs/<image_stem>/`.
