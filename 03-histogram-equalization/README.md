# Exp-3 — Histogram Equalization

Improve contrast on dark / bright / low-contrast grayscale images using **histogram equalization** (`cv2.equalizeHist`).

From assignment notebook **ip_3** (Histogram Equalization).

## Sample images

Use the lab photos in `data/`:

- `bird-dark.jpeg`
- `bird-img.jpeg`
- `dollar.jpg`

See [`data/README.md`](data/README.md) for copy instructions.

## Run

```bash
cd 03-histogram-equalization
pip install -r requirements.txt

# after placing images in data/
python histogram_equalization.py

# or pass paths directly
python histogram_equalization.py --image data/bird-dark.jpeg --image data/dollar.jpg
```

Outputs under `outputs/<image_stem>/`.
