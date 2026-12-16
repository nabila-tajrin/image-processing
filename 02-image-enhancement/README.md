# Exp-2 — Image Enhancement Techniques

Read an 8-bit grayscale image and apply common point operations:

| Technique | Operation |
|-----------|-----------|
| Negative | `255 - I` |
| Brightness | `cv2.add(I, ±delta)` |
| Threshold | Binary threshold |
| Power-law (gamma) | `c · I^γ` |
| Log | `c · log(1 + I)` |
| Inverse log | exponential map |

From assignment notebook **IP_2** (Image Enhancement Techniques).

## Data

Place a grayscale image at:

```text
data/input.png   # or .jpg
```

Or pass any path with `--image`.

## Run

```bash
cd 02-image-enhancement
pip install -r requirements.txt
python image_enhancement.py --image data/input.png
```

Results are saved under `outputs/`.
