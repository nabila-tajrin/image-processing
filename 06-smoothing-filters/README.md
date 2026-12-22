# Exp-5 — Smoothing Filters

From **IP Lab-Expt No.5 — Smoothing Filters** (Nabila Tajrin Bristy).

## Aim

Apply spatial low-pass filters and compare:

| Filter | OpenCV | Notes |
|--------|--------|--------|
| **Mean (box / averaging)** | `cv2.blur` | Softens noise; also blurs edges |
| **Median** | `cv2.medianBlur` | Better on salt-and-pepper; preserves edges more |

Vary kernel size (3×3, 5×5, 7×7, …) and observe the effect.

## Run

```bash
cd 06-smoothing-filters
pip install -r requirements.txt
python smoothing_filters.py
# optional:
python smoothing_filters.py --image data/input.png --kernels 3,5,7,9 --noise
```

`--noise` adds light salt-and-pepper noise so median vs mean is clearer.

Outputs under `outputs/`.
