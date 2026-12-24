# Exp-6 — High-pass (Laplacian) & High-boost Filters

From **IP Lab_PGD 6 — High pass filter and High boost filter** (Nabila Tajrin Bristy).

## Part A — Laplacian (high-pass / edge)

Convolution kernels with **positive** or **negative** center:

| Kernel | Center | Detects |
|--------|--------|---------|
| 4-neighbor + | `+4` | Bright edges on dark |
| 4-neighbor − | `−4` | Dark edges on bright |
| 8-neighbor + | `+8` | Stronger edge response |
| 8-neighbor − | `−8` | Stronger (sign flipped) |

## Part B — High-boost sharpening

1. Blur with Gaussian  
2. `mask = original − blurred` (high-pass residual)  
3. `output = original + k · mask`  

`k = 1` → unsharp masking; `k > 1` → high-boost.

## Run

```bash
cd 07-high-pass-high-boost
pip install -r requirements.txt
python high_pass_high_boost.py
python high_pass_high_boost.py --image data/input.png --k 2.0
```

Outputs under `outputs/`.
