# Exp-7 — Edge Detection (Sobel, Prewitt, Roberts)

From **Expt_7_Edge_Detection** (Nabila Tajrin Bristy).

## Operators

| Method | How |
|--------|-----|
| **Sobel** | `cv2.Sobel` Gx, Gy → magnitude |
| **Prewitt** | Custom 3×3 kernels + `filter2D` |
| **Roberts** | 2×2 cross kernels + `scipy.ndimage.convolve` |

Optional: Gaussian noise + Sobel kernel size comparison (3 vs 5).

## Run

```bash
cd 08-edge-detection
pip install -r requirements.txt
python edge_detection.py
python edge_detection.py --image data/input.png --noise
```

Outputs under `outputs/`.
