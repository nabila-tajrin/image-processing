# Exp-8 — Image Compression using DCT

From **IP Expt 8 — Image Compression Using DCT Transform** (Nabila Tajrin Bristy).

## Parts

**Part A — Full-image DCT**
1. Load grayscale image  
2. Scale to \([0,1]\), compute `cv2.dct`  
3. Show original vs log-magnitude DCT spectrum  
4. Reconstruct with `cv2.idct`  
5. Report **MSE** vs original  

**Part B — Block DCT compression (8×8)**
1. Split image into 8×8 blocks  
2. DCT each block  
3. Zero out high-frequency (lower-right) coefficients  
4. Inverse DCT and reassemble  
5. Report MSE of compressed image  

## Data

```bash
# optional: put your image here (e.g. lena.jpg)
mkdir -p data
cp /path/to/your.png data/input.png
```

If `data/input.png` is missing, a synthetic grayscale test image is generated automatically.

## Run

```bash
cd 04-image-compression-dct
pip install -r requirements.txt
python dct_compression.py
python dct_compression.py --image data/input.png --keep 5
```

Outputs under `outputs/`.

> The raw Colab notebook + PDF also remain at the repo root for reference.
