# Exp-4 — Gray-level & Bit-plane Slicing

From **IP Lab-Expt No.4 — Gray level Bit Plane Slicing** (Nabila Tajrin Bristy).

## Aims

1. **Gray-level (intensity) slicing** — highlight a chosen intensity band  
2. **Bit-plane slicing** — extract each of the 8 bit planes of an 8-bit image  
3. See how MSB planes carry most visual structure; LSB planes look noisy  

## Run

```bash
cd 05-bit-plane-slicing
pip install -r requirements.txt
python bit_plane_slicing.py
# optional:
python bit_plane_slicing.py --image data/input.png --low 100 --high 150
```

If no image is provided, a synthetic 8-bit test pattern is used.

Outputs under `outputs/`:
- `bit_planes.png` — 8 planes (bit 0 … bit 7)
- `gray_level_slicing.png` — original vs band-highlighted
- `msb_reconstruction.png` — rebuild from top *k* MSB planes
