# Sampling and the Nyquist Rate (IP1)

Demonstrate **aliasing** when a continuous sine wave is sampled:

| Case | Sampling rate | Meaning |
|------|---------------|---------|
| Below Nyquist | `fs = 15 Hz` | Aliasing |
| At Nyquist | `fs = 26 Hz` | `2 × f` for `f = 13 Hz` |
| Above Nyquist | `fs = 91 Hz` | Proper reconstruction possible |

Signal: `x(t) = A · sin(2π f t)` with `A = 1`, `f = 13 Hz`.

## Run

```bash
cd 01-sampling-nyquist
pip install -r requirements.txt
python sampling_nyquist.py
```

Plot saved to `outputs/sampling_nyquist.png`.
