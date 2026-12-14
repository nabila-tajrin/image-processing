"""
IP1 — Sampling below, at, and above the Nyquist rate.

Continuous signal: x(t) = A * sin(2 * pi * f * t)
  A = 1, f = 13 Hz
Sampling rates: 15 Hz (aliasing), 26 Hz (Nyquist), 91 Hz (above Nyquist)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Parameters (from IP1.ipynb)
A = 1.0
f = 13.0  # continuous signal frequency (Hz)
fs1 = 15.0  # below Nyquist
fs2 = 26.0  # at Nyquist (2 * f)
fs3 = 91.0  # above Nyquist

t = np.linspace(0, 1, 1000)  # continuous time
x_t = A * np.sin(2 * np.pi * f * t)

n1 = np.arange(0, 1, 1 / fs1)
n2 = np.arange(0, 1, 1 / fs2)
n3 = np.arange(0, 1, 1 / fs3)

x_n1 = A * np.sin(2 * np.pi * f * n1)
x_n2 = A * np.sin(2 * np.pi * f * n2)
x_n3 = A * np.sin(2 * np.pi * f * n3)


def main() -> None:
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(15, 8))

    axes[0].plot(t, x_t, label="Continuous-time signal")
    axes[0].stem(
        n1, x_n1, linefmt="r-", markerfmt="ro", basefmt=" ", label=f"Sampled (fs = {fs1:g} Hz)"
    )
    axes[0].set_title("Sampling below Nyquist rate (Aliasing)")
    axes[0].legend(loc="upper right")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(t, x_t, label="Continuous-time signal")
    axes[1].stem(
        n2, x_n2, linefmt="g-", markerfmt="go", basefmt=" ", label=f"Sampled (fs = {fs2:g} Hz)"
    )
    axes[1].set_title("Sampling at Nyquist rate")
    axes[1].legend(loc="upper right")
    axes[1].set_ylabel("Amplitude")

    axes[2].plot(t, x_t, label="Continuous-time signal")
    axes[2].stem(
        n3, x_n3, linefmt="b-", markerfmt="bo", basefmt=" ", label=f"Sampled (fs = {fs3:g} Hz)"
    )
    axes[2].set_title("Sampling above Nyquist rate")
    axes[2].legend(loc="upper right")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Amplitude")

    fig.tight_layout()
    path = out / "sampling_nyquist.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Saved {path}")
    print(f"Signal frequency f = {f} Hz → Nyquist rate = {2 * f} Hz")


if __name__ == "__main__":
    main()
