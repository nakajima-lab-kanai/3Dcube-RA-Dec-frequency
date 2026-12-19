"""2-C 報告用:スキャンパターンと回転するビーム配列の軌跡のイメージ図(仮の値。評価ではない)"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OFF = np.array([[-25, -25], [25, -25], [-25, 25], [25, 25]], float)  # 2x2, 50" spacing (provisional)
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
L, dt = 300.0, 0.1  # half map size ["], sample [s]


def raster(v=50.0, dy=30.0):
    pts, y, d = [], -L, 1
    while y <= L:
        x = np.arange(-L, L + 1e-9, v * dt)[::d]
        pts.append(np.c_[x, np.full_like(x, y)])
        y += dy; d = -d
    return np.vstack(pts)


def lissajous(T=240.0, a=7, b=6):
    t = np.arange(0, T, dt)
    return np.c_[L * np.sin(2 * np.pi * a * t / T + np.pi / 2), L * np.sin(2 * np.pi * b * t / T)]


def daisy(T=240.0, n=7):
    t = np.arange(0, T, dt)
    r = L * np.sin(n / 2 * 2 * np.pi * t / T * 2)
    th = 2 * np.pi * t / T
    return np.c_[r * np.cos(th), r * np.sin(th)]


def beams(c, rate_deg_s):
    th = np.deg2rad(rate_deg_s * dt * np.arange(len(c)))
    cos, sin = np.cos(th)[:, None], np.sin(th)[:, None]
    return [c + np.c_[cos * o[0] - sin * o[1], sin * o[0] + cos * o[1]][:, :] for o in OFF]


cases = [("Raster, no rotation", raster(), 0.0),
         ("Raster + rotation", raster(), 1.0),
         ("Lissajous + rotation", lissajous(), 1.0),
         ("Daisy + rotation", daisy(), 1.0)]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
for ax, (title, c, rate) in zip(axes, cases):
    for b, col in zip(beams(c, rate), COLORS):
        ax.plot(b[:, 0], b[:, 1], lw=0.5, color=col, alpha=0.8)
    ax.plot(c[:, 0], c[:, 1], lw=0.6, color="k", alpha=0.35)
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal"); ax.set_xlim(-360, 360); ax.set_ylim(-360, 360)
    ax.set_xlabel("RA offset (arcsec)")
axes[0].set_ylabel("Dec offset (arcsec)")
fig.suptitle("Illustration only: array centre (grey) and 4 beam tracks (colours); 2x2 array, 50\" spacing, 1 deg/s rotation (provisional values)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "2C_pattern_sketch.png"), dpi=110)
