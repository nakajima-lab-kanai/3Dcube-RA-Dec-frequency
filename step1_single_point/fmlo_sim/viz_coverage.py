"""段階 2-C の軌跡だけの評価の図"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle


def _region_outline(ax, size, center=(0.0, 0.0)):
    ax.add_patch(Circle(center, size / 2.0, fill=False, ec="white", lw=0.8, ls="--"))
    ax.add_patch(Rectangle((center[0] - size / 2, center[1] - size / 2), size, size, fill=False, ec="white",
                           lw=0.6, ls=":"))


def plot_trajectories(path, results, first_s=120.0, beam_s=40.0):
    """パターンごとに、配列中心の全軌跡(灰色)・最初の first_s 秒(色)・最初の beam_s 秒の各ビームの軌跡"""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.3), squeeze=False)
    for ax, (label, r) in zip(axes[0], results.items()):
        tr = r["traj"]
        ax.plot(tr.ra_arcsec, tr.dec_arcsec, color="0.8", lw=0.3)
        sel = tr.time_s <= first_s
        ax.scatter(tr.ra_arcsec[sel], tr.dec_arcsec[sel], c=tr.time_s[sel], s=1.5, cmap="viridis")
        selb = tr.time_s <= beam_s
        for b in range(r["ra"].shape[0]):
            ax.plot(r["ra"][b, selb], r["dec"][b, selb], lw=0.8, color=f"C{b % 10}")
        ax.set_aspect("equal")
        ax.invert_xaxis()
        m = r["metrics"]
        ax.set_title(f"{label}\nelapsed {m['elapsed_s']:.0f} s, recorded {m['recorded_s']:.0f} s", fontsize=9)
        ax.set_xlabel("Relative RA (arcsec)")
        ax.set_ylabel("Relative Dec (arcsec)")
    fig.suptitle(f"Array-center paths (gray: all, colored: first {first_s:.0f} s) and beam tracks "
                 f"(first {beam_s:.0f} s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_map_grid(path, results, rows, cols, key, region_size, title, vmax=2.0, zoom=None, cmap="magma"):
    """results[(row, col)] の maps[key] を、評価領域(円)の平均で割って並べる。zoom を与えると中心 ±zoom だけ表示"""
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols) + 1.6, 2.6 * len(rows) + 0.6),
                             squeeze=False, constrained_layout=True)
    im = None
    for i, rw in enumerate(rows):
        for j, cl in enumerate(cols):
            ax = axes[i, j]
            r = results.get((rw, cl))
            if r is None:
                ax.axis("off")
                continue
            mp = r["maps"]
            g = mp["fine"] if key.endswith("_fine") else mp["grid"]
            data = mp[key]
            rr, dd = np.meshgrid(g.ra_arcsec, g.dec_arcsec, indexing="ij")
            disk = np.hypot(rr, dd) <= region_size / 2.0
            norm = data / np.mean(data[disk]) if np.mean(data[disk]) > 0 else data
            ext = [g.ra_arcsec[0], g.ra_arcsec[-1], g.dec_arcsec[0], g.dec_arcsec[-1]]
            im = ax.imshow(norm.T, origin="lower", extent=ext, vmin=0, vmax=vmax, cmap=cmap, aspect="equal")
            if zoom is None:
                _region_outline(ax, region_size)
            else:
                ax.set_xlim(zoom, -zoom)
                ax.set_ylim(-zoom, zoom)
            if zoom is None:
                ax.set_xlim(ext[1], ext[0])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(cl, fontsize=9)
            if j == 0:
                ax.set_ylabel(rw, fontsize=9)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label="relative to mean in the evaluation disk")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 指標(列)の表示名と、良い向き(+1 = 大きいほど良い、-1 = 小さいほど良い)
METRIC_COLUMNS = [
    ("efficiency", "efficiency", +1),
    ("teff_mean_s", "t_eff mean [s]", +1),
    ("teff_cv", "t_eff CV", -1),
    ("teff_fine_cv", "t_eff CV (beam scale)", -1),
    ("teff_min_over_mean", "t_eff min/mean", +1),
    ("beam_cv_mean", "beam CV", -1),
    ("direction_entropy_mean", "direction entropy", +1),
    ("fm_cv_mean", "FM-level CV", -1),
    ("visits_mean", "visits", +1),
]


ABSOLUTE_COLOR = {"frac_over_accel": 0.05}   # この値以上で真っ赤


def plot_metric_table(path, rows, region):
    """各条件(行)× 指標(列)の表。色は列ごとの順位(緑 = 良い、赤 = 悪い)"""
    labels = [r["label"] for r in rows]
    cols = METRIC_COLUMNS + [("frac_over_accel", "time over accel limit", -1)]
    vals = np.array([[r["regions"][region][k] if k in r["regions"][region] else r[k] for k, _, _ in cols]
                     for r in rows], dtype=float)
    score = np.zeros_like(vals)
    for j, (key, _, sgn) in enumerate(cols):
        if key in ABSOLUTE_COLOR:          # 順位ではなく絶対値で色をつける列(0 = 緑、上限以上 = 赤)
            score[:, j] = 1.0 - np.clip(vals[:, j] / ABSOLUTE_COLOR[key], 0.0, 1.0)
            continue
        v = vals[:, j] * sgn
        finite = np.isfinite(v)
        if finite.sum() > 1 and np.ptp(v[finite]) > 0:
            score[finite, j] = (v[finite] - v[finite].min()) / np.ptp(v[finite])
        else:
            score[:, j] = 0.5
    fig, ax = plt.subplots(figsize=(1.25 * len(cols) + 3, 0.32 * len(rows) + 1.6))
    ax.imshow(score, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{vals[i, j]:.3g}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[1] for c in cols], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(f"Trajectory-only metrics ({region} region; color = rank within each column, green = better)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
