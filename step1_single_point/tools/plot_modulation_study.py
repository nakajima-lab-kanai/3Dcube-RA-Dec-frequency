"""modulation_study.py の CSV をまとめて、表(標準出力・CSV)と図を作る"""
import csv
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "modulation_study"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MK = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
KEYS = ("recovery", "noise_removed", "ratio_to_psw", "n_iter")


def load(pattern):
    rows = []
    for f in sorted(glob.glob(str(OUT / pattern))):
        with open(f, encoding="utf-8-sig") as fh:
            rows += [{k: v if k == "noise" else float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    return rows


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append([r[q] for q in KEYS])
    return {k: (np.mean(v, 0), np.ptp(v, axis=0), len(v)) for k, v in g.items()}


def style(ax, title, xl, yl):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("\n" + name)
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(f"{x:.3f}" if isinstance(x, float) and not float(x).is_integer() else f"{x:g}"
                         if isinstance(x, (int, float)) else str(x) for x in r))


def fig1(rows):
    names = {"white": "White noise only", "white_offset": "White noise + constant sky (50 K)", "full": "All noise"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    for ax, (kind, t) in zip(axs, names.items()):
        for i, lv in enumerate((4, 8, 16, 32)):
            rr = sorted((r for r in rows if r["noise"] == kind and r["levels"] == lv), key=lambda r: r["K"])
            ax.errorbar([r["K"] for r in rr], [100 * r["noise_removed"] for r in rr],
                        [100 * r["noise_removed_err"] for r in rr], color=C[i], marker=MK[i], ms=6, lw=2, label=f"{lv} levels")
            if kind == "white_offset":
                ax.axhline(100 * rr[0]["pred_time_mean_noise_removed"], color=C[i], lw=1, ls=":")
        style(ax, t, "Number of removed components K", "Thermal noise removed from T_rms (%)" if kind == "white" else "")
        ax.set_xticks(range(1, 6))
    axs[0].legend(fontsize=9, frameon=False)
    fig.suptitle("No source, modulation width 120 MHz, 60 s, Tsys 230 K, 0.977 MHz channels "
                 "(dotted: prediction if PCA removes the time mean)", fontsize=10.5)
    fig.savefig(OUT / "fig_study1_noise_removed.png", dpi=140)
    plt.close(fig)


def fig2(g, ks, peaks):
    fig, axs = plt.subplots(len(peaks), len(ks), figsize=(4.3 * len(ks), 3.7 * len(peaks)), sharey=True, squeeze=False,
                            constrained_layout=True)
    for i, pk in enumerate(peaks):
        for j, k in enumerate(ks):
            ax = axs[i, j]
            for m, lv in enumerate((4, 8, 16, 32)):
                w = sorted(x[0] for x in g if x[1:] == (lv, k, pk))
                ax.plot(w, [100 * g[(x, lv, k, pk)][0][0] for x in w], color=C[m], marker=MK[m], ms=6, lw=2, label=f"{lv} levels")
            ax.axhline(100, color=MUTED, lw=1, ls=":")
            ax.set_xscale("log")
            ax.set_xticks([120, 250, 500, 1000], ["120", "250", "500", "1000"])
            ax.minorticks_off()
            style(ax, f"{'Bright' if pk > 1 else 'Weak'} line, peak {pk:g} K, K = {k:g}", "Total modulation width (MHz)",
                  "Line recovery (%)" if j == 0 else "")
    axs[0, 0].legend(fontsize=9, frameon=False)
    fig.suptitle("Line FWHM 50 km/s (25 MHz), 60 s, Tsys 230 K, 0.977 MHz channels, 2048 ch", fontsize=10.5)
    fig.savefig(OUT / "fig_study2_width_levels.png", dpi=140)
    plt.close(fig)


def fig3(g, ks, peaks, mods):
    fig, axs = plt.subplots(len(ks), len(peaks), figsize=(4.3 * len(peaks), 3.7 * len(ks)), sharey=True, squeeze=False,
                            constrained_layout=True)
    for i, k in enumerate(ks):
        for j, pk in enumerate(peaks):
            ax = axs[i, j]
            for m, (w, lv) in enumerate(mods):
                fw = sorted(x[3] for x in g if (x[0], x[1], x[2], x[4]) == (w, lv, k, pk))
                ax.plot(fw, [100 * g[(w, lv, k, f, pk)][0][0] for f in fw], color=C[m], marker=MK[m], ms=6, lw=2,
                        label=f"{w:g} MHz, {lv:g} levels")
            ax.axhline(100, color=MUTED, lw=1, ls=":")
            style(ax, f"Peak {pk:g} K, K = {k:g}", "Line FWHM (km/s)", "Line recovery (%)" if j == 0 else "")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=9, frameon=False, ncols=4, loc="outside lower center",
               title="Total modulation width, number of levels", title_fontsize=9)
    fig.suptitle("Line recovery vs line width: 60 s, Tsys 230 K, 0.977 MHz channels, 2048 ch", fontsize=10.5)
    fig.savefig(OUT / "fig_study3_line_width.png", dpi=140)
    plt.close(fig)


def main():
    r1 = load("study1_*.csv")
    write("summary_study1.csv", ["noise", "levels", "K", "noise_removed", "weak_line_recovery", "ratio_to_psw"],
          [[r["noise"], r["levels"], r["K"], r["noise_removed"], r["weak_line_recovery"], r["ratio_to_psw"]] for r in r1])
    fig1(r1)
    r2 = load("study2_w*.csv")
    if r2:
        g = group(r2, ("width_mhz", "levels", "K", "peak_k"))
        write("summary_study2.csv", ["width_mhz", "levels", "K", "peak_k", *KEYS, "recovery_range", "n_seed"],
              [[*k, *map(float, m), float(s[0]), n] for k, (m, s, n) in sorted(g.items())])
        fig2(g, sorted({x[2] for x in g}), sorted({x[3] for x in g}, reverse=True))
    r3 = load("study3_w*.csv")
    if r3:
        g = group(r3, ("width_mhz", "levels", "K", "fwhm_kms", "peak_k"))
        write("summary_study3.csv", ["width_mhz", "levels", "K", "fwhm_kms", "peak_k", *KEYS, "recovery_range", "n_seed"],
              [[*k, *map(float, m), float(s[0]), n] for k, (m, s, n) in sorted(g.items())])
        fig3(g, sorted({x[2] for x in g}), sorted({x[4] for x in g}, reverse=True), sorted({x[:2] for x in g}))


if __name__ == "__main__":
    main()
