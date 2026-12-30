"""noise_estimator_study.py・weak_line_study.py の結果をまとめる(表と図)"""
import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_modulation_study import C, MK, MUTED, OUT as _O, style

OUT = _O.parent / "noise_estimator_study"
COLS = ("sigma_ratio", "recovery", "recovery_direct", "noise_removed", "ratio_to_psw", "n_iter")


def parse_out():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    return p.parse_args().out


def read(out, pattern):
    rows = []
    for f in sorted(glob.glob(str(out / pattern))):
        with open(f, encoding="utf-8-sig") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def main(out):
    g = defaultdict(dict)
    for r in read(out, "runs_*.csv"):
        key = (float(r["width_mhz"]), r["gain"], int(r["K"]), r["method"], float(r["fwhm_kms"]), float(r["peak_k"]))
        g[key][int(r["seed"])] = [float(r[c]) for c in COLS] + [float(r["model_ch"])]
    head = ["width_mhz", "gain", "K", "method", "fwhm_kms", "peak_k", "n_seed"] + [f"{c}_{s}" for c in COLS for s in ("mean", "std")] + ["false_runs"]
    stat, rows = {}, []
    for k, v in sorted(g.items()):
        a = np.array(list(v.values()))
        m, s = a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])
        stat[k] = (m, s)
        rows.append([*k, len(a), *[round(float(x), 4) for p in zip(m[:6], s[:6]) for x in p],
                     int(np.sum(a[:, 6] > 0)) if k[5] == 0 else ""])
    with open(out / "summary_runs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    print("width gain K method fwhm peak n | sigma | recovery | direct | removed | ratio | n_iter | false")
    for r in rows:
        print(*r[:7], *(f"| {r[7 + 2 * i]:.3f}±{r[8 + 2 * i]:.3f}" for i in range(6)), "|", r[-1])

    imp = "diff_pos_clean_multi"
    ns = sorted({r[6] for r in rows if r[:3] == [1500.0, "none", 3] and r[3] in ("mad", "diff", imp)})
    n_text = "-".join(str(n) for n in sorted({ns[0], ns[-1]})) if ns else "0"
    sets = [("mad", "Before: MAD", 0), ("diff", "Adjacent difference only", 1), (imp, "Improved (difference + detection)", 2)]
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7), sharex=True, constrained_layout=True)
    for j, pk in enumerate((3.0, 0.3, 0.03)):
        for i, (q, yl) in enumerate(((1, "Line recovery (%)"), (4, "T_rms ratio, FMLO / PSW"))):
            ax, sc = axs[i, j], 100 if q == 1 else 1
            for m, lab, c in sets:
                fw = sorted(k[4] for k in stat if k[:4] == (1500.0, "none", 3, m) and k[5] == pk)
                if fw:
                    y = [stat[(1500.0, "none", 3, m, f, pk)] for f in fw]
                    ax.errorbar(fw, [sc * a[q] for a, _ in y], [sc * s[q] for _, s in y], color=C[c], marker=MK[c], ms=6, lw=2, label=lab)
            ax.axhline(100 if q == 1 else 0.5213, color=MUTED, lw=1, ls=":")
            ax.set_ylim(0, 110 if q == 1 else 3.2)
            style(ax, f"Peak {pk:g} K" if i == 0 else "", "Line FWHM (km/s)" if i else "", yl if j == 0 else "")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), ncols=3, frameon=False, loc="outside lower center")
    fig.suptitle("Modulation 1500 MHz, 32 levels, K = 3, 60 s, Tsys 230 K, 0.977 MHz ch; "
                 f"mean and scatter of {n_text} noise realizations "
                 "(dotted: 100% / theory 0.52)", fontsize=10)
    fig.savefig(out / "fig_estimator_recovery.png", dpi=140)
    plt.close(fig)

    t = defaultdict(list)
    for r in read(out, "coef_*.csv"):
        if r["gain"] == "none":
            t[(int(r["K"]), float(r["width_mhz"]), float(r["x"]))].append(float(r["loss"]))
    if not t:
        return
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True, constrained_layout=True)
    for ax, K in zip(axs, (1, 3, 5)):
        for i, w in enumerate((120.0, 500.0, 1000.0, 1500.0)):
            xs = sorted(x for k, ww, x in t if k == K and ww == w and x <= 0.55)
            ax.errorbar(xs, [100 * np.mean(t[(K, w, x)]) for x in xs], [100 * np.std(t[(K, w, x)], ddof=1) for x in xs],
                        color=C[i], marker=MK[i], ms=6, lw=2, label=f"{w:g} MHz")
        xx = np.array([0, 0.3])
        for c, ls in ((1, ":"), (2, "--")):
            ax.plot(xx, 100 * c * xx, color=MUTED, lw=1, ls=ls, label=f"loss = {c} x (line / modulation width)")
        style(ax, f"K = {K}", "Line FWHM / modulation width", "Loss of a weak line (%)" if K == 1 else "")
    fig.legend(*axs[0].get_legend_handles_labels(), ncols=6, frameon=False, fontsize=9, loc="outside lower center")
    fig.savefig(out / "fig_weak_line_loss.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main(parse_out())
