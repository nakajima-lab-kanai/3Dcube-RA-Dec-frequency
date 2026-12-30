"""弱い線の減少率 = a + c × (線幅 ÷ 変調幅) の a と c を、K と変調幅ごとに求める(weak_line_study.py coef の結果から)

c は乱数ごとに直線を当てはめ、その平均とばらつき(標準偏差)を出す。直線からのずれが大きい x > x_max は使わない。
"""
import csv
from collections import defaultdict

import numpy as np

from plot_noise_estimator_study import parse_out, read

X_MAX = 0.3


def main(out):
    d = defaultdict(list)
    for r in read(out, "coef_*.csv"):
        if r["gain"] == "none" and float(r["x"]) <= X_MAX:
            d[(int(r["K"]), float(r["width_mhz"]), int(r["seed"]))].append((float(r["x"]), float(r["loss"])))
    fits = defaultdict(list)
    for (k, w, _), v in d.items():
        x, y = np.array(v).T
        c, a = np.polyfit(x, y, 1)
        fits[(k, w)].append((a, c, np.abs(y - a - c * x).max(), len(x)))
    with open(out / "fit_weak_line_loss.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["K", "width_mhz", "n_seed", "n_point", "a_mean", "a_std", "c_mean", "c_std", "max_residual"])
        for (k, width), v in sorted(fits.items()):
            v = np.array(v)
            row = [k, width, len(v), int(v[0, 3]), *(round(float(z), 4) for z in (
                v[:, 0].mean(), v[:, 0].std(ddof=1), v[:, 1].mean(), v[:, 1].std(ddof=1), v[:, 2].max()))]
            w.writerow(row)
            print(*row)


if __name__ == "__main__":
    main(parse_out())
