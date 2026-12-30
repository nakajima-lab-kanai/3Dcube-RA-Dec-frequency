"""雑音の見積もり方・検出の方法ごとに、見積もりの正しさ・輝線の復元率・T_rms の比・偽の輝線を比べる(1 点観測)

  sigma_ratio      : 見積もった雑音 ÷ 真の雑音。真の雑音 = 同じ熱雑音だけのスペクトルの標準偏差(同じ PCA の後ではない)
  recovery         : 同じ乱数の「輝線あり − 輝線なし」の、半値幅の内側の強度 ÷ 正解
  recovery_direct  : 差を取らず、1 回の観測から測った値(実際の観測と同じ。雑音のゆらぎを含む)
  noise_removed、ratio_to_psw : modulation_study.py と同じ
  model_ch、false_flux : 輝線なし(peak = 0)で、輝線モデルに残ったチャンネル数と、その合計 [K km/s]
"""
import argparse
import csv
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modulation_study import IDEAL_RATIO, ROOT, Setup  # noqa: E402
from fmlo_sim import line_detection, modulation, noise, removal  # noqa: E402
from fmlo_sim.config import FmGainConfig  # noqa: E402
from fmlo_sim.pipeline import point_model_fn  # noqa: E402

MULTI = (1, 4, 16, 64)
# 名前:見積もり方(mad / diff / masked)+ _pos(正の信号だけ)+ _clean(明るい部分から順にモデルへ入れる。
# 閾値の下限 = ピーク × 0.5、反復ごとに 0.7 倍)+ _multi(チャンネルをまとめた検出も使う)
METHODS = {f"{e}{p}{c}{m}": (e, MULTI if m else (1,), bool(p), 0.5 if c else 0.0) for e in ("mad", "diff", "masked")
           for p in ("", "_pos") for c in ("", "_clean") for m in ("", "_multi")}
GAINS = {"none": None, "lo": dict(if_coupling=0.0), "rf": dict(if_coupling=1.0),
         "lo_small": dict(if_coupling=0.0, amplitude_frac=0.005), "rf_small": dict(if_coupling=1.0, amplitude_frac=0.005)}


def run(st, tod, k, method, tol, max_iter):
    est, widths, pos, frac = METHODS[method]
    r, g = st.cfg.removal, st.grid
    fn = point_model_fn(st.shifts, g.start0, g.n_wide, g.n_channels, st.n_time, r.cutoff_sigma, est, widths, pos, frac)
    res = removal.iterative_pca([tod], k, r.mean_mode, fn, max_iter, tol)
    spec = st.demod(res.cleaned[0])
    model = line_detection.line_model(spec, st.hits, st.n_time, r.cutoff_sigma, est, widths, pos)[0]
    return spec, line_detection.estimate_sigma0(spec, st.hits, st.n_time, est), model, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=float, nargs="+", default=[1000.0, 1500.0])
    p.add_argument("--levels", type=int, default=32)
    p.add_argument("--k", type=int, nargs="+", default=[3])
    p.add_argument("--fwhm", type=float, nargs="*", default=[50.0, 300.0, 500.0])
    p.add_argument("--peaks", type=float, nargs="*", default=[3.0, 0.3, 0.03])
    p.add_argument("--methods", nargs="+", default=["mad", "diff_pos_multi"], choices=list(METHODS))
    p.add_argument("--gain", nargs="+", default=["none"], choices=list(GAINS))
    p.add_argument("--tol", type=float, default=0.05)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "noise_estimator_study")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    for width in a.widths:
        st = Setup(width, a.levels, 2048, 2000.0 / 2048)
        full = st.hits == st.n_time
        dv = abs(float(np.mean(np.diff(st.v))))
        for seed in range(a.seed0, a.seed0 + a.seeds):
            clean = st.noise_tod(seed)
            true_sigma = float(np.std(st.demod(st.noise_tod(seed, "white"))[full]))
            for gname in a.gain:
                def observe(sig):
                    x = clean + sig
                    if GAINS[gname] is None:
                        return x
                    return x + noise.fm_gain_tod(FmGainConfig(enabled=True, **GAINS[gname]), st.grid, st.shifts, x)
                for k in a.k:
                    for m in a.methods:
                        base, s0, model, res = run(st, observe(0.0), k, m, a.tol, a.max_iter)
                        common = {"width_mhz": width, "levels": st.n_level, "K": k, "gain": gname, "method": m, "seed": seed,
                                  "tol": a.tol}
                        rel = st.rms(base, st.use) / st.ideal
                        rows.append({**common, "fwhm_kms": 0, "peak_k": 0, "sigma_ratio": s0 / true_sigma, "recovery": np.nan,
                                     "recovery_direct": np.nan, "noise_removed": 1 - rel, "ratio_to_psw": rel * IDEAL_RATIO,
                                     "n_iter": res.n_iter, "model_ch": int((model != 0).sum()),
                                     "false_flux": float(model.sum() * dv)})
                        for fwhm in a.fwhm:
                            shape = np.exp(-4 * np.log(2) * (st.v / fwhm) ** 2)
                            free, inner = st.use & (np.abs(st.v) > 2 * fwhm), np.abs(st.v) < 0.5 * fwhm
                            sig = modulation.modulate(shape, st.shifts, st.grid.start0, st.grid.n_channels)
                            for peak in a.peaks:
                                out, s0, model, res = run(st, observe(peak * sig), k, m, a.tol, a.max_iter)
                                truth = peak * shape[inner].sum()
                                rel = st.rms(out, free) / st.ideal
                                rows.append({**common, "fwhm_kms": fwhm, "peak_k": peak, "sigma_ratio": s0 / true_sigma,
                                             "recovery": st.flatten(out - base, free)[inner].sum() / truth,
                                             "recovery_direct": st.flatten(out, free)[inner].sum() / truth,
                                             "noise_removed": 1 - rel, "ratio_to_psw": rel * IDEAL_RATIO,
                                             "n_iter": res.n_iter, "model_ch": int((model != 0).sum()), "false_flux": np.nan})
    path = a.out / f"runs{a.tag}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows([{q: round(float(x), 5) if isinstance(x, (float, np.floating)) else x for q, x in r.items()} for r in rows])
    print(path.name, len(rows), "rows", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
