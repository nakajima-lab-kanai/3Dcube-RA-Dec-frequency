"""輝線なしのデータでの偽の検出(false)と、検出されない弱い線の減り方の係数(coef)

false : 雑音だけのデータを 1 回 PCA し、各方法で輝線モデルに入るチャンネルを数える(1 回目に 1 つも検出しなければ反復は
        そこで終わるので、これが最終の結果と同じ)
coef  : 弱い線の応答(1 次の摂動。modulation_study.study1 と同じ式)から、減少率 = 1 − 復元率 を K = 1〜5 で求める
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modulation_study import ROOT, Setup  # noqa: E402
from noise_estimator_study import GAINS, METHODS  # noqa: E402
from fmlo_sim import line_detection, modulation, noise  # noqa: E402
from fmlo_sim.config import FmGainConfig  # noqa: E402


def svd_of(st, seed, gain):
    x = st.noise_tod(seed)
    if GAINS[gain] is not None:
        x = x + noise.fm_gain_tod(FmGainConfig(enabled=True, **GAINS[gain]), st.grid, st.shifts, x)
    return x, np.linalg.svd(x, full_matrices=False)


def false_rows(st, width, seeds, ks, gain):
    rows, full = [], st.hits == st.n_time
    for seed in seeds:
        x, (u, s, vt) = svd_of(st, seed, gain)
        true = float(np.std(st.demod(st.noise_tod(seed, "white"))[full]))
        for k in ks:
            spec = st.demod(x - (u[:, :k] * s[:k]) @ vt[:k])
            for m, (est, widths, pos, _) in METHODS.items():
                if "_clean" in m:                       # 雑音だけのときは閾値の下限が高くなるだけなので省く
                    continue
                model, s0 = line_detection.line_model(spec, st.hits, st.n_time, 5.0, est, widths, pos)
                rows.append({"width_mhz": width, "K": k, "gain": gain, "method": m, "seed": seed,
                             "sigma_ratio": s0 / true, "false_ch": int((model != 0).sum())})
    return rows


def coef_rows(st, width, seeds, ks, gain, fwhms):
    rows = []
    for seed in seeds:
        _, (u, s, vt) = svd_of(st, seed, gain)
        for fwhm in fwhms:
            shape = np.exp(-4 * np.log(2) * (st.v / fwhm) ** 2)
            free, inner = st.use & (np.abs(st.v) > 2 * fwhm), np.abs(st.v) < 0.5 * fwhm
            line = modulation.modulate(shape, st.shifts, st.grid.start0, st.grid.n_channels)
            for k in ks:
                uk, vk = u[:, :k], vt[:k]
                d = line - uk @ (uk.T @ line)
                d = d - (d @ vk.T) @ vk
                rec = st.flatten(st.demod(d), free)[inner].sum() / shape[inner].sum()
                rows.append({"width_mhz": width, "levels": st.n_level, "K": k, "gain": gain, "seed": seed, "fwhm_kms": fwhm,
                             "x": fwhm * 150e3 / 299792.458 / width, "loss": 1 - rec})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["false", "coef"])
    p.add_argument("--widths", type=float, nargs="+", required=True)
    p.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--levels", type=int, default=32)
    p.add_argument("--fwhm", type=float, nargs="+", default=[25.0, 50.0, 100.0, 200.0, 300.0, 500.0])
    p.add_argument("--gain", default="none", choices=list(GAINS))
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "noise_estimator_study")
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    for w in a.widths:
        st, seeds = Setup(w, a.levels, 2048, 2000.0 / 2048), range(a.seed0, a.seed0 + a.seeds)
        rows += false_rows(st, w, seeds, a.k, a.gain) if a.study == "false" else coef_rows(st, w, seeds, a.k, a.gain, a.fwhm)
    path = out / f"{a.study}{a.tag}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, rows[0])
        wr.writeheader()
        wr.writerows([{q: round(float(x), 5) if isinstance(x, (float, np.floating)) else x for q, x in r.items()} for r in rows])
    print(path.name, len(rows), "rows", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
