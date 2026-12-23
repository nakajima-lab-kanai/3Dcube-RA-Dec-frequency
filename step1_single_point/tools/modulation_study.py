"""1 点観測で、変調の幅・段数・K が「雑音の除去率」と「輝線の復元率」にどう効くかを分けて調べる

  study 1 : 天体なし。白色雑音だけ / 白色雑音 + 大気の一定成分 / 全部の雑音 を PCA に入れ、T_rms が何 % 減るか
  study 2 : 変調の全幅と段数を別々に変える(線幅 50 km/s)
  study 3 : 線幅 50〜500 km/s、強さ 3 / 0.3 / 0.03 K

  復元率       : 同じ乱数で「輝線あり − 輝線なし」の差を取り、半値幅の内側の強度を正解で割った値(雑音が打ち消し合う)
  雑音の除去率 : study 1 は 1 − T_rms(除去後)/ T_rms(同じ熱雑音を除去せずに平均)。
                 study 2・3 は 1 − T_rms / T_rms(理論、alpha = 1)。負なら理論より雑音が大きい
  T_rms の比   : T_rms / PSW の理論値(総時間をそろえる。eta = 0.92 / 0.50)
T_rms は輝線のないチャンネル(study 1 は全部)の標準偏差。1 次式を引いた後、観測回数の違いを補正する。
"""
import argparse
import csv
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fmlo_sim import cube as cube_mod, modulation, noise, pipeline, removal  # noqa: E402
from fmlo_sim.config import config_from_dict, read_yaml, spawn_rngs  # noqa: E402
from fmlo_sim.otf import polynomial_baseline  # noqa: E402

ETA_FMLO, ETA_PSW, TOTAL_S = 0.92, 0.5, 60.0
IDEAL_RATIO = np.sqrt(ETA_PSW / ETA_FMLO / 2)          # alpha = 1 のときの T_rms の比(約 0.52)


def triangle(width_mhz, n_level, dch, n_time):
    """全幅 width を n_level 段に等分し、端で 1 サンプルだけ止まる往復。Returns shifts [ch], 段の数(丸めた後)"""
    lv = np.rint(np.linspace(-0.5, 0.5, n_level) * width_mhz / dch).astype(int)
    cycle = np.concatenate([lv, lv[-2:0:-1]])
    return np.resize(cycle, n_time), len(np.unique(lv))


class Setup:
    def __init__(self, width, n_level, n_ch, dch):
        data = read_yaml(ROOT / "config" / "step2c_multibeam.yaml")
        data.pop("sweep", None)
        data["spectrometer"].update(n_channels=n_ch, channel_width_mhz=dch)
        cfg = config_from_dict(data)
        self.n_time = int(round(TOTAL_S / cfg.modulation.dt_s))
        self.shifts, self.n_level = triangle(width, n_level, dch, self.n_time)
        hw = int(np.abs(self.shifts).max())
        cfg.modulation.half_width_ch, cfg.modulation.zigzag_step_ch = max(hw, 1), 1
        self.cfg, self.grid = cfg, cube_mod.make_frequency_grid(cfg)
        g = self.grid
        self.v = (g.freq_ghz - 150.0) / 150.0 * 299792.458
        hits = np.zeros(g.n_wide)
        for s in g.start0 + self.shifts:
            hits[s:s + n_ch] += 1
        self.hits, self.use = hits, hits >= 0.5 * self.n_time
        self.ideal = noise.radiometer_sigma_k(cfg.noise.thermal.tsys_k, dch * 1e6, TOTAL_S * ETA_FMLO)
        _, n = np.unique(self.shifts, return_counts=True)
        self.sum_w2 = float(np.sum((n / n.sum()) ** 2))   # 段ごとの時間の割合の 2 乗和

    def noise_tod(self, seed, kind="full"):
        nz = self.cfg.noise
        th = dataclasses.replace(nz.thermal, tsys_k=nz.thermal.tsys_k / np.sqrt(ETA_FMLO))
        atm = dataclasses.replace(nz.atmosphere, enabled=kind != "white",
                                  **({"rms_k": 0.0, "slope_frac": 0.0} if kind == "white_offset" else {}))
        ins = dataclasses.replace(nz.instrument, enabled=kind == "full")
        nz = dataclasses.replace(nz, thermal=th, atmosphere=atm, instrument=ins)
        return noise.make_noise_components(nz, self.cfg.spectrometer, self.grid, self.shifts,
                                           self.cfg.modulation.dt_s, spawn_rngs(seed, 0)).total()

    def demod(self, tod):
        return modulation.demodulate(tod, self.shifts, self.grid.start0, self.grid.n_wide)[0]

    def reduce(self, tod, k):
        r = self.cfg.removal
        out, res = pipeline.reduce_observed_iterative(tod, self.shifts, self.grid.start0, self.grid.n_wide, k,
                                                      r.mean_mode, r.max_iter, r.tol, r.cutoff_sigma)
        return out.restored_k, res.n_iter

    def flatten(self, spec, free):
        """輝線のないチャンネルで 1 次式を引く"""
        return polynomial_baseline(np.where(self.use, spec, 0.0)[None], free, 1)[0][0]

    def rms(self, spec, free):
        s = self.flatten(spec, free)
        return float(np.sqrt(np.mean((s[free] ** 2) * self.hits[free] / self.n_time)))


def study1(args):
    rows = []
    for n_level in args.levels:
        st = Setup(120.0, n_level, 1024, 0.9765625)
        weak = 0.05 * np.exp(-4 * np.log(2) * (st.v / 50.0) ** 2)
        line = modulation.modulate(weak, st.shifts, st.grid.start0, st.grid.n_channels)
        inner = np.abs(st.v) < 25.0
        for kind in ("white", "white_offset", "full"):
            acc = {k: [] for k in range(1, 6)}
            for seed in range(args.seed0, args.seed0 + args.seeds):
                tod = st.noise_tod(seed, kind)
                before = st.rms(st.demod(st.noise_tod(seed, "white")), st.use)     # 同じ熱雑音、除去なし
                u, s, vt = np.linalg.svd(tod, full_matrices=False)     # K = 1〜5 で 1 回の SVD を使い回す
                if seed == args.seed0:
                    chk = removal.pca_remove(tod, 3).cleaned - (tod - (u[:, :3] * s[:3]) @ vt[:3])
                    assert np.abs(chk).max() < 1e-9
                for k in acc:
                    uk, vk = u[:, :k], vt[:k]
                    r = st.rms(st.demod(tod - (uk * s[:k]) @ vk), st.use)
                    # 弱い輝線の応答(1 次の摂動):δX → (1 − U Uᵀ) δX (1 − V Vᵀ)
                    d = line - uk @ (uk.T @ line)
                    d = d - (d @ vk.T) @ vk
                    f = st.flatten(st.demod(d), st.use & (np.abs(st.v) > 100.0))
                    acc[k].append((r / before, f[inner].sum() / weak[inner].sum()))
            for k, a in acc.items():
                m, e = np.mean(a, 0), np.std(a, 0, ddof=1) / np.sqrt(len(a))
                rows.append({"noise": kind, "levels": st.n_level, "K": k, "noise_removed": 1 - m[0],
                             "noise_removed_err": e[0], "noise_power_removed": 1 - np.mean(np.square(a), 0)[0],
                             "ratio_to_psw": m[0] * IDEAL_RATIO, "weak_line_recovery": m[1],
                             "pred_time_mean_noise_removed": 1 - np.sqrt(1 - st.sum_w2),
                             "pred_time_mean_line_recovery": 1 - st.sum_w2})
    return rows


def recovery_rows(widths, levels, ks, fwhms, peaks, args):
    rows = []
    for width in widths:
        for n_level in levels:
            st = Setup(width, n_level, args.n_ch, 2000.0 / args.n_ch)
            for seed in range(args.seed0, args.seed0 + args.seeds):
                tod = st.noise_tod(seed)
                for k in ks:
                    base = st.reduce(tod, k)[0]
                    for fwhm in fwhms:
                        shape = np.exp(-4 * np.log(2) * (st.v / fwhm) ** 2)
                        free = st.use & (np.abs(st.v) > 2 * fwhm)
                        inner = np.abs(st.v) < 0.5 * fwhm
                        for peak in peaks:
                            t = modulation.modulate(peak * shape, st.shifts, st.grid.start0, st.grid.n_channels)
                            out, n_iter = st.reduce(tod + t, k)
                            rec = st.flatten(out - base, free)[inner].sum() / (peak * shape[inner].sum())
                            rel = st.rms(out, free) / st.ideal
                            rows.append({"width_mhz": width, "levels": st.n_level, "K": k, "fwhm_kms": fwhm,
                                         "peak_k": peak, "seed": seed, "recovery": rec, "noise_removed": 1 - rel,
                                         "ratio_to_psw": rel * IDEAL_RATIO, "n_iter": n_iter,
                                         "peak_snr_per_ch": peak / st.ideal})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study", type=int, choices=[1, 2, 3])
    p.add_argument("--widths", type=float, nargs="+", default=[120.0, 250.0, 500.0, 1000.0])
    p.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--fwhm", type=float, nargs="+", default=None)
    p.add_argument("--peaks", type=float, nargs="+", default=None)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--n-ch", type=int, default=2048,
                   help="study 2・3 のチャンネル数(帯域は 2000 MHz のまま)。束ねると強い線の S/N が上がり結果が変わるので既定は基準と同じ")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "modulation_study")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.study == 1:
        rows = study1(a)
    else:
        fw = a.fwhm or ([50.0] if a.study == 2 else [50.0, 100.0, 200.0, 300.0, 500.0])
        pk = a.peaks or ([3.0, 0.03] if a.study == 2 else [3.0, 0.3, 0.03])
        rows = recovery_rows(a.widths, a.levels, a.k, fw, pk, a)
    path = a.out / f"study{a.study}{a.tag}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows([{q: round(float(x), 5) if isinstance(x, (float, np.floating)) else x for q, x in r.items()}
                     for r in rows])
    print(path.name, len(rows), "rows", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
